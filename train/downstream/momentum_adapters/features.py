"""One isolated-track prefill per roster, shared across all decoders."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from fm4npp.hilbert import assign_clas12_layer, clas12_hilbert_cells, encode
from fm4npp.models.mamba_config import build_backbone
from fm4npp.pretrained import load_backbone_checkpoint, resolve_backbone
from fm4npp.utils import cartesian_to_detector_batched, cartesian_to_polar_batched, cvt_angular_limits
from train.downstream.regression_features import regression_backbone_features

CATALOG = Path(__file__).resolve().parents[3] / "scripts/configs/momentum_backbones.yaml"
ANCHOR_LAYERS = (0, 1, 2, 3, 4, 5, 7, 8, 10)
LAUNCH = 128
ENCODING = dict(backbone_batch_padding=LAUNCH, backbone_sequence_padding=LAUNCH,
                backbone_feature_kind="accumulated_states", coord_system="theta")


def atomic_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            torch.save(data, f)
            f.close()
            Path(f.name).replace(path)
        finally:
            Path(f.name).unlink(missing_ok=True)


class Batch(NamedTuple):
    tokens: torch.Tensor    # [track, cluster, width, depth]
    layer: torch.Tensor
    valid: torch.Tensor
    geometry: torch.Tensor  # [track, 12, 6]


@dataclass
class Bank:
    offsets: np.ndarray
    tokens: torch.Tensor
    layer: torch.Tensor
    geometry: torch.Tensor
    anchor: torch.Tensor

    def __getitem__(self, rows):
        # Gather only the requested tracks, repeating their last row under the mask.
        starts = self.offsets[rows]
        sizes = self.offsets[rows + 1] - starts
        cols = np.arange(sizes.max())
        valid = cols < sizes[:, None]
        index = starts[:, None] + np.minimum(cols, sizes[:, None] - 1)
        device = self.tokens.device
        index = torch.as_tensor(index, device=device)
        return Batch(self.tokens[index], self.layer[index].long(), torch.as_tensor(valid, device=device),
                     self.geometry[torch.as_tensor(rows, device=device)])


def serialize(tracks, start, stop):
    """Normalize theta/phi/r and sort each track by radius then calibrated band/Hilbert."""
    limits = cvt_angular_limits("theta")
    offsets = tracks.offsets[start:stop + 1]
    xyz = torch.from_numpy(tracks.xyz[offsets[0]:offsets[-1]])
    coords = cartesian_to_detector_batched(xyz, "theta")
    coords[:, 0] = (coords[:, 0] - limits["min"]) / (limits["max"] - limits["min"])
    coords[:, 1] = (coords[:, 1] + torch.pi) / (2 * torch.pi)
    coords[:, 2] = (coords[:, 2] - 6.) / 17.
    cells = clas12_hilbert_cells(coords[:, 1], coords[:, 0], angular_grid="unit_v2")
    codes = (assign_clas12_layer(coords[:, 2]).long() << 48) + encode(cells, num_dims=2, num_bits=10)
    sizes = np.diff(offsets)
    indices = torch.zeros((len(sizes), sizes.max()), dtype=torch.long)
    for i, size in enumerate(sizes):
        lo = offsets[i] - offsets[0]
        radial = coords[lo:lo + size, 2].argsort() + lo
        indices[i, :size] = radial[codes[radial].argsort()]
    valid = torch.arange(indices.shape[1]) < torch.from_numpy(sizes[:, None])
    eta = (cartesian_to_polar_batched(xyz)[:, 0] + 2.5) / 4
    layer = torch.from_numpy(tracks.layer[offsets[0]:offsets[-1]].astype(np.int64))
    return (coords[indices].masked_fill(~valid[..., None], -100.), xyz[indices, :2],
            eta[indices], layer[indices], valid)


def summarize(coords, xy, eta, layer, valid):
    membership = F.one_hot(layer, 12).transpose(1, 2).bool() & valid[:, None]
    counts = membership.float().sum(-1, keepdim=True)
    mean = membership.float() / counts.clamp_min(1)
    centers = mean @ xy
    direction = centers[:, ANCHOR_LAYERS].sum(1)
    direction = torch.where(direction.norm(dim=-1, keepdim=True) < 1e-8, centers.sum(1), direction)
    anchor = torch.atan2(direction[:, 1], direction[:, 0])
    delta = torch.atan2(xy[..., 1], xy[..., 0]) - anchor[:, None]
    features = torch.stack((eta, coords[..., 2], delta.sin(), delta.cos()), dim=-1)
    return torch.cat((mean @ features, counts.gt(0).float(), counts.log1p()), -1), anchor


class Encoder:
    def __init__(self, selection, *, adapter_only=False, device="cpu", root=None, catalog=CATALOG):
        descriptor = resolve_backbone(selection, catalog=catalog, root=root)
        cfg = descriptor["config"]
        required = dict(coord_system="theta", hilbert_angular_grid="unit_v2", klen=1,
                        embed_method="pos_only", pe_method="nerf")
        optional = dict(input_layout="xyz", input_representation="center_only", voxelize=False,
                        serialization="clas12_band_hilbert", space_filling_order=True,
                        clas12_band_config="calibrated12")
        effective = {**optional, **cfg}
        if any(effective.get(k) != v for k, v in {**required, **optional}.items()):
            raise ValueError("Expected a theta k=1 center-only unit_v2 CLAS12 Hilbert backbone")
        self.device = torch.device(device)
        self.width = cfg["embed_dim"]
        self.depth = 1 if adapter_only else cfg["num_layers_backbone"]
        self.adapter_only = adapter_only
        self.contract = dict(version=1, context="isolated_track", layout="width_depth_fp16",
                             encoding=dict(ENCODING, matmul_precision="highest"),
                             backbone_sha256=descriptor["sha256"], config=json.loads(json.dumps(cfg)),
                             source="embedding" if adapter_only else "mixed", width=self.width, depth=self.depth)
        checkpoint, _ = load_backbone_checkpoint(descriptor["checkpoint"], expected_sha256=descriptor["sha256"])
        model = build_backbone(cfg)
        model.load_state_dict({k.removeprefix("module."): v for k, v in checkpoint["model_state"].items()})
        self.model = model.to(self.device).eval().requires_grad_(False)

    def _tokens(self, coords):
        if self.adapter_only:
            tokens, _ = self.model.embedder(coords.masked_fill(coords == -100, 0.))
            tokens = tokens.unsqueeze(2)
        else:
            # Mamba3 must see the same launch shape even for a single short tail track.
            states = regression_backbone_features(self.model, coords, ENCODING, {"matmul_precision": "highest"})
            tokens = states.permute(1, 2, 0, 3)
        return F.rms_norm(tokens.float(), (self.width,), eps=1e-6).transpose(-2, -1)

    @torch.no_grad()
    def prefill(self, tracks, cache=None):
        if cache is not None:
            stamp = dict(encoder=self.contract, inputs=tracks.inputs_hash(),
                         backend=self.device.type, torch=str(torch.__version__))
            key = sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()
            path = Path(cache) / (key + ".pt")
            if path.is_file():
                saved = torch.load(path, weights_only=True, map_location=self.device)
                if saved["stamp"] != stamp:
                    raise ValueError("Incompatible feature cache")
                return Bank(tracks.offsets, **saved["features"])

        n, m = len(tracks.keys), len(tracks.xyz)
        tokens = torch.empty(m, self.width, self.depth, device=self.device, dtype=torch.float16)
        layers = torch.empty(m, device=self.device, dtype=torch.uint8)
        geometry = torch.empty(n, 12, 6, device=self.device, dtype=torch.float16)
        anchor = torch.empty(n, device=self.device)
        for start in range(0, n, LAUNCH):
            stop = min(start + LAUNCH, n)
            args = [v.to(self.device) for v in serialize(tracks, start, stop)]
            coords, _, _, layer, valid = args
            geometry[start:stop], anchor[start:stop] = summarize(*args)
            span = slice(tracks.offsets[start], tracks.offsets[stop])
            tokens[span] = self._tokens(coords)[valid]
            layers[span] = layer[valid]
            if not (torch.isfinite(tokens[span]).all() and torch.isfinite(geometry[start:stop]).all()):
                raise FloatingPointError("Nonfinite track features")
        features = dict(tokens=tokens, layer=layers, geometry=geometry, anchor=anchor)
        if cache is not None:
            atomic_save(dict(stamp=stamp, features=features), path)
        return Bank(tracks.offsets, **features)
