"""Frozen prefill. Only pre-mixture, full-event residuals may enter the cache."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from fm4npp.models.mamba_config import build_backbone
from fm4npp.pretrained import load_backbone_checkpoint
from train.downstream.backbone_attachment import read_backbone_features


def load_encoder(descriptor, device):
    config = descriptor["config"]
    # The historical space_filling_order flag applies to TPC inputs only.
    # CVT pretraining always orders the normalized xyz centers by band and Hilbert code.
    if (config.get("input_layout", "xyz") != "xyz"
            or config.get("input_representation", "center_only") != "center_only"
            or config.get("serialization", "clas12_band_hilbert") != "clas12_band_hilbert"
            or config.get("voxelize")
            or config["backbone_version"] not in ("mamba1", "mamba2", "mamba3", "transformer")
            or "hilbert_angular_grid" not in config):
        raise ValueError("Expected a CVT center-only band/Hilbert backbone with an explicit grid")
    saved, _ = load_backbone_checkpoint(descriptor["checkpoint"], expected_sha256=descriptor["sha256"])
    model = build_backbone(config)
    model.load_state_dict({k.removeprefix("module."): v for k, v in saved["model_state"].items()})
    return model.requires_grad_(False).eval().to(device)


class Prefill:
    """Cache per fixed batch. The hash includes ordering, padding and numerical policy."""

    def __init__(self, descriptor, layers, device, cache=None):
        self.device = torch.device(device)
        self.config = config = descriptor["config"]
        self.layers = layers
        depth = config["num_layers_backbone"]
        if (not layers or any(type(i) is not int or not 0 <= i < depth for i in layers)
                or len(set(layers)) != len(layers)):
            raise ValueError("Choose distinct zero-based residual layer indices within the backbone")
        self.model = load_encoder(descriptor, self.device)
        self.memory = {} if cache == "memory" else None
        self.directory = Path(cache) if cache and self.memory is None else None
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
        self.policy = dict(schema="packed-residuals-v1", backbone=descriptor["sha256"], config=config, layers=layers,
                           readout="layer_mixture", matmul_precision="highest", dtype="float32",
                           padding_multiple=128, torch=str(torch.__version__), device=str(self.device))
        # Small CUDA Mamba3 batches can select different numerical kernels
        # depending on right padding. Keep the physical batch aligned even
        # for single-event replay and the last partial training batch.
        if config["backbone_version"] == "mamba3":
            self.policy["batch_padding_multiple"] = 32
        if self.device.type == "cuda":
            self.policy.update(gpu=torch.cuda.get_device_name(self.device), cuda=torch.version.cuda)

    def key(self, events):
        header = [self.policy, events.plan_id, events.split, list(events.points.shape)]
        digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
        for array in (events.keys, events.point_ids.numpy(), events.points.numpy()):
            digest.update(array.tobytes())
        return digest.hexdigest()

    @torch.no_grad()
    def __call__(self, events):
        points = events.points
        batch, width = points.shape[:2]
        shape = (len(self.layers), batch, width, self.config["embed_dim"])
        valid = events.point_ids >= 0
        key = self.key(events) if self.directory or self.memory is not None else None
        path = self.directory / f"{key}.npz" if self.directory else None
        packed = self.memory.get(key) if self.memory is not None else None
        if path and path.exists():
            with np.load(path, allow_pickle=False) as data:
                packed = data["states"]
                if (data["key"].item() != key or packed.shape != (shape[0], int(valid.sum()), shape[3])
                        or packed.dtype != np.float32 or not np.isfinite(packed).all()):
                    raise ValueError(f"Invalid frozen feature cache entry {path}")
                packed = torch.from_numpy(packed)
        if packed is not None:
            states = torch.zeros(shape, device=self.device, dtype=torch.float32)
            states[:, valid.to(self.device)] = packed.to(self.device)
            return states

        # Extend whole sequences at the right. No cropping or state resets.
        extra_rows = -batch % self.policy.get("batch_padding_multiple", 1)
        padded = F.pad(points, (0, 0, 0, -width % self.policy["padding_multiple"], 0, extra_rows),
                       value=-100.)
        all_states = read_backbone_features(self.model, padded.to(self.device), self.policy)
        expected = (self.config["num_layers_backbone"], padded.size(0), padded.size(1), shape[-1])
        if all_states.shape != expected:
            raise ValueError(f"Expected all backbone layers {expected}, got {tuple(all_states.shape)}")
        states = all_states[self.layers, :batch, :width].float().contiguous()
        del all_states
        states.masked_fill_(~valid.to(self.device)[None, :, :, None], 0.)
        if not torch.isfinite(states).all():
            raise FloatingPointError("Nonfinite full-event features")
        if key is not None:
            packed = states[:, valid.to(self.device)].cpu()
        if self.memory is not None:
            self.memory[key] = packed
        if path:
            with NamedTemporaryFile(dir=self.directory, delete=False) as stream:
                np.savez(stream, key=key, states=packed.numpy())
            Path(stream.name).replace(path)
        return states
