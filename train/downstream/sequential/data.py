"""Source-disjoint stage rosters and reversible full-event serialization."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fm4npp.datasets.cvt_hdf5 import CVTClusterEvents
from fm4npp.datasets.track_eligibility import eligible_primary_labels
from fm4npp.hilbert import CLAS12_DEFAULT_BAND_CONFIG, clas12_band_hilbert_order
from fm4npp.utils import cartesian_to_detector_batched, cvt_angular_limits


@dataclass(frozen=True)
class Roster:
    split: str
    sources: list[int]
    # Columns are split-local event index, source_id and original_ordinal.
    keys: np.ndarray

    def metadata(self):
        return dict(split=self.split, sources=self.sources, events=len(self.keys),
                    keys_sha256=hashlib.sha256(self.keys.astype("<i8").tobytes()).hexdigest())


def rosters(root, seed, limits):
    """Use only event identity columns. The third train group is for later fits."""
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    if manifest["format"] != "cvt-clusters-h5-v2":
        raise ValueError("Sequential reconstruction requires cvt-clusters-h5-v2")
    used = set()
    result = {}
    for split in ("train", "validation", "test"):
        if split == "test" and split not in manifest["splits"]:
            continue
        with CVTClusterEvents(root, split) as data:
            source = data.event_column("source_id")
            ordinal = data.event_column("original_ordinal")
        if any(x.dtype.kind not in "iu" or np.any(x < 0) for x in (source, ordinal)):
            raise ValueError(f"Invalid event identity in {split}")
        order = np.lexsort((ordinal, source))
        if np.any((np.diff(source[order]) == 0) & (np.diff(ordinal[order]) == 0)):
            raise ValueError(f"Duplicate event identity in {split}")
        sources = np.unique(source)
        if used.intersection(sources):
            raise ValueError(f"Source overlap with {split}")
        used.update(sources)
        groups = {split: sources}
        if split == "train":
            if len(sources) < 3:
                raise ValueError("Need three or more train sources for disjoint stage inputs")
            shuffled = np.random.default_rng(seed).permutation(sources)
            groups = dict(zip(("noise", "finder", "train"), np.array_split(shuffled, 3)))
        for role, group in groups.items():
            indices = np.flatnonzero(np.isin(source, group))
            if not len(indices):
                raise ValueError(f"Empty {role} roster")
            limit = limits.get(role)
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError(f"Invalid event limit for {role}")
            if limit is not None and limit < len(indices):
                indices = np.sort(np.random.default_rng(seed).choice(indices, limit, replace=False))
            keys = np.column_stack((indices, source[indices], ordinal[indices])).astype(np.int64)
            result[role] = Roster(split, sorted(map(int, group)), keys)
    return manifest["plan_id"], result


def serialize(xyz, config):
    """Same radius pre-sort and calibrated band/Hilbert order as TPCBatchDataset."""
    xyz = torch.as_tensor(xyz, dtype=torch.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not torch.isfinite(xyz).all():
        raise ValueError("Expected finite xyz rows")
    if not len(xyz):
        return xyz, torch.empty(0, dtype=torch.long)
    system = config.get("coord_system", "eta")
    points = cartesian_to_detector_batched(xyz, system)
    limits = cvt_angular_limits(system)
    points[:, 0] = (points[:, 0] - limits["min"]) / (limits["max"] - limits["min"])
    points[:, 1] = (points[:, 1] + torch.pi) / (2 * torch.pi)
    points[:, 2] = (points[:, 2] - 6.) / 17.
    if not torch.isfinite(points).all() or (points[:, 0] == -100).any():
        raise ValueError("Invalid detector coordinates")
    radial = points[:, 2].argsort()
    angle, phi, radius = points[radial].unbind(-1)
    order = clas12_band_hilbert_order(
        phi, angle, radius, angular_grid=config["hilbert_angular_grid"],
        band_config=config.get("clas12_band_config", CLAS12_DEFAULT_BAND_CONFIG),
    )
    ids = radial[order.reshape(-1)]
    return points[ids], ids


@dataclass(frozen=True)
class Events:
    plan_id: str
    split: str
    keys: np.ndarray
    points: torch.Tensor
    point_ids: torch.Tensor


def batches(root, roster, config, batch_size, *, supervised=False, shuffle_seed=None):
    """Keep fixed groups for cache reuse. Only supervision reads primary_segment."""
    starts = np.arange(0, len(roster.keys), batch_size)
    if shuffle_seed is not None:
        np.random.default_rng(shuffle_seed).shuffle(starts)
    with CVTClusterEvents(root, roster.split) as data:
        for start in starts:
            keys = roster.keys[start:start + batch_size]
            rows, labels = [], []
            for index, source, ordinal in keys:
                fields = ["clusters.xyz", "events.source_id", "events.original_ordinal"]
                if supervised:
                    fields.append("clusters.primary_segment")
                event = data.read(index, fields)
                if (event["events.source_id"], event["events.original_ordinal"]) != (source, ordinal):
                    raise ValueError("Event identity changed since roster selection")
                points, ids = serialize(event["clusters.xyz"], config)
                rows.append((points, ids))
                if supervised:
                    truth = eligible_primary_labels(event["clusters.primary_segment"])
                    if len(truth) != len(ids) or (truth < -1).any():
                        raise ValueError("Invalid complete-event truth")
                    labels.append(torch.from_numpy(truth)[ids])
            width = max(1, max(len(points) for points, _ in rows))
            points = torch.full((len(keys), width, 3), -100., dtype=torch.float32)
            ids = torch.full((len(keys), width), -1, dtype=torch.long)
            target = torch.full_like(ids, -100) if supervised else None
            for i, (p, original) in enumerate(rows):
                points[i, :len(p)] = p
                ids[i, :len(p)] = original
                if supervised:
                    target[i, :len(p)] = labels[i]
            yield Events(data.plan_id, roster.split, keys, points, ids), target
