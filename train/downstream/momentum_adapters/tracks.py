"""Packed, ordered groups of measurements. Targets never enter the encoder."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from fm4npp.datasets.cvt_hdf5 import CVTClusterEvents
from fm4npp.datasets.track_eligibility import eligible_primary_labels


def fingerprint(*arrays):
    digest = sha256()
    for a in arrays:
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(np.ascontiguousarray(a))
    return digest.hexdigest()


@dataclass
class Tracks:
    keys: np.ndarray           # event row, source ID, original ordinal, tid, segment
    offsets: np.ndarray
    xyz: np.ndarray            # cm, packed by track
    layer: np.ndarray          # physical slots 0..11
    cluster_ids: np.ndarray    # original event rows, or packed row IDs
    truth: np.ndarray | None = None  # observed px, py, pz in GeV/c

    def __post_init__(self):
        n, m = len(self.keys), len(self.xyz)
        if any(a.dtype.kind not in "iu" for a in (self.keys, self.offsets, self.layer, self.cluster_ids)):
            raise ValueError("Expected integer keys, offsets, layers and cluster IDs")
        if not n or self.keys.shape != (n, 5) or len(np.unique(self.keys[:, 1:], axis=0)) != n:
            raise ValueError("Expected nonempty, unique track keys [N,5]")
        self.offsets = self.offsets.astype(np.int64, copy=False)
        if (self.offsets.shape != (n + 1,) or self.offsets[0] or self.offsets[-1] != m
                or np.any((self.sizes < 1) | (self.sizes > 128))):
            raise ValueError("Offsets must cover all measurements with 1..128 clusters per track")
        if self.layer.shape != (m,) or np.any((self.layer < 0) | (self.layer >= 12)):
            raise ValueError("Expected one layer in 0..11 per cluster")
        if self.cluster_ids.shape != (m,):
            raise ValueError("Cluster IDs must align with measurements")
        self.xyz = self.xyz.astype(np.float32, copy=False)
        if (self.xyz.shape != (m, 3) or not np.isfinite(self.xyz).all()
                or np.any(np.hypot(*self.xyz[:, :2].T) <= 0)):
            raise ValueError("Expected finite xyz with positive radius")
        if self.truth is not None:
            self.truth = self.truth.astype(np.float32, copy=False)
            if (self.truth.shape != (n, 3) or not np.isfinite(self.truth).all()
                    or np.any(np.hypot(*self.truth[:, :2].T) <= 0)):
                raise ValueError("Targets must be finite Cartesian vectors with positive pT")

    @property
    def sizes(self):
        return np.diff(self.offsets)

    def inputs_hash(self):
        return fingerprint(self.keys, self.offsets, self.xyz, self.layer, self.cluster_ids)

    def save(self, path):
        with open(path, "xb") as f:
            np.savez(f, **{k: v for k, v in vars(self).items() if v is not None})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if "keys" in data:
                keys = data["keys"]
            else:  # Existing compact cohort format
                rows, events = data["tracks"], data["events"]
                if np.any((rows[:, 0] < 0) | (rows[:, 0] >= len(events))):
                    raise ValueError("Invalid event reference")
                keys = np.c_[events[rows[:, 0], :3], rows[:, 1:]]
            xyz = data["xyz"]
            return cls(keys, data["offsets"], xyz, data["layer"],
                       data.get("cluster_ids", np.arange(len(xyz))), data.get("truth"))


def check_splits(train, validation):
    if train.truth is None or validation.truth is None:
        raise ValueError("Both training and validation require truth")
    events = set(map(tuple, train.keys[:, 1:3]))
    if any(tuple(event) in events for event in validation.keys[:, 1:3]):
        raise ValueError("Overlapping physical events in training and validation")


FIELDS = ("events.source_id", "events.original_ordinal", "clusters.xyz", "clusters.primary_segment",
          "clusters.primary_tid", "clusters.detector", "clusters.layer", "particles.tid",
          "particles.observed_momentum", "particles.observed_valid")


def primary_tracks(event, index):
    labels = eligible_primary_labels(event["clusters.primary_segment"])
    tids = event["particles.tid"]
    particles = {int(tid): i for i, tid in enumerate(tids)}
    if len(particles) != len(tids) or np.any(tids <= 0):
        raise ValueError("Invalid event-local primary IDs")
    for segment in np.unique(labels[labels >= 0]):
        ids = np.flatnonzero(labels == segment)
        owners = np.unique(event["clusters.primary_tid"][ids])
        if len(owners) != 1 or int(owners[0]) not in particles:
            raise ValueError("Ambiguous or repeated primary ownership")
        tid = int(owners[0])
        row = particles.pop(tid)
        truth = event["particles.observed_momentum"][row]
        if not (event["particles.observed_valid"][row].all() and np.isfinite(truth).all()
                and np.hypot(*truth[:2]) > 0):
            continue
        detector, layer = event["clusters.detector"][ids], event["clusters.layer"][ids]
        if not (np.isin(detector, (1, 2)) & (layer >= 1) & (layer <= 6)).all():
            raise ValueError("Invalid detector or layer")
        keys = (index, event["events.source_id"], event["events.original_ordinal"], tid, segment)
        yield keys, event["clusters.xyz"][ids], layer - 1 + 6 * (detector == 1), ids, truth


def prepare(root, split, limit=None):
    """Use complete events in manifest order, up to an optional event limit."""
    with CVTClusterEvents(root, split) as source:
        if source.format != "cvt-clusters-h5-v2":
            raise ValueError("Expected a published v2 cluster skim")
        count = len(source) if limit is None else min(limit, len(source))
        rows = [row for i in range(count) for row in primary_tracks(source.read(i, FIELDS), i)]
    if not rows:
        raise ValueError("No eligible tracks")
    keys, xyz, layers, ids, truth = zip(*rows)
    offsets = np.r_[0, np.cumsum(list(map(len, ids)))]
    return Tracks(np.asarray(keys, dtype=np.int64), offsets, np.concatenate(xyz),
                  np.concatenate(layers), np.concatenate(ids), np.stack(truth))
