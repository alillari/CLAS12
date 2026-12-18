"""Truth-free candidate exchange. All row arrays follow the full serialized event."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .policy import Policy


SCHEMA = "cvt-sequential-candidates-v2"


@dataclass(frozen=True)
class Candidates:
    metadata: dict
    source_event_index: np.ndarray
    source_id: np.ndarray
    original_ordinal: np.ndarray
    offsets: np.ndarray
    point_ids: np.ndarray
    noise_score: np.ndarray
    keep: np.ndarray
    candidate_id: np.ndarray
    assignment_score: np.ndarray
    winner: np.ndarray

    def members(self, event):
        """Map event-local query ID to original event-local cluster indices."""
        start, stop = self.offsets[event:event + 2]
        ids = self.candidate_id[start:stop]
        return {int(k): self.point_ids[start:stop][ids == k] for k in np.unique(ids) if k >= 0}

    def validate(self, *, expected=None):
        meta = self.metadata
        if meta["schema"] != SCHEMA or meta["split"] not in ("train", "validation", "test"):
            raise ValueError("Unknown candidate contract")
        for key, value in (expected or {}).items():
            if meta.get(key) != value:
                raise ValueError(f"Candidate identity mismatch for {key}")
        for name in ("backbone_sha256", "noise_sha256", "finder_sha256"):
            if len(meta[name]) != 64 or len(bytes.fromhex(meta[name])) != 32:
                raise ValueError(f"Invalid {name}")
        policy = Policy(meta["finder"], meta["placement"], meta["retention"],
                        meta["assignment_threshold"], meta["min_clusters"])
        decision = policy.resolve(meta["selection"])
        roster = meta["rosters"][meta["split"]]
        if (meta["feature_policy"]["backbone"] != meta["backbone_sha256"]
                or any(meta[k] != v for k, v in decision.items())
                or meta["finder_sha256"] != meta["fingerprints"][policy.stage]
                or meta["noise_sha256"] != meta["fingerprints"]["noise"]
                or meta["assignment_option"] != 2 or roster["split"] != meta["split"]):
            raise ValueError("Inconsistent candidate provenance")
        n = roster["events"]
        keys = (self.source_event_index, self.source_id, self.original_ordinal)
        if any(col.shape != (n,) or col.dtype.kind != "i" or (col < 0).any() for col in keys):
            raise ValueError("Invalid event identities")
        digest = hashlib.sha256(np.column_stack(keys).astype("<i8").tobytes()).hexdigest()
        if (digest != roster["keys_sha256"] or not np.isin(self.source_id, roster["sources"]).all()
                or np.any(np.diff(self.source_event_index) <= 0)):
            raise ValueError("Event roster mismatch")
        seen = set()
        for role in meta["rosters"].values():
            if seen.intersection(role["sources"]):
                raise ValueError("Overlapping source groups")
            seen.update(role["sources"])
        if (self.offsets.dtype.kind != "i" or self.offsets.shape != (n + 1,) or self.offsets[0] != 0
                or (np.diff(self.offsets) < 0).any() or self.offsets[-1] != len(self.point_ids)):
            raise ValueError("Invalid candidate offsets")
        if (any(x.dtype.kind != "i" for x in (self.point_ids, self.candidate_id, self.winner))
                or self.keep.dtype != bool):
            raise ValueError("Invalid ID or mask dtype")
        for col in (self.point_ids, self.noise_score, self.keep, self.candidate_id, self.assignment_score, self.winner):
            if col.shape != (len(self.point_ids),):
                raise ValueError("Misaligned candidate columns")
        for start, stop in zip(self.offsets[:-1], self.offsets[1:]):
            if not np.array_equal(np.sort(self.point_ids[start:stop]), np.arange(stop - start)):
                raise ValueError("Original point IDs must form a permutation")
        for score in (self.noise_score, self.assignment_score):
            if score.dtype.kind != "f" or not np.all((0 <= score) & (score <= 1)):
                raise ValueError("Invalid prediction score")
        cut = meta["noise_threshold"]
        if cut is None:
            if not self.keep.all():
                raise ValueError("Filter off must keep every row")
        elif not 0 <= cut <= 1 or not np.array_equal(self.keep, self.noise_score <= cut):
            raise ValueError("Invalid noise decision or threshold")
        if ((self.winner < -1).any() or (self.winner >= meta["prototypes"]).any()
                or not np.array_equal(self.winner >= 0, self.assignment_score > 0)
                or (meta["placement"] == "before" and (self.winner[~self.keep] != -1).any())):
            raise ValueError("Invalid raw finder membership")
        # Rebuild membership from pre-cut scores and query IDs, independently of PyTorch.
        assigned = self.keep & (self.assignment_score > meta["assignment_threshold"])
        expected_ids = np.where(assigned, self.winner, -1)
        if meta["min_clusters"] > 1:
            for start, stop in zip(self.offsets[:-1], self.offsets[1:]):
                ids = expected_ids[start:stop]
                counts = np.bincount(ids + 1)
                ids[counts[ids + 1] < meta["min_clusters"]] = -1
        if not np.array_equal(self.candidate_id, expected_ids):
            raise ValueError("Invalid candidate membership")
        return self

    def save(self, path):
        self.validate()
        columns = {k: v for k, v in vars(self).items() if k != "metadata"}
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(self.metadata, allow_nan=False), **columns)

    @classmethod
    def load(cls, path, *, expected=None):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            if metadata.get("schema") != SCHEMA:
                raise ValueError(f"Expected {SCHEMA}. Re-export candidates from the upstream run.")
            columns = {k: data[k] for k in data.files if k != "metadata"}
            result = cls(metadata, **columns)
        return result.validate(expected=expected)


def collect(metadata, roster, predictions):
    """Consume (Events, Predictions) batches, retaining only compact CPU columns."""
    rows, lengths = [], []
    cursor = 0
    for events, pred in predictions:
        stop = cursor + len(events.keys)
        if (events.plan_id != metadata["plan_id"] or events.split != roster.split
                or not np.array_equal(events.keys, roster.keys[cursor:stop])):
            raise ValueError("Mismatched event order or identity in candidate stream")
        cursor = stop
        valid = events.point_ids >= 0
        lengths.append(valid.sum(1).numpy())
        assigned = pred.assignments(metadata["assignment_threshold"], metadata["min_clusters"])
        rows.append([array.cpu()[valid].numpy() for array in
                     (events.point_ids, pred.noise_score, pred.keep, assigned, pred.assignment_score, pred.winner)])
    if cursor != len(roster.keys):
        raise ValueError("Incomplete candidate stream")
    offsets = np.cumsum(np.r_[0, np.concatenate(lengths)])
    columns = [np.concatenate(parts) for parts in zip(*rows)]
    return Candidates(metadata, *roster.keys.T, offsets, *columns).validate()
