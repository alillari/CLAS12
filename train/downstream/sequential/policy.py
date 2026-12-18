"""Resolve inference decisions exclusively from a frozen run and explicit settings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    """Choose a trained finder separately from the inference-time noise decision."""

    finder: str = "filtered"
    placement: str | None = None
    retention: float | None = None
    assignment_threshold: float | None = None
    min_clusters: int = 1

    @property
    def stage(self):
        return "finder" if self.finder == "filtered" else "control"

    def resolve(self, selection):
        if self.finder not in ("filtered", "unfiltered") or self.stage not in selection:
            raise ValueError(f"Finder {self.finder!r} unavailable. Unfiltered replay requires fit_control")
        placement = self.placement
        if placement is None:
            placement = "before" if self.finder == "filtered" else "off"
        if placement not in ("before", "after", "off"):
            raise ValueError("Filter placement must be before, after or off")
        if type(self.min_clusters) is not int or self.min_clusters < 1:
            raise ValueError("Minimum candidate size must be a positive integer")
        cut = self.assignment_threshold
        if cut is None:
            cut = selection[self.stage]["assignment_threshold"]
        if not 0 <= cut <= 1:
            raise ValueError("Assignment threshold must lie in [0, 1]")
        noise = selection["noise"]
        retention = self.retention
        threshold = None
        if placement == "off":
            if retention is not None:
                raise ValueError("Cannot specify an inference retention with the filter off")
        else:
            if retention is None:
                retention = noise["target_signal_retention"]
            for point in (noise, *noise.get("calibrations", [])):
                if point["target_signal_retention"] == retention:
                    threshold = point["threshold"]
                    break
            if threshold is None:
                raise ValueError(f"Retention {retention} was not calibrated. Use fit-finder --calibrate-retention")
        return dict(finder=self.finder, placement=placement, retention=retention,
                    noise_threshold=threshold, assignment_threshold=cut, min_clusters=self.min_clusters)
