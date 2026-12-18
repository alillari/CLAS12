"""Operating points and paired assessments, always on complete events."""

import numpy as np

from train.downstream.noise_metrics import at_threshold, retention_threshold
from train.downstream.track_finding_metrics import MCReconstructionAccumulator, event_mc_reconstruction_metrics


class Calibration:
    def __init__(self):
        self.labels = []
        self.scores = []

    def add(self, truth, scores):
        valid = truth != -100
        self.labels.append((truth[valid] < 0).numpy())
        self.scores.append(scores.cpu()[valid].numpy())

    def summary(self, retention, *, threshold=None):
        labels, scores = np.concatenate(self.labels), np.concatenate(self.scores)
        if threshold is None:
            threshold = retention_threshold(labels, scores, retention)
        return dict(target_signal_retention=retention, **at_threshold(labels, scores, threshold))


class Evaluation:
    def __init__(self, thresholds, *, min_clusters=1):
        self.min_clusters = min_clusters
        self.metrics = {cut: MCReconstructionAccumulator() for cut in thresholds}
        self.four = self.damaged = self.empty_after_cut = 0

    def add(self, events, truth, prediction):
        ids = events.point_ids.numpy()
        keep = prediction.keep.cpu().numpy()
        labels = truth.numpy()
        assignments = {t: prediction.assignments(t, self.min_clusters).cpu().numpy() for t in self.metrics}
        for i, row in enumerate(ids):
            valid = row >= 0
            self.empty_after_cut += int(valid.any() and not keep[i].any())
            target = labels[i, valid]
            tracks, sizes = np.unique(target[target >= 0], return_counts=True)
            for track in tracks[sizes == 4]:
                self.four += 1
                self.damaged += int((keep[i] & (labels[i] == track)).sum() < 4)
            for cut, accumulator in self.metrics.items():
                accumulator.add(event_mc_reconstruction_metrics(
                    target, assignments[cut][i, valid], point_ids=row[valid]))

    def summaries(self):
        for cut, acc in self.metrics.items():
            metrics = acc.summary()
            denom = metrics["n_true_tracks"] + metrics["n_pred_tracks"]
            yield dict(assignment_threshold=cut, four_cluster_tracks=self.four,
                       four_cluster_tracks_losing_rows=self.damaged,
                       events_emptied=self.empty_after_cut,
                       matched_track_f1_global=2 * metrics["n_matched_tracks"] / denom if denom else None,
                       **metrics)
