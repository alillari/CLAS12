"""Native adapters and the reversible, prediction-only handoff between them."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from train.downstream.loss import PointHungarianMatcher, assign_points_to_masks, compute_point_loss
from train.downstream.model import AttentionHead
from train.downstream.track_finding_targets import build_track_instance_targets
from train.downstream.trackinghead import MambaAttentionHead


def build_heads(width, layers, recipe, device):
    common = dict(input_dim=width, embed_dim=recipe["width"], num_embedder_layers=0,
                  num_feature_layers=len(layers), embed_method="pos_only", pe_method="nerf",
                  ffn_dim=recipe["ffn_dim"], dropout=recipe["dropout"])
    noise = AttentionHead(**common, num_layers=1, num_heads=4, num_output_dim=2)
    finder = MambaAttentionHead(**common, num_layers=0, num_heads=2,
                                num_output_dim=recipe["width"], num_prototypes=recipe["prototypes"],
                                num_self_attn_layers=2, softmax_mask=False, do_masked_attn=True)
    for head in (noise, finder):
        head.embedder.requires_grad_(False)
        head.embedder_norm.requires_grad_(False)
        head.to(device)
    return noise, finder


@dataclass
class Selected:
    """Packed surviving rows. Empty events bypass attention but remain in keep."""

    keep: torch.Tensor
    valid: torch.Tensor
    features: torch.Tensor

    @classmethod
    def full(cls, states, valid):
        # The ordinary no-cut path can pass the original padded batch straight through.
        if valid.any(1).all():
            return cls(valid, valid, states)
        return cls.pack(states, valid)

    @classmethod
    def pack(cls, states, keep):
        counts = keep.sum(1)
        active = counts[counts > 0]
        width = int(active.max()) if active.numel() else 0
        valid = torch.arange(width, device=keep.device)[None, :] < active[:, None]
        # Boolean indexing visits both layouts in exactly the same event/row order.
        packed = states.new_zeros(states.size(0), len(active), width, states.size(-1))
        packed[:, valid] = states[:, keep]
        return cls(keep, valid, packed)

    def labels(self, full_truth):
        target = full_truth.new_full(self.valid.shape, -100)
        target[self.valid] = full_truth[self.keep]
        return target

    def restore(self, values, fill):
        result = values.new_full(self.keep.shape, fill)
        result[self.keep] = values[self.valid]
        return result

    def forward(self, head):
        return head(None, feature=self.features, padding_mask=self.valid, pretrain=True)


@torch.no_grad()
def noise_scores(noise, states, valid):
    full = Selected.full(states, valid)
    if not full.valid.numel():
        return states.new_zeros(valid.shape)
    logits = full.forward(noise)["pred_logits"]
    scores = full.restore(logits.float().softmax(-1)[..., 1], 0.)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite noise scores")
    return scores


def filter_event(states, valid, scores, threshold):
    return Selected.pack(states, valid & (scores <= threshold))


def finder_outputs(prediction):
    return dict(pred_probs=prediction["class_probs"],
                pred_masks=prediction["mask_probs"].transpose(1, 2))


def training_loss(stage, head, selected, truth):
    labels = selected.labels(truth)
    output = selected.forward(head)
    if stage == "noise":
        return F.cross_entropy(output["pred_logits"][selected.valid], (labels[selected.valid] < 0).long())
    targets, _ = build_track_instance_targets(labels, selected.valid, mode="signal_only")
    # Same Hungarian costs, auxiliary supervision and weights as clas12_track_finding_50k.
    matcher = PointHungarianMatcher(cost_class=.5, cost_dice=1., cost_focal=30.)
    weights = dict(loss_matched_ce=.5, loss_unmatched_ce=.1, loss_dice=1., loss_focal=30.)
    loss = 0.
    for level in (output, *output["aux_list"]):
        terms = compute_point_loss(finder_outputs(level), targets, selected.valid, matcher)
        loss = loss + sum(weight * terms[key] for key, weight in weights.items())
    return loss


@dataclass
class Predictions:
    noise_score: torch.Tensor
    keep: torch.Tensor
    winner: torch.Tensor
    assignment_score: torch.Tensor

    def assignments(self, threshold, min_clusters=1):
        """Apply both cuts, then count surviving members of each event-local query."""
        active = self.keep & (self.assignment_score > threshold) & (self.winner >= 0)
        if min_clusters > 1 and self.winner.numel():
            index = self.winner.clamp_min(0)
            counts = index.new_zeros((len(index), int(index.max()) + 1))
            counts.scatter_add_(1, index, active.long())
            active &= counts.gather(1, index) >= min_clusters
        return self.winner.masked_fill(~active, -1)


@torch.no_grad()
def predict(finder, states, valid, scores, noise_threshold, *, placement="before"):
    """One finder pass suffices for every nonnegative assignment threshold."""
    if placement == "before":
        selected = filter_event(states, valid, scores, noise_threshold)
        keep = selected.keep
    elif placement in ("after", "off"):
        selected = Selected.full(states, valid)
        keep = valid & (scores <= noise_threshold) if placement == "after" else valid
    else:
        raise ValueError(f"Unknown filter placement {placement}")
    if not selected.valid.numel():
        return Predictions(scores, keep, torch.full_like(valid, -1, dtype=torch.long),
                           torch.zeros_like(scores))
    output = finder_outputs(selected.forward(finder))
    if not all(torch.isfinite(value).all() for value in output.values()):
        raise FloatingPointError("Nonfinite finder predictions")
    result = assign_points_to_masks(output, option=2, threshold=0.)
    return Predictions(scores, keep, selected.restore(result["assignments"], -1),
                       selected.restore(result["scores"].clamp_min(0.), 0.))
