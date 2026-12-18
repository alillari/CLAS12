"""Independent P0750 and fully shared S0750 momentum adapters."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fm4npp.models.transformer import TransformerBlock

COLUMNS = {"magnitude": 0, "azimuth": 1, "polar": 2}
PRESETS = {"P0750": {"polar": (112, 140), "azimuth": (16, 60), "magnitude": (112, 140)},
           "S0750": {"shared": (148, 264)}}
TARGETS = ("invpt", "logpt", "logp")


@dataclass(frozen=True)
class HeadSpec:
    role: str
    width: int
    hidden: int
    dropout: float = .1

    def __post_init__(self):
        if self.role not in (*COLUMNS, "shared"):
            raise ValueError("Unknown momentum head")
        if self.width <= 0 or self.width % 2 or self.hidden <= 0 or not 0 <= self.dropout < 1:
            raise ValueError("Expected even positive projection width, positive hidden size and dropout in [0,1)")


class MomentumHead(nn.Module):
    """Each independent head owns its depth mixture, attention and scalar decoder."""
    def __init__(self, spec, contract):
        super().__init__()
        self.spec = spec
        width, hidden = spec.width, spec.hidden
        outputs = 3 if spec.role == "shared" else 1
        self.register_buffer("center", torch.zeros(outputs))
        self.register_buffer("scale", torch.ones(outputs))
        self.project = nn.Linear(contract["width"], width)
        self.decode = nn.Sequential(nn.Linear(12 * (width + 6), hidden), nn.GELU(),
                                    nn.Dropout(spec.dropout), nn.Linear(hidden, 3))
        nn.init.normal_(self.decode[-1].weight, std=.005)
        nn.init.zeros_(self.decode[-1].bias)
        self.layer_codes = nn.Embedding(12, width)
        self.attention = TransformerBlock(width, num_heads=2, causal=False, sequence_encoding="none",
                                          mlp_ratio=2., dropout=spec.dropout)
        self.depth_logits = (nn.Parameter(torch.zeros(contract["depth"]))
                             if contract["source"] == "mixed" else None)
        # Use the same seeded output row as the corresponding three-output initialization.
        if outputs == 1:
            column = COLUMNS[spec.role]
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                scalar = nn.Linear(hidden, 1)
                scalar.weight.copy_(self.decode[-1].weight[column])
                scalar.bias.copy_(self.decode[-1].bias[column])
                self.decode[-1] = scalar

    def forward(self, batch):
        tokens, layer, valid, geometry = batch
        with torch.autocast(tokens.device.type, enabled=False):
            if self.depth_logits is None:
                tokens = tokens.squeeze(-1).float()
            else:
                tokens = tokens.float() @ self.depth_logits.softmax(dim=0)
        tokens = self.project(tokens)
        tokens = self.attention(tokens + self.layer_codes(layer).to(tokens.dtype), valid)
        membership = F.one_hot(layer, 12).transpose(1, 2).bool() & valid[:, None]
        weights = membership.float() / membership.sum(-1, keepdim=True).clamp_min(1)
        pooled = weights.to(tokens.dtype) @ tokens
        features = torch.cat((pooled, geometry.to(pooled.dtype)), dim=-1)
        return self.decode(features.flatten(1)).float()

    def denormalize(self, output):
        return output * self.scale + self.center


def wrap(phi):
    return torch.atan2(phi.sin(), phi.cos())


def theta(eta):
    return 2 * (-eta.clamp(-7., 7.)).exp().atan()


def native(raw, target):
    if target == "invpt":
        return raw.clamp(math.exp(-3.), math.exp(6.5)).reciprocal()
    if target in ("logp", "logpt"):
        return raw.clamp(-6.5, 3.).exp()
    raise ValueError("Unknown magnitude target")


def targets(truth, anchor, target):
    pt = truth[:, :2].norm(dim=1)
    mag = {"logp": truth.norm(dim=1).log(), "logpt": pt.log(), "invpt": pt.reciprocal()}[target]
    # Rotate before taking atan2, including at the local +/-pi boundary.
    x, y, z = truth.unbind(1)
    c, s = anchor.cos(), anchor.sin()
    local = torch.stack((c * x + s * y, c * y - s * x), dim=1)
    dphi = torch.atan2(local[:, 1], local[:, 0])
    eta = torch.asinh(z / local.norm(dim=1).clamp_min(1e-5))
    return torch.stack((mag, dphi, eta), dim=1)


def normalize(head, values):
    center = values.mean(0)
    scale = values.std(0, unbiased=False).clamp_min(.05)
    center[0] = values[:, 0].contiguous().mean()
    scale[0] = values[:, 0].contiguous().std(unbiased=False).clamp_min(.05)
    center[1], scale[1] = 0., .22
    if head.spec.role != "shared":
        index = [COLUMNS[head.spec.role]]
        center, scale, values = center[index], scale[index], values[:, index]
    head.center.copy_(center)
    head.scale.copy_(scale)
    return values


def objective(head, output, gold, target, *, beta=.2, physical_weight=.5):
    """Sum the selected standardized smooth-L1 terms plus a native p or pT term."""
    residual = output - (gold - head.center) / head.scale
    loss = output.new_zeros(())
    roles = list(COLUMNS) if head.spec.role == "shared" else [head.spec.role]
    for j, role in enumerate(roles):
        error = residual[:, j]
        if role == "azimuth":
            error = wrap(error * head.scale[j]) / head.scale[j]
        loss = loss + F.smooth_l1_loss(error, torch.zeros_like(error), beta=beta) / 3
        if role == "magnitude":
            pred = native(head.denormalize(output)[:, j], target)
            true = gold[:, j].reciprocal() if target == "invpt" else gold[:, j].exp()
            loss = loss + physical_weight * F.smooth_l1_loss(pred / .45, true / .45, beta=beta)
    return loss


def decode(raw, anchor, target):
    """Return Cartesian GeV/c, spherical quantities and unclipped diagnostics in row order."""
    if not torch.isfinite(raw).all():
        raise FloatingPointError("Nonfinite adapter output")
    mag, dphi, eta = raw.unbind(-1)
    polar, phi = theta(eta), wrap(dphi + anchor)
    value = native(mag, target)
    pt = value * polar.sin() if target == "logp" else value
    p = value if target == "logp" else pt / polar.sin()
    vector = torch.stack((pt * phi.cos(), pt * phi.sin(), p * polar.cos()), dim=1)
    return dict(vector=vector, p=p, pt=pt, theta=polar, phi=phi, raw=raw, anchor=anchor)


@torch.inference_mode()
def predict(heads, bank, target="invpt"):
    """Also supports a single scalar head for validation and checkpoint selection."""
    for head in heads.values():
        head.eval()
    chunks = []
    for start in range(0, len(bank.anchor), 512):
        batch = bank[np.arange(start, min(start + 512, len(bank.anchor)))]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.tokens.is_cuda):
            outputs = {role: head(batch) for role, head in heads.items()}
        order = COLUMNS if len(heads) == 3 else heads
        chunks.append(torch.cat([heads[k].denormalize(outputs[k]) for k in order], dim=-1))
    raw = torch.cat(chunks)
    if not torch.isfinite(raw).all():
        raise FloatingPointError("Nonfinite adapter output")
    if raw.shape[1] == 1:
        return raw[:, 0]
    return decode(raw, bank.anchor, target)
