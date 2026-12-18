"""Fit one head or a full recipe using common frozen training and validation banks."""
from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
import torch

from .checkpoints import FORMAT, SELECTION, assemble, restore, selected
from .features import atomic_save
from .model import (PRESETS, TARGETS, HeadSpec, MomentumHead, native, normalize,
                    objective, predict, targets, theta, wrap)
from .tracks import check_splits, fingerprint


@dataclass(frozen=True)
class Settings:
    steps: int = 30000
    batch_size: int = 128
    seed: int = 43
    lr: float = .0008
    warmup: int = 256
    validate_every: int | None = None
    beta: float = .2
    physical_weight: float = .5
    target: str = "invpt"

    def __post_init__(self):
        if self.steps < 1 or self.batch_size < 1 or self.warmup < 0 or self.seed < 0:
            raise ValueError("Invalid training schedule")
        if self.validate_every is not None and self.validate_every < 1:
            raise ValueError("Expected a positive validation interval")
        if not all(map(math.isfinite, (self.lr, self.beta, self.physical_weight))):
            raise ValueError("Expected finite learning rate and loss parameters")
        if self.target not in TARGETS or self.lr <= 0 or self.beta <= 0 or self.physical_weight < 0:
            raise ValueError("Invalid target, learning rate or loss parameters")

    def rate(self, step):
        if step <= self.warmup:
            return self.lr * (.2 + .8 * step / self.warmup)
        fraction = (step - self.warmup) / (self.steps - self.warmup)
        floor = min(1e-5, self.lr)
        return floor + (self.lr - floor) * (1 + math.cos(math.pi * fraction)) / 2

    def checks(self, size):
        if self.validate_every:
            return set(range(self.validate_every, self.steps, self.validate_every)) | {self.steps}
        coverage = math.ceil(size / self.batch_size)
        schedule = (coverage, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1000, 1500, 2000,
                    3000, 4500, 6000, 8000, 10000, 12500, 15000, 18000, 21000, 24000, 27000)
        return {s for s in schedule if coverage <= s < self.steps} | {self.steps}


def batches(size, cfg, start):
    """Replay the reference PCG64 stream including the partial batch of each epoch."""
    rng = np.random.default_rng([26120205, cfg.seed])
    epoch, offset = divmod(start, math.ceil(size / cfg.batch_size))
    for _ in range(epoch):
        rng.permutation(size)
    while True:
        order = rng.permutation(size)
        for i in range(offset * cfg.batch_size, size, cfg.batch_size):
            yield order[i:i + cfg.batch_size]
        offset = 0


def score(head, validation, truth, target, polar):
    role = head.spec.role
    output = predict({role: head}, validation, target)
    if role == "polar":
        angle = torch.atan2(truth[:, :2].norm(dim=1), truth[:, 2])
        error = torch.rad2deg(theta(output) - angle)
    elif role == "azimuth":
        angle = torch.atan2(truth[:, 1], truth[:, 0])
        error = torch.rad2deg(wrap(output + validation.anchor - angle))
    elif role == "magnitude":
        p = native(output, target)
        if target != "logp":
            p = p / polar.sin()
        error = 1000 * (p - truth.norm(dim=1))
    else:
        error = 1000 * (output["vector"] - truth).norm(dim=1)
    return float(error.abs().mean())


def fit(spec, cfg, contract, train, validation, gold, truth, roster, directory, polar_path, resume):
    role, device = spec.role, gold.device
    run = dict(format=FORMAT, encoder=contract, target=cfg.target, settings=asdict(cfg),
               roster=roster, polar_sha256=None, spec=asdict(spec))
    polar = None
    if role == "magnitude" and cfg.target != "logp":
        record = torch.load(polar_path, map_location="cpu", weights_only=True)
        model = restore(record, "polar", contract, device)
        if record["meta"]["roster"] != roster:
            raise ValueError("Polar validation or training roster differs")
        polar = theta(predict({"polar": model}, validation))
        run["polar_sha256"] = record["sha256"]

    restart = directory / f"{role}.restart.pt"
    path = directory / f"{role}.pt"
    torch.manual_seed(cfg.seed)
    head = MomentumHead(spec, contract).to(device)
    labels = normalize(head, gold)
    regular = [p for k, p in head.named_parameters() if k != "depth_logits"]
    groups = [dict(params=regular, weight_decay=.05)]
    if head.depth_logits is not None:
        groups.append(dict(params=[head.depth_logits], weight_decay=0.))
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr, fused=device.type == "cuda")
    start, history, best = 0, [], None
    if resume and restart.exists():
        saved = torch.load(restart, map_location="cpu", weights_only=True)
        if saved["run"] != run or saved["device"] != device.type:
            raise ValueError("Restart settings, roster, encoder or selection dependency changed")
        head.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        start, history, best = saved["step"], saved["history"], saved["best"]
        restore(best, role, contract, "cpu")
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    elif path.exists() or restart.exists():
        raise FileExistsError(f"Use a fresh directory or resume {role}")

    stream = batches(len(labels), cfg, start)
    checks = cfg.checks(len(labels))
    for step in range(start + 1, cfg.steps + 1):
        rows = next(stream)
        for i, group in enumerate(optimizer.param_groups):
            group["lr"] = cfg.rate(step) * (3 if i else 1)
        head.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = head(train[rows])
        loss = objective(head, output, labels[rows], cfg.target,
                         beta=cfg.beta, physical_weight=cfg.physical_weight)
        loss.backward()
        limit = 10. if role in ("shared", "magnitude") else 1.
        torch.nn.utils.clip_grad_norm_(head.parameters(), limit, error_if_nonfinite=True)
        optimizer.step()
        if step in checks:
            value = score(head, validation, truth, cfg.target, polar)
            if not math.isfinite(value) or not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {role} loss or metric at {step}")
            history.append(dict(step=step, loss=float(loss.detach()), score=value))
            if best is None or value < best["meta"]["score"]:
                best = selected(head, run, step, value)
            atomic_save(dict(run=run, step=step, device=device.type, state=head.state_dict(),
                             optimizer=optimizer.state_dict(), best=best, history=history,
                             rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                        restart)
            print(f"{role} step {step} {SELECTION[role]}={value:.6g}", flush=True)
    atomic_save(best, path)
    return path


def train(encoder, train_tracks, validation_tracks, directory, *, settings=Settings(), recipe="P0750",
          head="all", overrides=None, polar=None, cache=None, resume=False):
    check_splits(train_tracks, validation_tracks)
    directory = Path(directory)
    roles = PRESETS[recipe]
    overrides = overrides or {}
    if (head != "all" and head not in roles) or not set(overrides) <= set(roles):
        raise ValueError("Requested head is incompatible with the recipe")
    if polar and (head != "magnitude" or settings.target == "logp"):
        raise ValueError("An external polar head applies only to a separate pT-based fit")
    if head == "magnitude" and settings.target != "logp" and not polar:
        raise ValueError("Select a polar head first and pass its path for magnitude selection")
    specs = {}
    for role, (width, hidden) in roles.items():
        if head in ("all", role):
            config = dict(width=width, hidden=hidden)
            config.update(overrides.get(role, {}))
            specs[role] = HeadSpec(role, **config)
    banks = [encoder.prefill(t, cache) for t in (train_tracks, validation_tracks)]
    roster = [dict(inputs=t.inputs_hash(), truth=fingerprint(t.truth), tracks=len(t.keys))
              for t in (train_tracks, validation_tracks)]
    gold = targets(torch.as_tensor(train_tracks.truth, device=encoder.device), banks[0].anchor, settings.target)
    truth = torch.as_tensor(validation_tracks.truth, device=encoder.device)
    paths = {}
    for role, spec in specs.items():
        paths[role] = fit(spec, settings, encoder.contract, *banks, gold, truth, roster, directory,
                          paths.get("polar", polar), resume)
    if head != "all":
        return paths[head]
    bundle = directory / "bundle.pt"
    assemble(paths, bundle)
    return bundle
