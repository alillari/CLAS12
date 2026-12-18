"""Short end-to-end CUDA check using a published HDF5 directory and a trusted catalog."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ruamel.yaml import YAML

from train.downstream.backbone_attachment import read_backbone_features
from train.downstream.sequential.candidates import Candidates
from train.downstream.sequential.data import Events
from train.downstream.sequential.policy import Policy
from train.downstream.sequential.workflow import fit, load, read_recipe


@torch.no_grad()
def check_prefix(chain):
    """Check valid residuals when the last batch and the right-hand padding differ."""
    events, _, _, _ = next(chain.stream("validation", supervised=False))
    points = events.points[events.point_ids >= 0]
    if not len(points):
        raise ValueError("The first validation batch has no clusters")
    device = chain.device
    results = {}
    for n in (127, 128, 129, 405):
        x = points.repeat(1 + n // len(points), 1)[:n][None]
        single = Events(events.plan_id, events.split, events.keys[:1], x, torch.arange(n)[None])
        states = chain.prefill(single)
        padded = x.new_full((32, n + 128 + (-n % 128), 3), -100.)
        rows = min(len(events.keys), 31)
        width = min(padded.shape[1], events.points.shape[1])
        padded[:rows, :width] = events.points[:rows, :width]
        padded[-1, :n] = x[0]
        reference = read_backbone_features(chain.prefill.model, padded.to(device), chain.prefill.policy)
        reference = reference[chain.prefill.layers, -1:, :n].float()
        drift = float((states - reference).norm() / states.norm().clamp_min(1.e-8))
        if not np.isfinite(drift) or drift > 1.e-4:
            raise ValueError(f"Relative prefix drift at {n} clusters: {drift}")
        results[n] = drift
    return results


def smoke(args, root):
    recipe = read_recipe(args.config)
    recipe["catalog"] = str((args.config.parent / recipe["catalog"]).resolve())
    recipe["batch_size"] = 32
    recipe["limits"] = dict(noise=65, finder=65, train=33, validation=65)
    recipe["noise"]["epochs"] = recipe["finder"]["epochs"] = 1
    recipe["fit_control"] = True
    config = root / "recipe.yaml"
    with config.open("w") as stream:
        YAML().dump(recipe, stream)
    run = root / "run"
    with TemporaryDirectory(dir=root) as cache:
        chain = fit(config, args.data_root, run, device="cuda", backbone=args.backbone,
                    backbone_root=args.backbone_root,
                    retention=.999, calibrate_retention=[.99], cache=cache)
        drift = check_prefix(chain)
        policies = [Policy("unfiltered"), Policy(retention=.99), Policy("unfiltered", "after", .99, .3, 4)]
        expected = [chain.candidates("validation", policy) for policy in policies]
        del chain
    cold = load(run, args.data_root, device="cuda")
    for policy, rows in zip(policies, expected):
        path = root / f"{policy.finder}-{policy.placement}.npz"
        rows.save(path)
        saved = Candidates.load(path)
        replay = cold.candidates("validation", policy)
        for field in vars(saved):
            np.testing.assert_equal(getattr(saved, field), getattr(replay, field))
    return dict(backbone=args.backbone, validation_events=len(expected[0].source_id),
                prefix_relative_drift=drift, exact_replays=len(policies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--backbone-root", type=Path, required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--config", type=Path, default=Path("scripts/configs/sequential_tracking.yaml"))
    with TemporaryDirectory() as directory:
        print(json.dumps(smoke(parser.parse_args(), Path(directory))))
