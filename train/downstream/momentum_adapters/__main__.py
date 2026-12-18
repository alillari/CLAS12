"""Train, assemble and apply standalone track-local momentum heads."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .checkpoints import assemble, reconstruct
from .example import demo
from .features import CATALOG, Encoder
from .model import COLUMNS, PRESETS, TARGETS
from .tracks import Tracks, prepare
from .training import Settings, train


def metrics(results, truth):
    p = np.linalg.norm(truth, axis=1)
    theta = np.arctan2(np.linalg.norm(truth[:, :2], axis=1), truth[:, 2])
    dphi = results["phi"] - np.arctan2(truth[:, 1], truth[:, 0])
    out = dict(tracks=len(p), vector_mae_mev=float(1000 * np.linalg.norm(results["vector"] - truth, axis=1).mean()))
    for name, error in (("p_mev", 1000 * (results["p"] - p)),
                        ("theta_deg", np.degrees(results["theta"] - theta)),
                        ("phi_deg", np.degrees(np.arctan2(np.sin(dphi), np.cos(dphi))))):
        lo, hi = np.quantile(error, [.16, .84])
        out[name] = dict(bias=float(error.mean()), mae=float(np.abs(error).mean()),
                         half_width_68=float((hi - lo) / 2), p95_abs=float(np.quantile(np.abs(error), .95)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="Exercise fit and inference on CPU")
    export = commands.add_parser("prepare", help="Export primary tracks from CVT v2 HDF5")
    fit = commands.add_parser("train", help="Fit selected heads and save restart state")
    pack = commands.add_parser("assemble", help="Check selected weights and save a portable bundle")
    evaluate = commands.add_parser("evaluate", help="Reconstruct tracks and optionally score against truth")
    for cmd in (example, export, fit, pack, evaluate):
        cmd.add_argument("--output", type=Path, required=True)
    for cmd in (example, fit):
        cmd.add_argument("--recipe", choices=PRESETS, default="P0750")
    for cmd in (example, fit, evaluate):
        cmd.add_argument("--adapter-only", action="store_true", help="Use frozen input embeddings only")
    export.add_argument("--root", type=Path, required=True)
    export.add_argument("--split", required=True)
    export.add_argument("--events", type=int)
    for cmd in (fit, evaluate):
        source = cmd.add_mutually_exclusive_group(required=True)
        source.add_argument("--backbone", help="Catalog name")
        source.add_argument("--checkpoint", help="Trusted checkpoint with complete backbone config")
        cmd.add_argument("--catalog", type=Path, default=CATALOG)
        cmd.add_argument("--backbone-root", type=Path)
        cmd.add_argument("--cache", type=Path, help="Disposable directory for frozen features")
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    fit.add_argument("--train", required=True)
    fit.add_argument("--validation", required=True)
    fit.add_argument("--head", choices=["all", *COLUMNS, "shared"], default="all")
    fit.add_argument("--polar", type=Path, help="Selected polar weights for a separate magnitude fit")
    fit.add_argument("--architecture", type=Path, help="JSON object of per-role width, hidden, dropout overrides")
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--target", choices=TARGETS, default=Settings.target)
    for name in ("steps", "batch_size", "seed", "warmup", "validate_every", "lr", "beta", "physical_weight"):
        default = getattr(Settings, name)
        fit.add_argument("--" + name.replace("_", "-"), default=default,
                         type=float if isinstance(default, float) else int)
    for role in (*COLUMNS, "shared"):
        pack.add_argument("--" + role, type=Path)
    evaluate.add_argument("--bundle", type=Path, required=True)
    evaluate.add_argument("--tracks", required=True)

    args = parser.parse_args()
    if args.command == "demo":
        demo(args.output, args.recipe, args.adapter_only)
        return
    if args.command == "prepare":
        prepare(args.root, args.split, args.events).save(args.output)
        return
    if args.command == "assemble":
        paths = {r: getattr(args, r) for r in (*COLUMNS, "shared") if getattr(args, r)}
        assemble(paths, args.output)
        return

    encoder = Encoder(args.backbone or dict(checkpoint=args.checkpoint), root=args.backbone_root,
                      catalog=args.catalog, device=args.device, adapter_only=args.adapter_only)
    if args.command == "train":
        settings = Settings(**{k: getattr(args, k) for k in Settings.__dataclass_fields__})
        overrides = json.loads(args.architecture.read_text()) if args.architecture else None
        print(train(encoder, Tracks.load(args.train), Tracks.load(args.validation), args.output,
                    settings=settings, recipe=args.recipe, head=args.head, overrides=overrides,
                    polar=args.polar, cache=args.cache, resume=args.resume))
    else:
        tracks = Tracks.load(args.tracks)
        predictions = reconstruct(args.bundle, encoder, tracks, args.cache)
        if tracks.truth is not None:
            print(json.dumps(metrics(predictions, tracks.truth), indent=2, allow_nan=False))
            predictions["truth"] = tracks.truth
        with args.output.open("xb") as f:
            np.savez(f, **predictions)


if __name__ == "__main__":
    main()
