"""Command line for source-disjoint sequential CVT reconstruction."""

import argparse
import json
from pathlib import Path

import torch

from .workflow import fit, load


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit-finder", help="Train sequential stages and calibrate on validation")
    export = commands.add_parser("export-candidates", help="Export predictions without reading labels")
    evaluate = commands.add_parser("evaluate", help="Apply both frozen thresholds to complete events")
    for command in (train, export, evaluate):
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument("--cache", help="memory or a scratch directory, omit for live execution")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--retention", type=float, default=.99)
    train.add_argument("--catalog", type=Path)
    train.add_argument("--backbone-root", type=Path)
    train.add_argument("--noise-run", type=Path, help="Reuse the frozen tagger from a compatible run")
    for command in (evaluate, export):
        command.add_argument("--upstream", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, help="Relocated copy of the same backbone")
    export.add_argument("--splits", nargs="+", choices=("train", "validation", "test"),
                        default=["train", "validation"])
    evaluate.add_argument("--split", choices=("validation", "test"), required=True)
    args = vars(parser.parse_args(argv))
    action = args.pop("command")
    if action == "fit-finder":
        fit(**args)
        return
    output = args.pop("output")
    roles = args.pop("splits", None) or [args.pop("split")]
    chain = load(**args)
    if not set(roles) <= chain.groups.keys() or len(set(roles)) != len(roles):
        parser.error("Requested split is unavailable or repeated")
    output.mkdir(parents=True, exist_ok=False)
    for role in roles:
        if action == "export-candidates":
            chain.candidates(role).save(output / f"{role}.npz")
        else:
            report = dict(chain.evaluate(role), dataset=chain.record["dataset"],
                          backbone_sha256=chain.record["backbone"]["sha256"],
                          fingerprints=chain.record["fingerprints"])
            (output / f"{role}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
