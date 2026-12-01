#!/usr/bin/env python3
"""Evaluate a track-finding adapter and write the historical loss/ARI log."""

import argparse
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from fm4npp.pretrained import add_backbone_arguments
from fm4npp.utils import YParams
from train.downstream.backbone_attachment import uses_frozen_backbone
from train.downstream.finding_backbone import configure_finding_attachment_for_evaluation
from train.downstream.legacy_backbone_paths import LEGACY_BACKBONE_PATHS
from train.downstream.track_finding_trainer import DownstreamTrainer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml_config", required=True, help="Path to the model YAML")
    parser.add_argument("--config", required=True, help="Model profile within the YAML")
    parser.add_argument("--checkpoint", help="Adapter checkpoint path. Defaults to the historical run path.")
    parser.add_argument("--run_num", default="0", help="Run number / seed identifier")
    parser.add_argument("--root_dir", default="/home/shuhang/FM4NPP/downstream_eval/",
                        help="Directory for evaluation output")
    parser.add_argument("--eventnumber", type=int, default=70000, help="Number of evaluation events")
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--global_log_dir", default="globallogs")
    parser.add_argument("--usepretrain", action="store_true", help="Require frozen backbone features")
    parser.add_argument("--no-pretrain", dest="usepretrain", action="store_false",
                        help="Require AdapterOnly inputs")
    parser.set_defaults(usepretrain=None)
    parser.add_argument("--pretrained_ckpt", help="Path to the matching backbone checkpoint")
    add_backbone_arguments(parser)
    args = parser.parse_args(argv)

    params = YParams(os.path.abspath(args.yaml_config), args.config)
    if args.eventnumber < 1 or args.eval_batch_size < 1:
        parser.error("Evaluation event count and batch size must be positive")
    suffix = "_nopretrain" if args.usepretrain is False else ""
    checkpoint_path = args.checkpoint or (
        f"/home/shuhang/FM4NPP/downstream_log/"
        f"{args.config}_nerf_tracking_head_d{args.eventnumber}_{args.run_num}{suffix}_checkpoint.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    forward = checkpoint.get("forward_config") or {}
    reference = args.pretrained_ckpt
    if ("backbone_options" not in forward and "conventional_audit" not in checkpoint
            and reference is None and args.backbone is None
            and not getattr(params, "pretrained_ckpt", None)
            and not getattr(params, "pretrained_backbone", None)
            and args.usepretrain is not False):
        reference = LEGACY_BACKBONE_PATHS.get(args.config)
    options = configure_finding_attachment_for_evaluation(
        params, checkpoint, enabled=args.usepretrain, checkpoint=reference,
        backbone=args.backbone, catalog=args.backbone_catalog, root=args.backbone_root,
    )
    del checkpoint
    frozen = uses_frozen_backbone(params, options)
    suffix = "" if frozen else "_nopretrain"
    params.update_params({
        "log_file_name": f"{args.config}_eval_tracking_head_d{args.eventnumber}_{args.run_num}{suffix}.log",
        "limit_data": True,
        "limit_size": args.eventnumber,
        "limit_test_data": True,
        "limit_test_size": args.eventnumber,
        "batch_size": args.eval_batch_size,
        "valid_batch_size": args.eval_batch_size,
        "drop_last_test": False,
        "return_reg_test": True,
        "num_embedder_layers": 0,
    })
    if getattr(params, "reader_type", None) == "hdf5":
        params["validation_split"] = getattr(params, "test_split", "test")
    elif not getattr(params, "data_root_test", None):
        params["data_root_test"] = "/mldata/sli/sphenix_fm/pp_test_9k/"
    for key, value in {
        "loss_matched_ce_weight": 0.5, "loss_unmatched_ce_weight": 0.1,
        "loss_dice_weight": 1, "loss_focal_weight": 30,
    }.items():
        if key not in params:
            params[key] = value

    log_dir = Path(args.root_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    trainer = DownstreamTrainer(params, args)
    try:
        trainer.launch()
        trainer.inference(checkpoint_path=checkpoint_path, pretrain=frozen,
                          logfile=str(log_dir / params.log_file_name))
    finally:
        trainer.cleanup()


if __name__ == "__main__":
    main()
