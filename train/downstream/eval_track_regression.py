#!/usr/bin/env python3
"""Evaluation script for downstream track-property regression."""
import os
import sys
import argparse
import gc

import torch

# make sure the FM4NPP modules can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


from fm4npp.pretrained import add_backbone_arguments
from fm4npp.utils import YParams
from train.downstream.backbone_attachment import configure_attachment_for_evaluation, uses_frozen_backbone
from train.downstream.legacy_backbone_paths import LEGACY_BACKBONE_PATHS
from train.downstream.track_regression_trainer import DownstreamTrainer


def configure_evaluation_data(params, samples, batch_size, split=None):
    """Select the reporting cohort, independently of the training-size limit."""
    if samples < 1 or batch_size < 1:
        raise ValueError('Evaluation samples and batch size must be positive')
    for key, value in dict(limit_data=True, limit_size=samples, batch_size=batch_size,
            valid_batch_size=batch_size, limit_test_data=True, limit_test_size=samples,
            drop_last_test=False).items():
        params[key] = value
    if split is not None or getattr(params, 'reader_type', 'ragged_mmap') == 'hdf5':
        params['validation_split'] = split or getattr(params, 'test_split', 'test')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluation script for track-property regression downstream tasks"
    )
    parser.add_argument(
        "--yaml_config",
        type=str,
        required=True,
        help="Path to the YAML config file",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Model config name (e.g. d9_m64_k30_p20)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained downstream regression checkpoint",
    )
    parser.add_argument(
        "--run_num",
        type=str,
        default="0",
        help="Run number / seed identifier",
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default="/home/shuhang/FM4NPP/downstream_eval/",
        help="Root directory to store evaluation outputs",
    )
    parser.add_argument(
        "--eventnumber",
        type=int,
        default=70000,
        help="Number of events (samples) to evaluate",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=1,
        help="Batch size for evaluation",
    )
    parser.add_argument('--evaluation-split', default=None,
                        help='Reporting split; defaults to the HDF5 test split. Use validation to reproduce validation loss.')
    parser.add_argument(
        "--usepretrain",
        action="store_true",
        help="Require frozen backbone features",
    )
    parser.add_argument("--no-pretrain", dest="usepretrain", action="store_false",
                        help="Require AdapterOnly inputs")
    parser.set_defaults(usepretrain=None)
    add_backbone_arguments(parser)
    parser.add_argument(
        "--pretrained_ckpt",
        default=None,
        help="Optional pretrained backbone checkpoint",
    )
    parser.add_argument("--global_log_dir", default='globallogs', type=str, help="Global dir to store logging only")
    args = parser.parse_args(argv)

    # Prepare hyperparameters
    params = YParams(os.path.abspath(args.yaml_config), args.config)
    configure_evaluation_data(params, args.eventnumber, args.eval_batch_size, args.evaluation_split)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    reference = args.pretrained_ckpt
    if ("backbone_options" not in checkpoint and reference is None and args.backbone is None
            and not getattr(params, "pretrained_ckpt", None)
            and not getattr(params, "pretrained_backbone", None)
            and (args.usepretrain is True or
                 (args.usepretrain is None and checkpoint.get("use_pretrained_backbone") is True))):
        reference = LEGACY_BACKBONE_PATHS.get(args.config)
    options = configure_attachment_for_evaluation(
        params, checkpoint, enabled=args.usepretrain, checkpoint=reference,
        backbone=args.backbone, catalog=args.backbone_catalog, root=args.backbone_root,
    )
    del checkpoint
    params.log_file_name = f"{args.config}_eval_{params.task}_d{params.limit_size}_{args.run_num}.log"
    params.num_embedder_layers = 0
    # Ensure output directory exists
    log_dir = args.root_dir
    os.makedirs(log_dir, exist_ok=True)
    logfile = os.path.join(log_dir, params.log_file_name)

    # Launch and run inference
    params["checkpoint_selection"] = "validation_loss"
    from train.downstream.regression_utils import resolve_regression_loss
    configured_loss = getattr(params, "regression_loss", None)
    if configured_loss in {"physical_resolution_l1", "physical_resolution_relative_huber"}:
        configured_loss = None
    params["regression_loss"] = resolve_regression_loss(params.task, configured_loss)
    trainer = DownstreamTrainer(params, args)
    try:
        trainer.launch()
        trainer.inference(
            checkpoint_path=args.checkpoint,
            pretrain=uses_frozen_backbone(params, options),
            logfile=logfile,
        )
    finally:
        trainer.cleanup()

    # Free GPU memory
    torch.cuda.empty_cache()
    gc.collect()

if __name__ == "__main__":
    main()
