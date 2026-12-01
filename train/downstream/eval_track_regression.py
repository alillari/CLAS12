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

    # Site-local fallback for historical runs.
    model2ckpt = {
        'd9_m5_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m5_k5.ckpt',
        'd9_m1_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m1_k5.ckpt',
        'd9_m3_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m3_k5.ckpt',
        'd9_m4_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m4_k5.ckpt',
        'd9_m4_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m4_k5.ckpt',
        'd9_m5_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m5_k5.ckpt',
        'd9_m1_k30_p20':'/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m1_k30.ckpt',
        'd9_m3_k30_p20':'/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m3_k30.ckpt',
        'd9_m4_k30_p20':'/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m4_k30.ckpt',
        'd9_m5_k30_p20':'/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/pp_nerf_m5_k30.ckpt',
        'd9_m64_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/m64_k5_debugged.ckpt',
        'd9_m64_k30_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/m64_k30.ckpt',
        'd9_m96_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/m96_k5.ckpt',
        'd9_m96_k30_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/m96_k30.ckpt',
        'd9_m128_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/m128_k5.ckpt',   
        'd9_m128_k30_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/m128_k30.ckpt',
        'd9_m192_k5_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/m192_k5.ckpt',
        'd9_m192_k30_p20': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/m192_k30.ckpt',
        'ablate_reference': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_reference.ckpt',
        'ablate_pe_PROJ': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_pe_PROJ.ckpt',
        'ablate_pe_FF': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_pe_FF.ckpt',
        'ablate_pe_CPE': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_pe_CPE.ckpt',
        'ablate_order_RPE': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_order_RPE.ckpt',
        'ablate_order_REP': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_order_REP.ckpt',
        'ablate_order_PER': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_order_PER.ckpt',
        'ablate_embedconcat': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_embedconcat.ckpt',
        'ablate_lossreweight': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_lossreweight.ckpt',
        'ablate_space_filling_hilbert': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_space_filling_hilbert.ckpt',
        'ablate_space_filling_z': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_space_filling_z.ckpt',
        'ablate_novoxelize': '/mldata/sli/sphenix_fm/pretrained_checkpoints/pretrained_models/ablate_novoxelize.ckpt',
    }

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
        reference = model2ckpt.get(args.config)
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
