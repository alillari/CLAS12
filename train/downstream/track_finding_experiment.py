#!/usr/bin/env python3
"""One-configuration track-finding training entrypoint."""

from __future__ import annotations

import gc
import json
import os
import random
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DOWNSTREAM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(DOWNSTREAM_DIR))

from fm4npp.models.mamba_config import backbone_version, adapter_options
from train.downstream.finding_backbone import configure_finding_checkpoint, finding_backbone_options
from fm4npp.utils import YParams
from fm4npp.datasets.track_eligibility import configure_primary_track_cut
from fm4npp.artifact_paths import artifact_path
from train.downstream.track_finding_contract import validate_track_finding_modes
from train.downstream.downstream_util import require_single_process

try:
    from .track_finding_trainer import DownstreamTrainer
except ImportError:
    from track_finding_trainer import DownstreamTrainer


@dataclass
class TrackFindingExperimentConfig:
    yaml_config: str
    config: str
    run_num: str = "0"
    root_dir: str = field(default_factory=lambda: artifact_path("downstream_log"))
    global_log_dir: str = "globallogs"
    eventnumber: int = 50000
    usepretrain: bool | None = None
    train_batch_size: int = 32
    pretrained_ckpt: str | None = None
    backbone: str | None = None
    backbone_catalog: str | None = None
    backbone_root: str | None = None
    checkpoint_dir: str | None = None
    log_file_name: str | None = None
    checkpoint_file_name: str | None = None
    artifact_summary: str | None = None
    resolved_config_path: str | None = None
    seed: int | None = None
    backbone_source: str | None = None
    backbone_readout: str | None = None
    backbone_init_seed: int | None = None
    backbone_matmul_precision: str | None = None


def set_global_seed(seed: int | None, deterministic: bool = False) -> None:
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    if deterministic and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not torch.isfinite(torch.tensor(value)):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    return str(value)


def git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except OSError:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _write_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as stream:
        json.dump(json_safe(payload), stream, indent=2, allow_nan=False)


def resolve_params(config: TrackFindingExperimentConfig) -> YParams:
    params = YParams(os.path.abspath(config.yaml_config), config.config)
    validate_track_finding_modes(vars(params), source=config.yaml_config)
    configure_primary_track_cut(params)
    batch_size = int(config.train_batch_size)
    params.update_params({
        "continue_from_best": True,
        "batch_size": batch_size,
        "local_batch_size": batch_size,
        "valid_batch_size": batch_size,
        "local_valid_batch_size": batch_size,
        "limit_data": True,
        "limit_size": int(config.eventnumber),
        # Keep checkpoint selection independent of the labeled-data budget.
        # The base config/manifest supplies a fixed validation event count.
        "limit_test_data": bool(getattr(params, "limit_test_data", True)),
        "return_dict": True,
        "return_reg_test": True,
        "adapter_sample_mode": "track_legacy",
        "validation_selection_metric": getattr(params, "validation_selection_metric", "dice"),
    })

    if config.checkpoint_dir is not None:
        params.checkpoint_dir = os.path.abspath(config.checkpoint_dir)
    if config.seed is not None:
        params.seed = int(config.seed)

    for key in ("backbone_source", "backbone_readout", "backbone_init_seed", "backbone_matmul_precision"):
        override = getattr(config, key)
        if override is not None:
            params[key] = override
    enabled = config.usepretrain
    if getattr(params, "backbone_source", None) == "adapter_only" and enabled is None:
        enabled = False
    configure_finding_checkpoint(
        params, enabled=enabled, checkpoint=config.pretrained_ckpt,
        backbone=config.backbone, catalog=config.backbone_catalog, root=config.backbone_root,
    )

    finding_backbone_options(params)

    params.log_file_name = config.log_file_name or (
        f"{config.config}_track_finding_d{params.limit_size}_{config.run_num}.log"
    )
    if not params.log_file_name.endswith(".log"):
        params.log_file_name = f"{params.log_file_name}.log"
    params.checkpoint_file_name = config.checkpoint_file_name or (
        params.log_file_name.rsplit(".", 1)[0] + "_checkpoint.pth"
    )
    return params


def train_experiment(
    config: TrackFindingExperimentConfig,
    optuna_trial: Any | None = None,
    metrics_callback: Any | None = None,
) -> dict[str, Any]:
    require_single_process("Track finding")
    params = resolve_params(config)
    set_global_seed(
        getattr(params, "seed", None),
        deterministic=bool(getattr(params, "deterministic", False)),
    )
    if config.resolved_config_path:
        _write_json(config.resolved_config_path, params.params)

    trainer = DownstreamTrainer(params, config)
    try:
        trainer.launch()
        use_frozen = trainer.backbone_options["source"] != "adapter_only"
        trainer.train(
            pretrain=use_frozen,
            train_from_checkpoint=False,
            checkpoint_path=None,
            optuna_trial=optuna_trial,
            metrics_callback=metrics_callback,
        )
        summary_path = config.artifact_summary or os.path.join(
            params.checkpoint_dir,
            params.log_file_name.rsplit(".", 1)[0] + "_artifacts.json",
        )
        artifact_summary = {
            "config": config.config,
            "run_num": config.run_num,
            "yaml_config": os.path.abspath(config.yaml_config),
            "usepretrain": use_frozen,
            "backbone_options": trainer.backbone_options,
            "backbone_sha256": trainer.backbone_sha256,
            "pretrained_ckpt": params.pretrained_ckpt,
            "pretrained_backbone": getattr(params, "pretrained_backbone", None),
            "experiment_dir": getattr(params, "experiment_dir", None),
            "checkpoint_dir": os.path.abspath(params.checkpoint_dir),
            "log_file": getattr(params, "training_log_path", None),
            "checkpoint": getattr(params, "trained_checkpoint_path", None),
            "best_loss": json_safe(getattr(trainer, "best_loss", None)),
            "best_ari": json_safe(getattr(trainer, "best_ARI", None)),
            "selection_metric": trainer.checkpoint_selection_metric,
            "best_selection_score": json_safe(trainer.best_selection_score),
            "best_step": json_safe(getattr(trainer, "best_step", None)),
            "best_epoch": json_safe(getattr(trainer, "best_epoch", None)),
            "validation_history_dir": getattr(params, "validation_history_dir", None),
            "validation_metrics_jsonl": getattr(params, "validation_metrics_jsonl", None),
            "validation_metrics_csv": getattr(params, "validation_metrics_csv", None),
            "final_step": json_safe(getattr(trainer, "global_step", None)),
            "eventnumber": int(config.eventnumber),
            "validation_events": json_safe(getattr(params, "max_validation_events", None)),
            "validation_interval_steps": json_safe(getattr(params, "val_interval_steps", None)),
            "train_batch_size": int(config.train_batch_size),
            "seed": json_safe(getattr(params, "seed", None)),
            "embed_dim": json_safe(getattr(params, "embed_dim", None)),
            "base_dim": json_safe(getattr(params, "base_dim", None)),
            "num_layers_backbone": json_safe(getattr(params, "num_layers_backbone", None)),
            "num_prototypes": json_safe(
                getattr(params, "num_prototypes", getattr(params, "max_gt_classes", None))
            ),
            "mambaversion": json_safe(getattr(params, "mambaversion", None)),
            "backbone_version": backbone_version(params),
            "adapter_version": adapter_options(params)["adapter_version"],
            "track_target_mode": json_safe(getattr(params, "track_target_mode", "signal_only")),
            "validation_ari_mode": json_safe(getattr(params, "validation_ari_mode", "signal")),
            "hostname": socket.gethostname(),
            "git_commit": git_commit(),
            "data_root": json_safe(getattr(params, "data_root", None)),
            "data_root_test": json_safe(getattr(params, "data_root_test", None)),
        }
        _write_json(summary_path, artifact_summary)
        print(f"Wrote training artifact summary to {summary_path}")
        return {
            "best_val_loss": json_safe(getattr(trainer, "best_loss", None)),
            "best_val_ari": json_safe(getattr(trainer, "best_ARI", None)),
            "selection_metric": trainer.checkpoint_selection_metric,
            "best_selection_score": json_safe(trainer.best_selection_score),
            "best_step": json_safe(getattr(trainer, "best_step", None)),
            "best_epoch": json_safe(getattr(trainer, "best_epoch", None)),
            "checkpoint_path": getattr(params, "trained_checkpoint_path", None),
            "validation_history_dir": getattr(params, "validation_history_dir", None),
            "log_file": getattr(params, "training_log_path", None),
            "artifact_summary": os.path.abspath(summary_path),
            "seed": json_safe(getattr(params, "seed", None)),
        }
    finally:
        trainer.cleanup()
        torch.cuda.empty_cache()
        gc.collect()
