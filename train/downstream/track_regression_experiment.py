#!/usr/bin/env python3
"""One-configuration track-regression training entrypoint."""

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
from train.downstream.backbone_attachment import (
    apply_attachment_overrides, configure_attachment, uses_frozen_backbone,
)
from fm4npp.utils import YParams
from fm4npp.artifact_paths import artifact_path
from train.downstream.regression_features import regression_encoding_config
from train.downstream.regression_utils import validate_regression_training
from train.downstream.validation_config import configure_validation
from train.downstream.physics_checkpoints import MOMENTUM_TASKS, resolve_config as resolve_physics_config, selection_mode

try:
    from .track_regression_trainer import DownstreamTrainer, require_single_process
except ImportError:
    from track_regression_trainer import DownstreamTrainer, require_single_process


@dataclass
class TrackRegressionExperimentConfig:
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
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _write_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as stream:
        json.dump(json_safe(payload), stream, indent=2, allow_nan=False)


def resolve_params(config: TrackRegressionExperimentConfig) -> YParams:
    params = YParams(os.path.abspath(config.yaml_config), config.config)
    validate_regression_training(params.params)

    if not hasattr(params, "task"):
        raise ValueError(
            "YAML config must define task: one of ['mom', 'momentum', "
            "'pt_phi_eta', 'p_phi_theta', "
            "'3vertex', '3vtx', 'Zvtx', 'Zvertex']"
        )

    params["continue_from_best"] = True
    params["batch_size"] = int(config.train_batch_size)
    params["limit_data"] = True
    params["limit_size"] = int(config.eventnumber)
    params["num_embedder_layers"] = 0

    if config.checkpoint_dir is not None:
        params["checkpoint_dir"] = os.path.abspath(config.checkpoint_dir)
    if config.seed is not None:
        params["seed"] = int(config.seed)

    apply_attachment_overrides(params, config)
    configure_attachment(
        params, enabled=config.usepretrain, checkpoint=config.pretrained_ckpt,
        backbone=config.backbone, catalog=config.backbone_catalog, root=config.backbone_root,
    )

    params["log_file_name"] = config.log_file_name or (
        f"{config.config}_nerf_{params.task}_d{params.limit_size}_{config.run_num}.log"
    )
    if not params.log_file_name.endswith(".log"):
        params["log_file_name"] = f"{params.log_file_name}.log"
    params["checkpoint_file_name"] = config.checkpoint_file_name or (
        params.log_file_name.rsplit(".", 1)[0] + "_checkpoint.pth"
    )
    params["checkpoint_selection"] = selection_mode(params.params)
    if params.task in MOMENTUM_TASKS:
        physics = dict(getattr(params, "physics_checkpoint", None) or {})
        if getattr(params, "reader_type", None) == "hdf5":
            physics.setdefault("momentum_scale_to_gev", 1.0)
        params["physics_checkpoint"] = resolve_physics_config(params.task, physics)
    for key, value in configure_validation(dict(params.params)).items():
        params[key] = value
    return params


def train_experiment(
    config: TrackRegressionExperimentConfig,
    optuna_trial: Any | None = None,
    metrics_callback: Any | None = None,
) -> dict[str, Any]:
    """Train one resolved downstream track-regression configuration."""

    require_single_process()
    params = resolve_params(config)
    set_global_seed(
        getattr(params, "seed", None),
        deterministic=bool(getattr(params, "deterministic", False)),
    )
    if config.resolved_config_path:
        _write_json(config.resolved_config_path, params.params)

    trainer = DownstreamTrainer(params, config)
    use_backbone = uses_frozen_backbone(params, trainer.backbone_options)
    try:
        trainer.launch()
        trainer.train(
            pretrain=use_backbone,
            train_from_checkpoint=False,
            checkpoint_path=None,
            optuna_trial=optuna_trial,
            metrics_callback=metrics_callback,
        )

        summary_path = config.artifact_summary or os.path.join(
            params.checkpoint_dir,
            params.log_file_name.rsplit(".", 1)[0] + "_artifacts.json",
        )
        selection = {
            "checkpoint_selection": trainer.checkpoint_selection,
            "checkpoint_selection_status": getattr(params, "checkpoint_selection_status", "validation_loss"),
            "best_loss_step": trainer.best_loss_step,
            "best_loss_epoch": trainer.best_loss_epoch,
            "validation_sample_limit": params.limit_test_size if getattr(params, "limit_test_data", False) else None,
            "validation_batch_size": params.valid_batch_size,
        }
        artifact_summary = {
            **selection,
            "config": config.config,
            "run_num": config.run_num,
            "yaml_config": os.path.abspath(config.yaml_config),
            "usepretrain": use_backbone,
            "backbone_options": trainer.backbone_options,
            "backbone_sha256": getattr(trainer, "backbone_sha256", None),
            "backbone_reference_sha256": getattr(trainer, "backbone_reference_sha256", None),
            "pretrained_ckpt": params.pretrained_ckpt,
            "pretrained_backbone": getattr(params, "pretrained_backbone", None),
            "experiment_dir": getattr(params, "experiment_dir", None),
            "checkpoint_dir": os.path.abspath(params.checkpoint_dir),
            "log_file": getattr(params, "training_log_path", None),
            "checkpoint": getattr(params, "trained_checkpoint_path", None),
            "best_loss": json_safe(getattr(trainer, "best_loss", None)),
            "best_step": json_safe(getattr(trainer, "best_step", None)),
            "best_epoch": json_safe(getattr(trainer, "best_epoch", None)),
            "final_step": json_safe(getattr(trainer, "global_step", None)),
            "eventnumber": int(config.eventnumber),
            "train_batch_size": int(config.train_batch_size),
            "seed": json_safe(getattr(params, "seed", None)),
            "task": json_safe(getattr(params, "task", None)),
            "regression_target_stats": json_safe(getattr(params, "regression_target_stats", None)),
            "regression_target_columns": json_safe(getattr(trainer, "regression_target_stats", {}).get("columns")),
            "embed_dim": json_safe(getattr(params, "embed_dim", None)),
            "base_dim": json_safe(getattr(params, "base_dim", None)),
            "num_layers_backbone": json_safe(getattr(params, "num_layers_backbone", None)),
            "mambaversion": json_safe(getattr(params, "mambaversion", None)),
            "backbone_version": backbone_version(params),
            "adapter_version": adapter_options(params)["adapter_version"],
            "adapter_ssm_initialization": trainer.adapter_ssm_initialization,
            "adapter_initialization_seed": trainer.adapter_initialization_seed,
            "backbone_encoding": regression_encoding_config(params),
            "hostname": socket.gethostname(),
            "git_commit": git_commit(),
            "data_root": json_safe(getattr(params, "data_root", None)),
            "data_root_test": json_safe(getattr(params, "data_root_test", None)),
        }
        _write_json(summary_path, artifact_summary)
        print(f"Wrote training artifact summary to {summary_path}")

        return {
            **selection,
            "best_val_loss": json_safe(getattr(trainer, "best_loss", None)),
            "best_step": json_safe(getattr(trainer, "best_step", None)),
            "best_epoch": json_safe(getattr(trainer, "best_epoch", None)),
            "checkpoint_path": getattr(params, "trained_checkpoint_path", None),
            "log_file": getattr(params, "training_log_path", None),
            "artifact_summary": os.path.abspath(summary_path),
            "final_metrics": {
                "best_loss": json_safe(getattr(trainer, "best_loss", None)),
                "final_step": json_safe(getattr(trainer, "global_step", None)),
            },
            "seed": json_safe(getattr(params, "seed", None)),
        }
    finally:
        trainer.cleanup()
        torch.cuda.empty_cache()
        gc.collect()
