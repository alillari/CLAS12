"""Track finder backbone options and compatibility with the conventional audit."""

from collections.abc import Mapping
from train.downstream.backbone_attachment import (
    apply_backbone_options, configure_attachment, saved_backbone_options,
)


def configure_finding_checkpoint(params, *, backbone=None, **options):
    """Resolve a frozen reference with the base finder's eta serialization."""
    if getattr(params, "coord_system", "eta") != "eta":
        raise ValueError("Track finding on this data loader requires eta input coordinates")
    if backbone is None:
        params.pretrained_backbone = _eta_descriptor(getattr(params, "pretrained_backbone", None))
    else:
        backbone = _eta_descriptor(backbone)
    return configure_attachment(params, backbone=backbone, **options)


def checkpoint_backbone_options(checkpoint):
    """Return explicit native settings or the verified audit format's settings."""
    forward = checkpoint.get("forward_config") or {}
    saved = saved_backbone_options(forward)
    if saved is not None:
        return saved

    audit = checkpoint.get("conventional_audit")
    if audit is None:
        return None
    options_by_arm = {
        "B": ("checkpoint", "final_normalized", "pretrained_final_norm"),
        "C": ("random", "final_normalized", "random_final_norm"),
        "D": ("checkpoint", "layer_mixture", "pretrained_weighted_residuals"),
        "D_random": ("random", "layer_mixture", "random_weighted_residuals"),
    }
    if audit.get("arm") == "A" and audit.get("attachment") == "adapter_only":
        return None
    if audit.get("arm") not in options_by_arm:
        raise ValueError("Unrecognized conventional finder audit arm")
    source, readout, attachment = options_by_arm[audit["arm"]]
    random = source == "random"
    seed = audit.get("random_seed")
    if (audit.get("attachment") != attachment or random != (seed is not None)
            or not forward.get("use_pretrained_backbone") or not forward.get("backbone_sha256")):
        raise ValueError("Inconsistent conventional finder backbone metadata")
    if random and audit.get("control", {}).get("state_sha256") != forward["backbone_sha256"]:
        raise ValueError("Inconsistent conventional finder random backbone fingerprint")
    # The conventional audit exported on the GB10 image with PyTorch's high setting.
    return {"source": source, "readout": readout, "init_seed": seed,
            "init_recipe": "mamba3_native" if random else None, "matmul_precision": "high"}


def apply_checkpoint_backbone_options(params, checkpoint):
    """Use the saved forward configuration before building the backbone and head."""
    saved = checkpoint_backbone_options(checkpoint)
    apply_backbone_options(params, saved)
    return saved


def _eta_descriptor(selection):
    """The base catalog schema predates the explicit eta coordinate tag."""
    if not isinstance(selection, Mapping):
        return selection
    config = dict(selection.get("config") or {})
    if config.pop("coord_system", "eta") != "eta":
        raise ValueError("Track finding on this data loader requires eta input coordinates")
    return {**selection, "config": config}


def finding_head_state(checkpoint, *, inference):
    import torch

    state = {key.removeprefix("module."): value for key, value in checkpoint["model_state_dict"].items()}
    if ("backbone_options" not in (checkpoint.get("forward_config") or {})
            and checkpoint.get("conventional_audit", {}).get("arm") in ("B", "C")):
        checkpoint_backbone_options(checkpoint)
        weight = state.pop("weighted_avg_weights", None)
        if weight is None or weight.shape != (1,) or not torch.isfinite(weight).all():
            raise ValueError("Conventional final-layer head requires one finite archived mixing coefficient")
        if not inference:
            raise ValueError("Conventional final-layer heads can be imported for inference only")
    return state
