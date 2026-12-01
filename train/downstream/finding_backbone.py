"""Track finder backbone options and compatibility with the conventional audit."""

from train.downstream.backbone_attachment import (
    configure_attachment_for_evaluation, saved_backbone_options,
)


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


def configure_finding_attachment_for_evaluation(params, checkpoint_data, **kwargs):
    """Restore native, conventional-audit, or historical finder metadata."""
    forward = dict(checkpoint_data.get("forward_config") or {})
    options = checkpoint_backbone_options(checkpoint_data)
    if options is not None:
        forward["backbone_options"] = options
    elif "use_pretrained_backbone" not in forward:
        attributes = checkpoint_data.get("params", {})
        old = {**attributes.get("params", {}), **attributes}
        if "pretrained_ckpt" in old:
            forward["use_pretrained_backbone"] = old["pretrained_ckpt"] is not None
    return configure_attachment_for_evaluation(params, forward, **kwargs)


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
