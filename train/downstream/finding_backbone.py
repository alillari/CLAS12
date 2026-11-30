"""Track finder backbone options and compatibility with the conventional audit."""

from collections.abc import Mapping
from numbers import Integral

RANDOM_SOURCES = ("random", "checkpoint_embed_random_body")
CHECKPOINT_SOURCES = ("checkpoint", "checkpoint_embed_random_body")
SOURCES = ("adapter_only", "checkpoint", *RANDOM_SOURCES)
READOUTS = ("layer_mixture", "final_normalized")


def configure_finding_checkpoint(params, *, backbone=None, **options):
    """Resolve a frozen reference with the base finder's eta serialization."""
    from fm4npp.pretrained import configure_pretrained_backbone

    if getattr(params, "coord_system", "eta") != "eta":
        raise ValueError("Track finding on this data loader requires eta input coordinates")
    if backbone is None:
        params.pretrained_backbone = _eta_descriptor(getattr(params, "pretrained_backbone", None))
    else:
        backbone = _eta_descriptor(backbone)
    return configure_pretrained_backbone(params, backbone=backbone, **options)


def finding_backbone_options(params):
    from fm4npp.models.frozen_backbone import MATMUL_PRECISIONS, RANDOM_INITIALIZATIONS
    from fm4npp.models.mamba_config import MAMBA_VERSIONS, backbone_version

    source = getattr(params, "backbone_source", None)
    has_checkpoint = bool(getattr(params, "pretrained_ckpt", None))
    if source is None:
        source = "checkpoint" if has_checkpoint else "adapter_only"
    if source not in SOURCES:
        raise ValueError(f"Unknown backbone_source {source!r}")
    if source in CHECKPOINT_SOURCES and not has_checkpoint:
        raise ValueError(f"backbone_source={source} requires a backbone checkpoint")
    if source == "adapter_only" and has_checkpoint:
        raise ValueError("backbone_source=adapter_only conflicts with a backbone checkpoint")

    readout = getattr(params, "backbone_readout", None)
    if readout is None:
        readout = "layer_mixture"
    if readout not in READOUTS:
        raise ValueError(f"Unknown backbone_readout {readout!r}")
    if readout == "final_normalized" and (
        source == "adapter_only" or backbone_version(params) not in MAMBA_VERSIONS
    ):
        raise ValueError("final_normalized requires a frozen Mamba backbone")

    seed = getattr(params, "backbone_init_seed", None)
    if source in RANDOM_SOURCES:
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
            raise ValueError("A random backbone requires an unsigned 64-bit backbone_init_seed")
        recipe = RANDOM_INITIALIZATIONS.get(backbone_version(params))
        if recipe is None:
            raise ValueError("Random frozen backbones require a verified Mamba1 or Mamba3 initialization")
    elif seed is not None:
        raise ValueError("backbone_init_seed requires a random backbone source")
    else:
        recipe = None

    precision = getattr(params, "backbone_matmul_precision", None)
    if precision is None and (source in RANDOM_SOURCES or readout == "final_normalized"):
        precision = "highest"
    if precision is not None and (precision not in MATMUL_PRECISIONS or source == "adapter_only"):
        raise ValueError("backbone_matmul_precision must be a valid precision on a frozen backbone")
    return {"source": source, "readout": readout, "init_seed": int(seed) if seed is not None else None,
            "init_recipe": recipe, "matmul_precision": precision}


def checkpoint_backbone_options(checkpoint):
    """Return explicit native settings or the verified audit format's settings."""
    forward = checkpoint.get("forward_config") or {}
    if "backbone_options" in forward:
        saved = forward["backbone_options"]
        if not isinstance(saved, Mapping) or set(saved) != {
            "source", "readout", "init_seed", "init_recipe", "matmul_precision",
        }:
            raise ValueError("Invalid track-finding checkpoint backbone options")
        return dict(saved)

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
    return {"source": source, "readout": readout, "init_seed": seed,
            "init_recipe": "mamba3_native" if random else None, "matmul_precision": "highest"}


def apply_checkpoint_backbone_options(params, checkpoint):
    """Use the saved forward configuration before building the backbone and head."""
    saved = checkpoint_backbone_options(checkpoint)
    if saved is None:
        return None
    for name in ("source", "readout", "init_seed", "matmul_precision"):
        key = "backbone_" + name
        requested = getattr(params, key, None)
        if requested is not None and requested != saved[name]:
            raise ValueError(f"{key} differs from the track-finding checkpoint")
        setattr(params, key, saved[name])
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
