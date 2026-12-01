"""Shared source, readout and checkpoint contract for frozen downstream backbones."""

from collections.abc import Mapping
from numbers import Integral

RANDOM_SOURCES = ("random", "checkpoint_embed_random_body")
CHECKPOINT_SOURCES = ("checkpoint", "checkpoint_embed_random_body")
SOURCES = ("adapter_only", "checkpoint", *RANDOM_SOURCES)
READOUTS = ("layer_mixture", "final_normalized")
OPTION_NAMES = ("source", "readout", "init_seed", "matmul_precision")


def add_attachment_arguments(parser):
    parser.add_argument("--backbone-source", choices=SOURCES)
    parser.add_argument("--backbone-readout", choices=READOUTS)
    parser.add_argument("--backbone-init-seed", type=int)
    parser.add_argument("--backbone-matmul-precision", choices=("highest", "high", "medium"))


def apply_attachment_overrides(params, overrides):
    for name in OPTION_NAMES:
        key = "backbone_" + name
        value = getattr(overrides, key, None)
        if value is not None:
            params[key] = value


def configure_attachment(params, *, enabled=None, checkpoint=None, backbone=None,
                         fallback_checkpoint=None, **kwargs):
    from fm4npp.pretrained import configure_pretrained_backbone

    source = getattr(params, "backbone_source", None)
    if source == "adapter_only":
        if enabled or checkpoint or backbone:
            raise ValueError("AdapterOnly cannot use an explicit backbone checkpoint")
        enabled = False
    elif source in CHECKPOINT_SOURCES:
        if enabled is False:
            raise ValueError(f"backbone_source={source} requires a backbone checkpoint")
        enabled = True
    elif source == "random" and enabled is True:
        # A checkpoint may supply architecture/input settings. Its weights are unused.
        enabled = None
    if (fallback_checkpoint and enabled is not False and source != "random"
            and not any((checkpoint, backbone, getattr(params, "pretrained_ckpt", None),
                         getattr(params, "pretrained_backbone", None)))):
        checkpoint = fallback_checkpoint
    configure_pretrained_backbone(params, enabled=enabled, checkpoint=checkpoint, backbone=backbone, **kwargs)
    return backbone_options(params)


def backbone_options(params):
    from fm4npp.models.frozen_backbone import MATMUL_PRECISIONS, RANDOM_INITIALIZATIONS
    from fm4npp.models.mamba_config import backbone_version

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
    if readout == "final_normalized" and source == "adapter_only":
        raise ValueError("final_normalized requires a frozen backbone")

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


def saved_backbone_options(metadata):
    if "backbone_options" not in metadata:
        return None
    options = metadata["backbone_options"]
    if not isinstance(options, Mapping) or set(options) != {*OPTION_NAMES, "init_recipe"}:
        raise ValueError("Invalid checkpoint backbone options")
    return dict(options)


def apply_backbone_options(params, options):
    """Restore the readout and initialization before building the adapter."""
    if options is None:
        return
    for name in OPTION_NAMES:
        key = "backbone_" + name
        requested = getattr(params, key, None)
        if requested is not None and requested != options[name]:
            raise ValueError(f"{key} differs from the adapter checkpoint")
        if hasattr(params, "__setitem__"):
            params[key] = options[name]
        else:
            setattr(params, key, options[name])


def configure_attachment_for_evaluation(params, checkpoint_data, *, enabled=None, **kwargs):
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError("use_pretrained_backbone must be a boolean")
    options = saved_backbone_options(checkpoint_data)
    apply_backbone_options(params, options)
    if options is None:
        saved_mode = checkpoint_data.get("use_pretrained_backbone")
        if enabled is None and isinstance(saved_mode, bool):
            enabled = saved_mode
    else:
        use_backbone = options["source"] != "adapter_only"
        if enabled is not None and enabled != use_backbone:
            raise ValueError("Requested backbone mode disagrees with the adapter checkpoint")
        # A random source needs no reference artifact.
        enabled = None if options["source"] == "random" else use_backbone
    return configure_attachment(params, enabled=enabled, **kwargs)


def attachment_metadata(trainer):
    return {
        "backbone_options": trainer.backbone_options,
        "backbone_sha256": getattr(trainer, "backbone_sha256", None),
        "backbone_reference_sha256": getattr(trainer, "backbone_reference_sha256", None),
    }


def validate_attachment_metadata(checkpoint, trainer):
    saved = saved_backbone_options(checkpoint)
    if saved is None:
        options = getattr(trainer, "backbone_options", None)
        if options and (options["source"] in RANDOM_SOURCES or options["readout"] != "layer_mixture"):
            raise ValueError("Legacy adapter checkpoint requires its original source and layer mixture")
        return
    current = attachment_metadata(trainer)
    if saved != current["backbone_options"]:
        raise ValueError("Adapter checkpoint backbone options differ from the configured attachment")
    for key in ("backbone_sha256", "backbone_reference_sha256"):
        if key not in checkpoint or checkpoint[key] != current[key]:
            raise ValueError(f"Adapter checkpoint {key} differs from the configured attachment")
    if saved["source"] != "adapter_only" and not current["backbone_sha256"]:
        raise ValueError("Frozen adapter checkpoint lacks a backbone fingerprint")


def build_random_control(params, options, reference_model):
    """Return the seeded control, its tensor fingerprint, and optional reference file hash."""
    from fm4npp.models.frozen_backbone import backbone_fingerprint, random_backbone
    from fm4npp.models.mamba_config import validate_checkpoint_architecture
    from fm4npp.pretrained import load_pretrained_checkpoint
    from fm4npp.hilbert import validate_checkpoint_hilbert_grid

    control = random_backbone(params, options["init_seed"])
    reference_sha256 = None
    if options["source"] == "checkpoint_embed_random_body":
        checkpoint, reference_sha256 = load_pretrained_checkpoint(params.pretrained_ckpt, params)
        validate_checkpoint_hilbert_grid(checkpoint, params)
        validate_checkpoint_architecture(checkpoint, reference_model, "backbone")
        state = {key.removeprefix("module."): value for key, value in checkpoint["model_state"].items()}
        control.embedder.load_state_dict(
            {key.removeprefix("embedder."): value for key, value in state.items() if key.startswith("embedder.")},
            strict=True,
        )
    return control, backbone_fingerprint(control), reference_sha256


def read_backbone_features(model, points, options=None):
    import torch
    from fm4npp.models.frozen_backbone import frozen_matmul_precision

    options = options or {}
    with torch.no_grad(), frozen_matmul_precision(options.get("matmul_precision"), points):
        if options.get("readout") == "final_normalized":
            return model(points, return_final=True)
        return torch.stack(model(points, return_z=True)[1])


def feature_layer_count(params, options):
    return 0 if options and options["readout"] == "final_normalized" else params.num_layers_backbone


def mix_backbone_features(features, coefficients):
    import torch

    if coefficients is None:
        return features
    features = features.permute(1, 2, 0, 3)
    weights = torch.softmax(coefficients, dim=0).to(features.dtype)
    return torch.einsum("bsnd,n->bsd", features, weights)


def uses_frozen_backbone(params, options=None):
    if options is None:
        return bool(getattr(params, "pretrained_ckpt", None))
    return options["source"] != "adapter_only"
