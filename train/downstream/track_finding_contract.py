"""Configuration guards for the supported track-finding background policy."""

from collections.abc import Mapping

from fm4npp.datasets.track_eligibility import primary_track_eligibility_contract
from train.downstream.finding_backbone import checkpoint_backbone_options


SIGNAL_ONLY = "signal_only"
FINDING_METRICS_VERSION = 2


def validate_finding_evaluation_summary(summary: Mapping, *, source: str = "evaluation") -> None:
    """Require both the metric definition and the fixed four-cluster truth policy."""
    if not isinstance(summary, Mapping) or summary.get("finding_metrics_version") != FINDING_METRICS_VERSION:
        raise ValueError(f"Reevaluate {source}: incompatible or missing finding_metrics_version")
    expected = primary_track_eligibility_contract()
    if summary.get("track_eligibility_contract") != expected:
        raise ValueError(
            f"Reevaluate {source}: incompatible or missing track_eligibility_contract; "
            f"expected {expected!r}, got {summary.get('track_eligibility_contract')!r}"
        )


def finding_evaluation_metadata(dataset) -> dict:
    """Read effective evaluation truth from the loader, never infer it from weights."""
    contract = getattr(dataset, "track_eligibility_contract", None)
    metadata = {"finding_metrics_version": FINDING_METRICS_VERSION,
                "track_eligibility_contract": contract}
    validate_finding_evaluation_summary(metadata, source="evaluation dataset")
    metadata["track_eligibility_contract"] = dict(contract)
    return metadata


def finding_eligibility_columns(summary: Mapping) -> dict:
    """Flat, explicit policy fields for CSV outputs accompanying a validated summary."""
    return {f"track_eligibility_{key}": value
            for key, value in summary["track_eligibility_contract"].items()}


def validate_track_finding_modes(config: Mapping, *, source: str = "configuration") -> None:
    """Reject retired modes, including legacy checkpoint parameter containers.

    Missing fields retain the historical signal-only/native defaults. Explicit
    unsupported values must never be silently replaced by those defaults.
    """
    for key, supported in (("track_target_mode", SIGNAL_ONLY), ("noise_attribution_mode", "native")):
        if key in config and config[key] != supported:
            raise ValueError(
                f"{source}: unsupported {key}={config[key]!r}; only {supported!r} "
                "is supported. Aggregate background-query training and "
                "truth-assisted noise attribution have been removed."
            )
    if config.get("use_lora") or config.get("lora_state_dict"):
        raise ValueError(f"{source}: track-finding LoRA is unsupported")
    nested = config.get("params")
    if isinstance(nested, Mapping):
        validate_track_finding_modes(nested, source=f"{source}.params")

def decoder_settings(params, head=None):
    # These settings can change predictions without changing state-dict shapes.
    defaults = {"softmax_mask": False, "do_masked_attn": True, "num_heads_decoder": 4,
                "embed_method": "add", "pe_method": "nerf"}
    settings = {key: params.get(key, default) for key, default in defaults.items()}
    # Keep the legacy checkpoint field for older evaluators.
    settings["use_lora"] = False
    if head is not None:
        settings.update(softmax_mask=head.softmax_mask, do_masked_attn=head.do_masked_attn,
                        num_heads_decoder=head.num_heads, embed_method=head.embed_method, pe_method=head.pe_method)
    return settings


def validate_checkpoint_forward(checkpoint, current_decoder, use_pretrained, backbone_sha256,
                                *, backbone_options=None, reference_sha256=None):
    saved = checkpoint.get("forward_config")
    if saved is None:
        # Historical checkpoints saved vars(YParams). The resolved attributes
        # take precedence over the original nested configuration.
        attributes = checkpoint.get("params", {})
        old = {**attributes.get("params", {}), **attributes}
        if "pretrained_ckpt" not in old:
            raise ValueError("Cannot verify the input mode of this legacy track-finding checkpoint")
        saved = {"use_pretrained_backbone": old["pretrained_ckpt"] is not None,
                 "decoder": decoder_settings(old)}
    if saved["use_pretrained_backbone"] != use_pretrained:
        raise ValueError("Track-finding checkpoint input mode differs from requested use_pretrained_backbone")
    if use_pretrained:
        if not backbone_sha256:
            raise ValueError("Frozen track finding requires a loaded pretrained backbone checkpoint")
        if "forward_config" in checkpoint and saved["backbone_sha256"] != backbone_sha256:
            raise ValueError("Track-finding checkpoint was trained with different pretrained backbone weights")
    saved_options = checkpoint_backbone_options(checkpoint)
    if saved_options is not None and saved_options != backbone_options:
        raise ValueError("Track-finding checkpoint backbone source, readout, seed or precision differs")
    if saved_options is None and backbone_options is not None and (
        backbone_options["readout"] != "layer_mixture"
        or backbone_options["source"] not in ("checkpoint", "adapter_only")
    ):
        raise ValueError("Legacy track-finding checkpoint requires the layer mixture and original backbone source")
    if saved.get("backbone_reference_sha256") != reference_sha256:
        raise ValueError("Track-finding checkpoint uses a different reference embedder checkpoint")
    validate_track_finding_modes(saved["decoder"], source="checkpoint decoder")
    if saved["decoder"] != current_decoder:
        raise ValueError(f"Track-finding decoder mismatch: saved {saved['decoder']!r}, requested {current_decoder!r}")
