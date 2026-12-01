"""Validate the center-only input contract, including older adapters."""

from fm4npp.models.mamba_config import value


def input_config(params):
    return {"input_representation": value(params, "input_representation", "center_only")}


def validate_input_representation(params):
    representation = input_config(params)["input_representation"]
    if representation != "center_only":
        raise ValueError(f"Unsupported input_representation: {representation!r}")


def validate_checkpoint_inputs(checkpoint, params):
    saved = checkpoint.get("input_config")
    if saved is None:
        raw = checkpoint.get("training_config", checkpoint.get("params", {}))
        saved = input_config({**raw.get("params", {}), **raw})
    if saved != input_config(params):
        raise ValueError("Adapter checkpoint input representation differs from the current configuration")
