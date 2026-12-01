"""Seeded pretraining initialization and forwards for frozen downstream encoders."""

from contextlib import contextmanager
import hashlib
import json

import torch

from fm4npp.models.mamba_config import backbone_version, build_backbone


RANDOM_INITIALIZATIONS = {"mamba1": "mamba1_legacy", "mamba3": "mamba3_native"}
MATMUL_PRECISIONS = ("highest", "high", "medium")


@torch.no_grad()
def initialize_legacy_mamba1(model):
    """Reproduce the Campaign 4 pretrainer's initialization, including dt bias."""
    for name, param in model.named_parameters():
        if "norm.weight" in name:
            param.fill_(1)
        elif "bias" in name:
            param.zero_()


def random_backbone(params, seed):
    """Build on CPU without consuming the supervised experiment's RNG stream."""
    version = backbone_version(params)
    if version not in RANDOM_INITIALIZATIONS:
        raise ValueError(f"No verified random pretraining initialization for {version}")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = build_backbone(params, mamba3_head_at_construction=version == "mamba3")
        if version == "mamba1":
            initialize_legacy_mamba1(model)
    return model.requires_grad_(False).eval()


def backbone_fingerprint(model):
    """Match the tensor-state digest used by the conventional finder study."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, array.dtype.str, array.shape]).encode() + b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


@contextmanager
def frozen_matmul_precision(precision, inputs):
    if precision is None:
        yield
        return
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(precision)
        with torch.autocast(inputs.device.type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)
