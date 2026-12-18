"""Small CPU example using a synthetic frozen encoder and variable-length tracks."""
from pathlib import Path

import numpy as np
import torch

from fm4npp.models.mamba_config import build_backbone
from .checkpoints import reconstruct
from .features import Encoder
from .tracks import Tracks
from .training import Settings, train


def synthetic(source, n=12):
    rng = np.random.default_rng(source)
    sizes = rng.integers(4, 14, size=n)
    ids = np.arange(n)
    keys = np.column_stack((ids, np.full(n, source), ids, np.ones(n, int), np.zeros(n, int)))
    phi = rng.uniform(-np.pi, np.pi, n)
    radius = rng.uniform(6, 23, sizes.sum())
    angle = phi.repeat(sizes) + .012 * radius
    xyz = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), radius * .5))
    truth = np.column_stack((np.cos(phi), np.sin(phi), rng.normal(size=n)))
    return Tracks(keys, np.r_[0, sizes.cumsum()], xyz, rng.integers(12, size=len(xyz)),
                  np.arange(len(xyz)), truth)


def tiny_encoder(path, adapter_only=False):
    torch.manual_seed(13)
    cfg = dict(backbone_version="transformer", embed_dim=32, num_layers_backbone=2,
               embed_method="pos_only", pe_method="nerf", dropout=0., klen=1,
               hilbert_angular_grid="unit_v2", coord_system="theta", space_filling_order=True)
    torch.save(dict(model_state=build_backbone(cfg).state_dict(), backbone_config=cfg), path)
    return Encoder(dict(checkpoint=str(path)), adapter_only=adapter_only)


def demo(directory, recipe="P0750", adapter_only=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    encoder = tiny_encoder(directory / "encoder.pt", adapter_only)
    training, validation, test = synthetic(1), synthetic(2), synthetic(3)
    training.save(directory / "train.npz")
    validation.save(directory / "validation.npz")
    test.truth = None
    test.save(directory / "test.npz")
    bundle = train(encoder, training, validation, directory, recipe=recipe,
                   settings=Settings(steps=3, batch_size=6, warmup=1, validate_every=1))
    predictions = reconstruct(bundle, encoder, test)
    np.savez(directory / "predictions.npz", **predictions)
    print("First (px, py, pz) in GeV/c", predictions["vector"][0])
