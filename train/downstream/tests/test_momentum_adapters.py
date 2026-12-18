"""CPU contracts for standalone track-local momentum reconstruction."""
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from train.downstream.momentum_adapters import training
from train.downstream.momentum_adapters.__main__ import metrics
from train.downstream.momentum_adapters.checkpoints import assemble, load_bundle, reconstruct
from train.downstream.momentum_adapters.example import synthetic, tiny_encoder
from train.downstream.momentum_adapters.features import Encoder
from train.downstream.momentum_adapters.model import (
    PRESETS, TARGETS, HeadSpec, MomentumHead, decode, native, normalize, objective, targets,
)
from train.downstream.momentum_adapters.tracks import Tracks, check_splits, prepare
from train.downstream.momentum_adapters.training import Settings, train


class MomentumTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.encoder = tiny_encoder(self.root / "backbone.pt")
        self.t, self.v = synthetic(1), synthetic(2)
        self.cfg = Settings(steps=3, batch_size=7, warmup=1, validate_every=1)

    def test_architecture_counts_and_no_global_width(self):
        for width, recipe, total in [(256, "P0750", 682031), (512, "P0750", 743471),
                                     (512, "S0750", 742911), (256, "P0750", 682031)]:
            for source in ("mixed", "embedding"):
                contract = dict(width=width, depth=12 if source == "mixed" else 1, source=source)
                heads = [MomentumHead(HeadSpec(k, *dims), contract) for k, dims in PRESETS[recipe].items()]
                expected = total if source == "mixed" else total - 12 * len(heads)
                self.assertEqual(sum(p.numel() for h in heads for p in h.parameters()), expected)

    def test_coordinates_limits_and_wrapped_loss(self):
        truth = torch.tensor([[-.8, .00001, .2], [-.5, -.00001, -.3]])
        anchor = torch.tensor([3., -3.])
        for target in TARGETS:
            raw = targets(truth, anchor, target)
            result = decode(raw, anchor, target)
            torch.testing.assert_close(result["vector"], truth)
            torch.testing.assert_close(result["p"], truth.norm(dim=1))
        inv = native(torch.tensor([-1., 0., 1.e6]), "invpt")
        torch.testing.assert_close(inv, torch.tensor([math.exp(3), math.exp(3), math.exp(-6.5)]))
        head = MomentumHead(HeadSpec("azimuth", 8, 12), self.encoder.contract)
        gold = normalize(head, raw)
        output = (gold + 2 * math.pi) / head.scale
        self.assertLess(float(objective(head, output, gold, "invpt")), 1.e-8)
        stats = metrics({"vector": truth.numpy(), "p": result["p"].numpy(), "theta": result["theta"].numpy(),
                         "phi": -result["phi"].numpy()}, truth.numpy())
        self.assertLess(stats["phi_deg"]["mae"], .01)
        with self.assertRaises(FloatingPointError):
            decode(raw * torch.nan, anchor, "logp")

    def test_ragged_cache_identity_and_embedding_only(self):
        tracks = synthetic(5, 130)
        cache = self.root / "cache"
        inputs = []
        self.encoder.model.register_forward_pre_hook(lambda model, args: inputs.append(args[0].shape))
        bank = self.encoder.prefill(tracks, cache)
        self.assertEqual(inputs, [(128, 128, 3)] * 2)
        self.assertEqual(bank.tokens.shape, (len(tracks.xyz), 32, 2))
        self.assertFalse(bank.tokens.requires_grad)
        batch = bank[np.array([129, 1, 1])]
        self.assertEqual(batch.geometry.shape, (3, 12, 6))
        np.testing.assert_array_equal(batch.valid.sum(1), tracks.sizes[[129, 1, 1]])
        torch.testing.assert_close(batch.tokens[1], batch.tokens[2])
        unlabeled = replace(tracks, truth=None)
        other = self.encoder.prefill(unlabeled, cache)
        torch.testing.assert_close(bank.tokens, other.tokens)
        self.assertEqual(len(inputs), 2)
        unlabeled.xyz = unlabeled.xyz.copy()
        unlabeled.xyz[0, 0] += .01
        self.encoder.prefill(unlabeled, cache)
        self.assertEqual(len(inputs), 4)
        ao = Encoder(dict(checkpoint=str(self.root / "backbone.pt")), adapter_only=True)
        with patch.object(ao.model, "forward", side_effect=AssertionError("Contextual forward")):
            emb = ao.prefill(tracks, cache)
        self.assertEqual(emb.tokens.shape, (len(tracks.xyz), 32, 1))
        self.assertEqual(len(list(cache.glob("*.pt"))), 3)

    def test_standalone_heads_assembly_and_inference(self):
        dest = self.root / "run"
        bundle = train(self.encoder, self.t, self.v, dest, settings=self.cfg)
        paths = {role: dest / f"{role}.pt" for role in PRESETS["P0750"]}
        selected = torch.load(bundle, weights_only=True)["heads"]
        self.assertEqual(selected["magnitude"]["meta"]["polar_sha256"], selected["polar"]["sha256"])
        held = synthetic(3)
        before = reconstruct(bundle, self.encoder, held)
        actual = reconstruct(bundle, self.encoder, replace(held, truth=None))
        np.testing.assert_array_equal(actual["keys"], held.keys)
        np.testing.assert_array_equal(actual["vector"], before["vector"])
        self.assertEqual(actual["vector"].shape, (len(held.keys), 3))
        paths["azimuth"] = train(self.encoder, self.t, self.v, self.root / "alt", settings=self.cfg,
                                 head="azimuth", overrides={"azimuth": {"width": 8}})
        alt = self.root / "alt.pt"
        assemble(paths, alt)
        changed = reconstruct(alt, self.encoder, held)
        for key in ("theta", "p", "pt"):
            np.testing.assert_array_equal(changed[key], before[key])
        self.assertFalse(np.array_equal(changed["phi"], before["phi"]))
        with self.assertRaisesRegex(ValueError, "polar head"):
            assemble({**paths, "polar": paths["azimuth"]}, alt)
        with self.assertRaisesRegex(ValueError, "polar head"):
            train(self.encoder, self.t, self.v, dest, settings=self.cfg, head="magnitude")
        paths["polar"] = train(self.encoder, self.t, self.v, self.root / "alt",
                               settings=replace(self.cfg, seed=51), head="polar")
        with self.assertRaisesRegex(ValueError, "different polar"):
            assemble(paths, alt)
        paths["magnitude"] = train(self.encoder, self.t, self.v, self.root / "alt", settings=self.cfg,
                                   head="magnitude", polar=paths["polar"])
        assemble(paths, alt)
        with self.assertRaisesRegex(ValueError, "context"):
            load_bundle(alt, Encoder(dict(checkpoint=str(self.root / "backbone.pt")), adapter_only=True))
        selected["magnitude"]["state"]["center"].add_(1.)
        torch.save(selected["magnitude"], paths["magnitude"])
        with self.assertRaisesRegex(ValueError, "digest"):
            assemble(paths, alt)

    def test_restart_from_intermediate_validation(self):
        def run(folder, **kw):
            return train(self.encoder, self.t, self.v, self.root / folder, settings=self.cfg,
                         recipe="S0750", **kw)

        reference = run("complete")
        original = training.atomic_save

        def stop(data, path):
            original(data, path)
            if data.get("step") == 1:
                raise InterruptedError()

        with patch.object(training, "atomic_save", stop), self.assertRaises(InterruptedError):
            run("interrupted")
        resumed = run("interrupted", resume=True)
        def read(bundle):
            return torch.load(bundle.parent / "shared.restart.pt", weights_only=True)

        expected, actual = read(reference), read(resumed)
        self.assertEqual(expected["best"]["sha256"], actual["best"]["sha256"])
        self.assertEqual(expected["history"], actual["history"])
        torch.testing.assert_close(expected["state"], actual["state"], rtol=0, atol=0)
        result = reconstruct(resumed, self.encoder, self.v)
        self.assertTrue(np.isfinite(result["vector"]).all())
        self.v.truth[0, 0] += .01
        with self.assertRaisesRegex(ValueError, "Restart"):
            run("interrupted", resume=True)

    def test_primary_join_physical_keys_and_order(self):
        part = "train/part-0.h5"
        (self.root / "train").mkdir()
        manifest = dict(format="cvt-clusters-h5-v2", status="complete", plan_id="fixture",
                        splits={"train": [dict(path=part, split="train", events=1)]})
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with h5py.File(self.root / part, "w") as file:
            file.attrs.update(format=manifest["format"], plan_id="fixture", part_key=part, complete=1, events=1)
            file["events/source_id"] = [3]
            file["events/original_ordinal"] = [98]
            file["clusters/offsets"] = [0, 7]
            file["clusters/xyz"] = self.t.xyz[:7]
            file["clusters/primary_segment"] = [0, 5, 0, 5, 0, 5, 0]
            file["clusters/primary_tid"] = [7, 9, 7, 9, 7, 9, 7]
            file["clusters/detector"] = [2, 2, 2, 1, 1, 1, 1]
            file["clusters/layer"] = [1, 1, 3, 4, 2, 5, 6]
            file["particles/offsets"] = [0, 2]
            file["particles/tid"] = [9, 7]
            file["particles/observed_momentum"] = [[1., 2., 3.], [.25, 1., 2.]]
            file["particles/observed_valid"] = np.ones((2, 3), dtype=bool)
        tracks = prepare(self.root, "train")
        path = self.root / "tracks.npz"
        tracks.save(path)
        saved = Tracks.load(path)
        np.testing.assert_array_equal(saved.keys, [[0, 3, 98, 7, 0]])
        np.testing.assert_array_equal(saved.cluster_ids, [0, 2, 4, 6])
        np.testing.assert_array_equal(saved.layer, [0, 2, 7, 11])
        np.testing.assert_array_equal(saved.truth, [[.25, 1., 2.]])
        saved.keys[0, [0, 3, 4]] = [123, 9, 5]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            check_splits(tracks, saved)
        with h5py.File(self.root / part, "r+") as file:
            file["clusters/primary_tid"][0] = 9
        with self.assertRaisesRegex(ValueError, "ownership"):
            prepare(self.root, "train")

    def test_bad_measurements_and_legacy_input(self):
        with self.assertRaisesRegex(ValueError, "layer"):
            replace(self.t, layer=self.t.layer + 12)
        with self.assertRaisesRegex(ValueError, "Offsets"):
            replace(self.t, offsets=self.t.offsets + 1)
        with self.assertRaisesRegex(ValueError, "unique"):
            replace(self.t, keys=np.zeros_like(self.t.keys))
        with self.assertRaisesRegex(ValueError, "truth"):
            check_splits(replace(self.t, truth=None), self.v)
        path = self.root / "legacy.npz"
        np.savez(path, tracks=self.t.keys[:, [0, 3, 4]], events=self.t.keys[:, :3],
                 layer=self.t.layer, offsets=self.t.offsets, xyz=self.t.xyz)
        loaded = Tracks.load(path)
        self.assertEqual(loaded.inputs_hash(), self.t.inputs_hash())
        self.assertIsNone(loaded.truth)


if __name__ == "__main__":
    unittest.main()
