"""CPU integration tests for the full-event sequential path."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from ruamel.yaml import YAML

from fm4npp.datasets.track_eligibility import eligible_primary_labels
from fm4npp.models.mamba_config import build_backbone
from fm4npp.pretrained import catalog_selections, resolve_backbone
from train.downstream.backbone_attachment import read_backbone_features
from train.downstream.loss import assign_points_to_masks
from train.downstream.sequential.__main__ import main
from train.downstream.sequential.candidates import Candidates, collect
from train.downstream.sequential.data import Events, batches, rosters, serialize
from train.downstream.sequential.evaluation import Calibration, Evaluation
from train.downstream.sequential.features import Prefill
from train.downstream.sequential.heads import (
    Predictions, build_heads, filter_event, finder_outputs, noise_scores, predict,
)
from train.downstream.sequential.policy import Policy
from train.downstream.sequential.workflow import fit, load, read_recipe
from train.downstream.track_finding_targets import build_track_instance_targets
from train.pretrain.tests.test_cvt_hdf5 import publish_fixture
from fm4npp.datasets.dataset_pretrain import TPCBatchDataset


ROOT = Path(__file__).resolve().parents[3]
CONFIG = dict(backbone_version="transformer", embed_dim=32, num_layers_backbone=2,
              embed_method="pos_only", pe_method="nerf", dropout=0., klen=1,
              hilbert_angular_grid="unit_v2", coord_system="theta", space_filling_order=True)
HEADS = dict(width=32, ffn_dim=64, dropout=0., prototypes=4)


def event(source, ordinal, n):
    xyz = np.column_stack((np.linspace(20, 7, n), np.arange(n) % 2, np.arange(n) % 3)).astype("f4")
    if n >= 2:
        xyz[1] = xyz[0]  # Distinct cluster IDs at identical positions.
    labels = np.full(n, -1, dtype=np.int64)
    labels[:4] = 0
    labels[4:7] = 41  # Three-cluster segment is ineligible.
    return {"events/source_id": source, "events/original_ordinal": ordinal,
            "clusters/xyz": xyz, "clusters/primary_segment": labels}


class SequentialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "upstream"
        self.cache = self.root / "scratch"
        self.config = self.root / "chain.yaml"
        self.checkpoint = self.root / "backbone.pt"
        torch.save(dict(model_state=build_backbone(CONFIG).state_dict(), backbone_config=CONFIG,
                        hilbert_angular_grid="unit_v2"), self.checkpoint)
        self.descriptor = resolve_backbone(dict(checkpoint=str(self.checkpoint)))
        with (ROOT / "scripts/configs/sequential_tracking.yaml").open() as stream:
            recipe = YAML(typ="safe").load(stream)
        recipe.update(backbone=dict(checkpoint=str(self.checkpoint)), layers=[0, 1],
                      batch_size=3, heads=HEADS, assignment_thresholds=[0., .2])
        recipe["noise"]["epochs"] = recipe["finder"]["epochs"] = 2
        with self.config.open("w") as stream:
            YAML().dump(recipe, stream)
        publish_fixture(self.root, {
            "train": [[event(s, i, n) for s in (1, 2, 3) for i, n in enumerate([9, 0, 7])]],
            "validation": [[event(4, 0, 10), event(4, 1, 0)], [event(5, 1, 130)]],
            "test": [[event(6, 0, 9)]],
        }, cluster_format="cvt-clusters-h5-v2")

    def test_fit_export_without_truth_replay_and_evaluate(self):
        with patch("train.downstream.sequential.features.read_backbone_features",
                   wraps=read_backbone_features) as calls:
            chain = fit(self.config, self.root, self.run, device="cpu", cache=self.cache)
            # Once each for tagger training, validation and finder training.
            self.assertEqual(calls.call_count, 3)
        report = chain.record["validation"]
        self.assertEqual(report["noise"]["target_signal_retention"], .99)
        for name in ("filtered", "cut_disabled", "control"):
            self.assertEqual(report[name]["n_events"], 3)
            self.assertEqual(report[name]["n_true_tracks"], 2)
            self.assertEqual(report[name]["n_points"], 140)
        self.assertFalse(any(p.requires_grad for head in chain.heads.values() for p in head.parameters()))
        self.assertNotIn(str(self.cache), (self.run / "run.json").read_text())
        self.assertTrue(list(self.cache.glob("*.npz")))
        original = chain.candidates("validation")
        row = original.offsets[1]
        kept = original.keep.copy()
        kept[:row] = True
        kept[0] = False
        ids = np.full_like(original.candidate_id, -1)
        ids[[1, 4, 5]] = 2
        fixture = replace(original, noise_score=(~kept).astype("f4"), keep=kept, candidate_id=ids, winner=ids,
                          assignment_score=(ids >= 0).astype("f4"))
        fixture.save(self.root / "known.npz")
        recovered = Candidates.load(self.root / "known.npz")
        np.testing.assert_equal(recovered.members(0)[2], original.point_ids[[1, 4, 5]])
        self.assertFalse(recovered.keep[0])
        self.assertTrue(recovered.keep[2])
        self.assertEqual(recovered.candidate_id[2], -1)
        bad = fixture.assignment_score.copy()
        bad[0] = 1.
        with self.assertRaisesRegex(ValueError, "membership"):
            replace(fixture, assignment_score=bad).validate()
        events, prediction = next(chain.predictions("validation"))
        with self.assertRaisesRegex(ValueError, "order"):
            collect(original.metadata, chain.groups["validation"],
                    [(replace(events, keys=events.keys[::-1]), prediction)])
        self.assertEqual(original.offsets.tolist(), [0, 10, 10, 140])
        self.assertEqual(original.members(1), {})
        with self.assertRaisesRegex(ValueError, "fit sources"):
            chain.candidates("finder")
        shutil.rmtree(self.cache)
        args = ["--upstream", str(self.run), "--data-root", str(self.root), "--device", "cpu"]
        main(["evaluate", *args, "--output", str(self.root / "eval"), "--split", "test"])
        test = json.loads((self.root / "eval/test.json").read_text())
        self.assertEqual(test["noise"]["threshold"], report["noise"]["threshold"])
        self.assertEqual(test["filtered"]["assignment_threshold"], report["filtered"]["assignment_threshold"])
        # Physically remove the MC labels from every shard.
        for part in self.root.glob("*/*.h5"):
            with h5py.File(part, "r+") as file:
                del file["clusters/primary_segment"]
        main(["export-candidates", *args, "--output", str(self.root / "export")])
        train = Candidates.load(self.root / "export/train.npz")
        self.assertEqual(len(train.source_id), 3)
        for stage in ("noise", "finder"):
            self.assertFalse(set(train.source_id) & set(train.metadata["rosters"][stage]["sources"]))
        path = self.root / "export/validation.npz"
        saved = Candidates.load(path, expected={"plan_id": "fixture", "split": "validation"})
        for key in vars(original):
            np.testing.assert_equal(getattr(saved, key), getattr(original, key))
        with self.assertRaisesRegex(ValueError, "identity"):
            Candidates.load(path, expected={"finder_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "permutation"):
            replace(saved, point_ids=np.zeros_like(saved.point_ids)).validate()
        with self.assertRaisesRegex(ValueError, "membership"):
            replace(saved, candidate_id=np.full_like(saved.candidate_id, 42)).validate()

    def test_postfilter_preserves_raw_winners_and_prunes_per_event(self):
        # A strict score cut drops the tie. Only the first query in event two
        # still has four members after the noise decision. Query IDs are local.
        scores = torch.tensor([[.5, .1, .1, .9, .2], [.5, .1, .1, .1, .3]])
        confidence = torch.tensor([[.7, .7, .7, .8, .3], [.7, .7, .7, .7, .9]])
        valid = torch.ones_like(scores, dtype=torch.bool)
        states = torch.zeros(2, 2, 5, 4)
        winners = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1]])
        with patch("train.downstream.sequential.heads.finder_outputs", return_value={}), \
                patch("train.downstream.sequential.heads.assign_points_to_masks",
                      return_value=dict(assignments=winners, scores=confidence)):
            def finder(*args, padding_mask, **kwargs):
                torch.testing.assert_close(padding_mask, valid)
            pred = predict(finder, states, valid, scores, .5, placement="after")
        self.assertTrue(pred.keep[0, 0])
        self.assertFalse(pred.keep[0, 3])
        torch.testing.assert_close(pred.winner, winners)
        torch.testing.assert_close(pred.assignment_score, confidence)
        self.assertEqual(pred.assignments(.3, 4).tolist(), [[-1] * 5, [0, 0, 0, 0, -1]])
        self.assertEqual(pred.assignments(.3)[0].tolist(), [0, 0, 0, -1, -1])

    def test_alternate_policy_cli_replay_without_labels(self):
        args = ["--data-root", str(self.root), "--device", "cpu"]
        main(["fit-finder", *args, "--config", str(self.config), "--retention", ".999",
              "--calibrate-retention", ".99", "--calibrate-retention", ".8", "--output", str(self.run)])
        chain = load(self.run, self.root, device="cpu")
        self.assertEqual(chain.selection["noise"]["target_signal_retention"], .999)
        self.assertEqual(len(chain.selection["noise"]["calibrations"]), 2)
        options = ["--upstream", str(self.run), "--finder", "unfiltered", "--filter", "after",
                   "--inference-retention", ".99", "--assignment-threshold", ".30", "--min-clusters", "4"]
        main(["evaluate", *args, *options, "--split", "validation", "--output", str(self.root / "metrics")])
        report = json.loads((self.root / "metrics/validation.json").read_text())
        for part in self.root.glob("*/*.h5"):
            with h5py.File(part, "r+") as file:
                del file["clusters/primary_segment"]
        main(["export-candidates", *args, *options, "--output", str(self.root / "out")])
        decision = report["decisions"]["selected"]
        saved = Candidates.load(self.root / "out/validation.npz", expected=decision)
        self.assertEqual(decision["finder_sha256"], chain.record["fingerprints"]["control"])
        self.assertEqual(decision["retention"], .99)
        self.assertEqual(decision["min_clusters"], 4)
        self.assertEqual(report["selected"]["assignment_threshold"], .30)
        self.assertEqual(report["selected"]["n_pred_tracks"],
                         sum(len(saved.members(i)) for i in range(len(saved.source_id))))
        control = chain.candidates("validation", Policy("unfiltered"))
        self.assertTrue(control.keep.all())
        self.assertIsNone(control.metadata["noise_threshold"])
        np.testing.assert_equal(saved.winner, control.winner)
        np.testing.assert_equal(saved.assignment_score, control.assignment_score)
        before = chain.candidates("validation", Policy(retention=.99))
        self.assertEqual(before.metadata["finder_sha256"], chain.record["fingerprints"]["finder"])
        self.assertEqual(before.metadata["placement"], "before")
        np.testing.assert_equal(saved.keep, before.keep)
        self.assertTrue((before.winner[~before.keep] == -1).all())
        for changes in (dict(finder_sha256="0" * 64), dict(noise_threshold=-1.)):
            with self.assertRaisesRegex(ValueError, "provenance"):
                replace(saved, metadata={**saved.metadata, **changes}).validate()
        with self.assertRaisesRegex(ValueError, "fit sources"):
            next(chain.predictions("noise"))

    def test_invalid_policies_fail_before_inference(self):
        selection = dict(finder=dict(assignment_threshold=.1),
                         noise=dict(target_signal_retention=.99, threshold=.6))
        for policy in (Policy("unfiltered"), Policy(retention=.999), Policy(placement="off", retention=.99),
                       Policy(min_clusters=0), Policy(assignment_threshold=1.01), Policy(placement="unknown")):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                policy.resolve(selection)

    def test_reuse_noise_and_reject_changed_model(self):
        first = fit(self.config, self.root, self.run, device="cpu")
        second = fit(self.config, self.root, self.root / "next", device="cpu",
                     noise_run=self.run, retention=.8, cache="memory")
        self.assertEqual(first.record["fingerprints"]["noise"], second.record["fingerprints"]["noise"])
        self.assertEqual(second.selection["noise"]["target_signal_retention"], .8)
        saved = torch.load(self.run / "heads.pt", weights_only=True)
        saved["heads"]["noise"]["weighted_avg_weights"].zero_()
        torch.save(saved, self.run / "heads.pt")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            load(self.run, self.root, device="cpu")
        self.checkpoint.write_bytes(b"unrelated weights")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load(self.root / "next", self.root, device="cpu")

    def test_complete_event_eligibility_ties_and_all_rejected(self):
        labels = torch.from_numpy(eligible_primary_labels(np.array([5, 5, 5, 5, 3, 3, 3])))[None]
        truth = torch.cat((labels, labels, torch.full_like(labels, -100)))
        valid = truth != -100
        states = torch.arange(2 * 3 * 7 * 4.).reshape(2, 3, 7, 4)
        scores = torch.tensor([[.2, .1, .2, .3, .6, .5, .8], [.9] * 7, [0.] * 7])
        calibration = Calibration()
        calibration.add(labels, scores[:1])
        cut = calibration.summary(.5)["threshold"]
        packed = filter_event(states, valid, scores, cut)
        self.assertEqual(packed.valid.shape, (1, 3))
        torch.testing.assert_close(packed.features, states[:, :1, :3])
        targets, _ = build_track_instance_targets(packed.labels(truth), packed.valid, mode="signal_only")
        self.assertEqual(targets[0]["masks"].sum(), 3)
        winner = packed.restore(torch.zeros_like(packed.valid, dtype=torch.long), -1)
        prediction = Predictions(scores, packed.keep, winner, packed.keep.float())
        events = Events("fixture", "validation", np.zeros((3, 3)), torch.zeros(3, 7, 3),
                        torch.arange(7).expand(3, -1).masked_fill(~valid, -1))
        evaluation = Evaluation([0.])
        evaluation.add(events, truth, prediction)
        summary = next(evaluation.summaries())
        self.assertEqual(summary["n_true_tracks"], 2)
        self.assertEqual(summary["n_signal_points"], 8)
        self.assertEqual(summary["n_mc_correct_points"], 3)
        self.assertEqual(summary["events_emptied"], 1)
        self.assertEqual(summary["four_cluster_tracks_losing_rows"], 2)
        self.assertAlmostEqual(summary["mc_track_dice_mean"], 3 / 7)
        rejected = predict(None, states, valid, scores, 0.)
        self.assertTrue((rejected.assignments(.1) == -1).all())
        self.assertFalse(rejected.keep.any())

    def test_live_memory_disk_and_native_all_kept_parity(self):
        _, groups = rosters(self.root, 42, {})
        events, truth = next(batches(self.root, groups["validation"], CONFIG, 3))
        self.assertIsNone(truth)
        live = Prefill(self.descriptor, [0, 1], "cpu")
        states = live(events)
        self.assertEqual(states.shape, (2, 3, 130, 32))
        valid = events.point_ids >= 0
        native = read_backbone_features(live.model, events.points)
        torch.testing.assert_close(states[:, valid], native[:, valid])
        noise, finder = build_heads(32, [0, 1], HEADS, "cpu")
        noise.eval()
        finder.eval()
        scores = noise_scores(noise, states, valid)
        result = predict(finder, states, valid, scores, 1.)
        active = valid.any(1)
        baseline = finder(None, feature=native[:, active], padding_mask=valid[active], pretrain=True)
        assigned = assign_points_to_masks(finder_outputs(baseline), option=2, threshold=.2)
        self.assertTrue(torch.equal(result.assignments(.2)[valid], assigned["assignments"][valid[active]]))
        for cache in ("memory", self.cache):
            cached = Prefill(self.descriptor, [0, 1], "cpu", cache)
            with patch.object(cached.model, "forward", wraps=cached.model.forward) as calls:
                torch.testing.assert_close(cached(events), states, atol=0, rtol=0)
                torch.testing.assert_close(cached(events), states, atol=0, rtol=0)
                self.assertEqual(calls.call_count, 1)
                cached(replace(events, plan_id="changed"))
                cached(replace(events, point_ids=events.point_ids.flip(1)))
                cached(replace(events, points=events.points + .001))
                self.assertEqual(calls.call_count, 4)
        cached = Prefill(self.descriptor, [0, 1], "cpu", self.cache)
        with patch.object(cached.model, "forward", side_effect=AssertionError("Cache missed")):
            torch.testing.assert_close(cached(events), states)
        cached.policy["matmul_precision"] = "high"
        self.assertNotEqual(cached.key(events), live.key(events))
        last = Prefill(self.descriptor, [1], "cpu", self.cache)
        torch.testing.assert_close(last(events), states[1:])
        with patch("train.downstream.sequential.features.read_backbone_features", return_value=states[:1]):
            with self.assertRaisesRegex(ValueError, "all backbone layers"):
                live(events)

    def test_mamba3_preserves_logical_rows_and_uses_aligned_physical_batches(self):
        descriptor = dict(sha256="fixture", config=dict(backbone_version="mamba3",
                          num_layers_backbone=1, embed_dim=3))
        with patch("train.downstream.sequential.features.load_encoder", return_value=None):
            prefill = Prefill(descriptor, [0], "cpu")
        for size in (1, 7, 32, 33):
            points = torch.ones(size, 129, 3)
            points[:, :, 0] = torch.arange(size)[:, None]
            events = Events("fixture", "validation", np.zeros((size, 3)), points,
                            torch.arange(129).expand(size, -1))
            with patch("train.downstream.sequential.features.read_backbone_features",
                       side_effect=lambda model, x, policy: x.unsqueeze(0)) as run:
                result = prefill(events)
            padded = run.call_args.args[1]
            self.assertEqual(padded.shape, (32 if size <= 32 else 64, 256, 3))
            self.assertTrue((padded[size:] == -100).all())
            self.assertTrue((padded[:, 129:] == -100).all())
            torch.testing.assert_close(result, points[None])
            old_key = prefill.key(events)
            prefill.policy["batch_padding_multiple"] = 1
            self.assertNotEqual(old_key, prefill.key(events))
            prefill.policy["batch_padding_multiple"] = 32

    def test_catalog_and_native_hilbert_order(self):
        path = ROOT / "scripts/configs/sequential_tracking.yaml"
        recipe = read_recipe(path)
        theta, = catalog_selections(path.parent / recipe["catalog"], names=[recipe["backbone"]])
        campaign, = catalog_selections(names=["campaign5_m4"])
        recent = catalog_selections(path.parent / recipe["catalog"],
                                    names=["theta_k1_m3_20261216", "theta_k1_m4_20261216"])
        self.assertEqual([entry["config"]["embed_dim"] for entry in recent], [256, 512])
        self.assertEqual(len({entry["sha256"] for entry in [theta, campaign, *recent]}), 4)
        self.assertNotEqual(theta["sha256"], campaign["sha256"])
        self.assertEqual(theta["config"]["klen"], 1)
        self.assertEqual(theta["config"]["coord_system"], "theta")
        native = TPCBatchDataset(str(self.root), version="cvt-clusters-h5-v2", reader_type="hdf5",
                                 split="validation", train=False, num_pred_points=1, klen=1,
                                 coord_system="theta")
        for index, size in ((0, 10), (2, 130)):
            expected, target, _ = native[index]
            data = event(4, 0, size)
            points, ids = serialize(data["clusters/xyz"], CONFIG)
            torch.testing.assert_close(points, expected, rtol=0, atol=0)
            self.assertEqual(data["clusters/primary_segment"][ids].tolist(), target.tolist())

    def test_retention_is_pooled_and_conservative(self):
        calibration = Calibration()
        calibration.add(torch.zeros(1, 98, dtype=torch.long), torch.zeros(1, 98))
        calibration.add(torch.tensor([[1, 1, -1, -1]]), torch.tensor([[.5, .5, .5, .6]]))
        summary = calibration.summary(.99)
        self.assertEqual(summary["threshold"], .5)
        self.assertEqual(summary["signal_retention"], 1.)
        self.assertEqual(summary["noise_rejection"], .5)

    def test_roster_overlap_and_duplicate_keys(self):
        with h5py.File(self.root / "test/part-0000.h5", "r+") as file:
            file["events/source_id"][0] = 2
        with self.assertRaisesRegex(ValueError, "overlap"):
            rosters(self.root, 42, {})
        with h5py.File(self.root / "train/part-0000.h5", "r+") as file:
            file["events/original_ordinal"][1] = 0
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            rosters(self.root, 42, {})

    def test_serialization_empty_single_and_duplicate_positions(self):
        for size in (0, 1, 2, 137):
            xyz = event(1, 0, size)["clusters/xyz"]
            points, ids = serialize(xyz, CONFIG)
            self.assertEqual(len(points), size)
            self.assertEqual(sorted(ids.tolist()), list(range(size)))


if __name__ == "__main__":
    unittest.main()
