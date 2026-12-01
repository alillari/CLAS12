"""Compatibility with the current pretraining integration and historical optimizers."""

import csv
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from fm4npp.models.mamba_config import build_backbone, optimizer_parameters
from fm4npp.pretrained import resolve_backbone
from fm4npp.models.mambagpt import Mamba1GPT
from train.pretrain.nppmamba import train_multi_gpu_mamba1 as pretrain
from train.pretrain.nppmamba.optimizer_state import parameter_names, restore_optimizer

try:
    from fm4npp.models.mamba3 import Mamba3SISO
    HAS_MAMBA3 = True
except ImportError:
    HAS_MAMBA3 = False

ROOT = Path(__file__).resolve().parents[3]


def params(version="mamba2", **overrides):
    result = dict(backbone_version=version, embed_dim=64, num_layers_backbone=1,
                  d_state=16, klen=1, dropout=0., embed_method="pos_only", pe_method="nerf",
                  stat_dir="/unused", use_mem_eff_path=False if version == "mamba2" else None,
                  min_lr=.001, max_lr=.002, warmup_steps=0, total_steps=4,
                  rep_aaai=False, loss_reweight=False, ablate_loss_scale=False,
                  grad_clip_value=1., n_eval_steps=1, save_checkpoint=True)
    result.update(overrides)
    return SimpleNamespace(**result)


def make_trainer(directory, version="mamba2", **overrides):
    channels = 7 if overrides.get("embed_method") == "pos_plus_aux" else 3
    batch = (torch.rand(2, 5, channels), None, torch.rand(2, 5, 3))
    args = SimpleNamespace(root_dir=directory, config=version, run_num="test")
    with patch.object(pretrain, "get_data_loader", return_value=([batch], None, [batch], None)), \
            patch("fm4npp.models.mamba2.RMSNormGated", None):
        return pretrain.Trainer(params(version, **overrides), args)


class PretrainingIntegrationTest(unittest.TestCase):
    def test_checkpoint_records_default_and_requires_legacy_for_unmarked_weights(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = make_trainer(root, "transformer")
            trainer.save_checkpoint(trainer.checkpoint_path)
            saved = torch.load(trainer.checkpoint_path, map_location="cpu", weights_only=False)
            self.assertEqual(saved["hilbert_angular_grid"], "unit_v2")
            self.assertEqual(saved["backbone_config"]["coord_system"], "eta")
            self.assertEqual(saved["backbone_config"]["backbone_version"], "transformer")
            resolved = resolve_backbone({"checkpoint": trainer.checkpoint_path})
            build_backbone(resolved["config"]).load_state_dict(saved["model_state"], strict=True)
            make_trainer(root, "transformer")
            with self.assertRaisesRegex(ValueError, "Checkpoint Hilbert grid"):
                make_trainer(root, "transformer", hilbert_angular_grid="legacy_v1")
            del saved["backbone_config"]["coord_system"]
            torch.save(saved, trainer.checkpoint_path)
            make_trainer(root, "transformer")
            with self.assertRaisesRegex(ValueError, "coordinate system"):
                make_trainer(root, "transformer", coord_system="theta")
            del saved["hilbert_angular_grid"]
            torch.save(saved, trainer.checkpoint_path)
            with self.assertRaisesRegex(ValueError, "Unmarked historical checkpoints"):
                make_trainer(root, "transformer")
            make_trainer(root, "transformer", hilbert_angular_grid="legacy_v1")

    def test_theta_checkpoint_requires_matching_coordinates_to_resume(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = make_trainer(root, "transformer", coord_system="theta")
            trainer.save_checkpoint(trainer.checkpoint_path)
            selection = {"checkpoint": trainer.checkpoint_path}
            self.assertEqual(resolve_backbone(selection)["config"]["coord_system"], "theta")
            make_trainer(root, "transformer", coord_system="theta")
            with self.assertRaisesRegex(ValueError, "coordinate system"):
                make_trainer(root, "transformer")
            with self.assertRaisesRegex(ValueError, "Conflicting backbone settings"):
                resolve_backbone({**selection, "config": {"coord_system": "eta"}})

    def test_geometric_chord_and_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as root:
            options = dict(coord_system="theta", knn_rule="geometric", use_sincos_target=True)
            trainer = make_trainer(root, "transformer", **options)
            inputs = torch.rand(1, 2, 3)
            targets = torch.tensor([[[.25, 0., .5], [-100., -100., -100.]]])
            pred = torch.tensor([[[.75, 0., 1., .25], [2., 2., 2., 2.]]], requires_grad=True)
            with patch.object(trainer.model, "forward", return_value=pred):
                errors = trainer._squared_errors(inputs, targets, targets != -100)
            torch.testing.assert_close(errors, torch.tensor([.5**2 + 4/(2*torch.pi)**2 + .25**2]))
            errors.sum().backward()
            self.assertEqual(pred.grad[:, 1].abs().sum(), 0.)
            trainer.save_checkpoint(trainer.checkpoint_path)
            self.assertEqual(resolve_backbone({"checkpoint": trainer.checkpoint_path})["config"]["coord_system"], "theta")
            make_trainer(root, "transformer", **options)
            with self.assertRaisesRegex(ValueError, "objective mismatch"):
                make_trainer(root, "transformer", **dict(options, knn_rule="distance"))

    def test_short_cli_uses_the_hdf5_recipe(self):
        with patch("sys.argv", ["train.pretrain", "--data-root", "/sample/skim"]), \
             patch.dict(os.environ, {"CLAS12_ARTIFACT_ROOT": "/sample/results"}), \
             patch.object(pretrain, "Trainer") as trainer:
            pretrain.main()
            config, args = trainer.call_args.args
            self.assertEqual(args.config, "scale_w64_d12_bgmerged_hdf5")
            self.assertEqual(args.root_dir, "/sample/results/pretrain")
            self.assertEqual((config.reader_type, config.data_root), ("hdf5", "/sample/skim"))
            trainer.return_value.launch.assert_called_once()

    def test_singleton_without_targets_does_not_step_or_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory, "transformer", n_eval_steps=40)
            singleton = (torch.zeros(1, 1, 3), None, torch.full((1, 1, 3), -100.))
            trainer.train_data_loader = [singleton]
            before = trainer.scheduler.state_dict()
            with self.assertRaisesRegex(ValueError, "no valid outward-neighbor targets"):
                trainer.train_one_epoch()
            self.assertEqual(trainer.iters, 0)
            self.assertEqual(trainer.scheduler.state_dict(), before)
            self.assertFalse(trainer.optimizer.state)
            trainer.valid_data_loader = [singleton]
            with self.assertRaisesRegex(ValueError, "no valid outward-neighbor targets"):
                trainer.val_one_epoch(0.)
            self.assertFalse(Path(trainer.checkpoint_path).exists())

    def test_validation_depends_on_coordinates_not_batch_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory, "transformer", save_checkpoint=False)
            trainer.model = torch.nn.Identity()
            targets = torch.tensor([[[2.]*3, [-100.]*3], [[1.]*3, [1.]*3], [[-100.]*3]*2])
            def batch(target):
                return torch.zeros_like(target), None, target
            for groups in ([targets], list(targets.split(1)), [targets[:1], targets[1:]]):
                trainer.valid_data_loader = [batch(t) for t in groups]
                trainer.val_one_epoch(0.)
                self.assertAlmostEqual(trainer.logs['val_loss'].item(), 2.0)

    def test_weighted_mixed_batch_excludes_unsupervised_event(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, data in (("loss_bin_pp", [0., 10.]), ("loss_weight_pp", [2.])):
                with (Path(directory) / (name + ".pkl")).open("wb") as out:
                    pickle.dump(data, out)
            trainer = make_trainer(directory, "transformer", loss_reweight=True,
                                   stat_dir=directory, dropout=0., n_eval_steps=30, total_steps=1, warmup_steps=0)
            x, _, targets = trainer.train_data_loader[0]
            targets[1] = -100
            with torch.no_grad():
                predictions = trainer.model(x.to(trainer.device)).cpu()
                expected = 2 * (predictions[0] - targets[0]).square().mean().item()
            trainer.train_data_loader = [(x, None, torch.full_like(targets, -100)), (x, None, targets)]
            with patch.object(trainer, "log_globalfile") as log:
                trainer.train_one_epoch()
            self.assertAlmostEqual(log.call_args_list[0].args[2], expected, places=5)
            self.assertEqual(trainer.iters, 1)
            self.assertTrue(Path(trainer.checkpoint_path).is_file())

    def test_current_recipe_defaults_keep_mamba1_weights_and_shapes(self):
        for file, key in (("mamba_v602_sweep.yaml", "scale_w64_d12_v602"),
                          ("mamba_v701_aux_sweep.yaml", "scale_w64_d12_v701aux"),
                          ("mamba_v701_pitch_sweep.yaml", "scale_w64_d12_v701pitch")):
            with self.subTest(recipe=key):
                config = yaml.safe_load((ROOT / "scripts/configs" / file).read_text())[key]
                config["num_layers_backbone"] = 1
                torch.manual_seed(81)
                old = Mamba1GPT(embed_dim=config["embed_dim"], num_layers=1,
                                d_state=config["d_state"], klen=config["klen"],
                                dropout=config["dropout"], embed_method=config["embed_method"],
                                pe_method=config["pe_method"])
                torch.manual_seed(81)
                new = build_backbone(config, default="mamba1")
                self.assertEqual(old.state_dict().keys(), new.state_dict().keys())
                for name, value in old.state_dict().items():
                    torch.testing.assert_close(new.state_dict()[name], value, rtol=0, atol=0)
                self.assertEqual(new.backbone_version, "mamba1")
                width = 3 if config["embed_method"] == "pos_only" else 7
                embedding, _ = new.embedder(torch.rand(2, 5, width))
                self.assertEqual(embedding.shape, (2, 5, 64))

    def test_mup_training_validation_limit_and_named_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory, use_mup=True, mup_base_width=128,
                                   max_val_batches=1, weight_decay=.02)
            self.assertEqual(len(trainer.optimizer.param_groups), 2)
            self.assertEqual(trainer._mup_matrix_group_indices, [1])
            trainer.valid_data_loader *= 2
            trainer.train_one_epoch()
            rate = trainer.scheduler.get_lr()[0]
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], rate)
            self.assertAlmostEqual(trainer.optimizer.param_groups[1]["lr"], rate / .5)
            # Main's max_val_batches denominator must stay capped at one batch.
            with torch.no_grad():
                x, _, target = trainer.valid_data_loader[0]
                expected = (trainer.model(x.to(trainer.device)) - target.to(trainer.device)).square().mean()
            torch.testing.assert_close(trainer.logs["val_loss"].squeeze(), expected)
            resumed = make_trainer(directory, use_mup=True, mup_base_width=128,
                                   max_val_batches=1, weight_decay=.02)
            self.assertEqual(resumed.iters, trainer.iters)
            self.assertEqual(resumed.best_loss, trainer.best_loss)
            self.assertEqual(resumed.scheduler.state_dict(), trainer.scheduler.state_dict())
            self.assertEqual(parameter_names(resumed.model, resumed.optimizer),
                             parameter_names(trainer.model, trainer.optimizer))
            old = torch.load(trainer.checkpoint_path, map_location="cpu", weights_only=False)
            del old["validation_metric"]
            torch.save(old, trainer.checkpoint_path)
            legacy = make_trainer(directory, use_mup=True, mup_base_width=128, weight_decay=.02)
            self.assertEqual(legacy.iters, trainer.iters)
            self.assertEqual(legacy.best_loss, float("inf"))

    def test_width_scaling_applies_to_first_update_and_survives_resume(self):
        for enabled, base_width in ((True, 16), (True, 64), (True, 256), (False, 16)):
            with self.subTest(enabled=enabled, base_width=base_width), \
                    tempfile.TemporaryDirectory() as directory:
                options = dict(use_mup=enabled, mup_base_width=base_width,
                               warmup_steps=1, n_eval_steps=100, weight_decay=.02)
                trainer = make_trainer(directory, "transformer", **options)
                ratio = 64 / base_width if enabled else 1.

                def rates(subject):
                    return [g["lr"] for g in subject.optimizer.param_groups]

                expected = [trainer.params.min_lr, trainer.params.min_lr / ratio]
                self.assertEqual(rates(trainer), expected)
                consumed = []
                original_step = trainer.optimizer.step

                def step(*args, **kwargs):
                    consumed.append(rates(trainer))
                    return original_step(*args, **kwargs)

                with patch.object(trainer.optimizer, "step", side_effect=step):
                    trainer.train_one_epoch()
                self.assertEqual(consumed, [expected])
                trainer.save_checkpoint(trainer.checkpoint_path)
                resumed = make_trainer(directory, "transformer", **options)
                # Restoring already-scaled saved rates must not scale them again.
                self.assertEqual(rates(resumed), rates(trainer))
                self.assertEqual(resumed.scheduler.state_dict(), trainer.scheduler.state_dict())
                resumed.train_data_loader = trainer.train_data_loader
                trainer.train_one_epoch()
                resumed.train_one_epoch()
                self.assertEqual(rates(resumed), rates(trainer))
                for name, value in trainer.model.state_dict().items():
                    torch.testing.assert_close(resumed.model.state_dict()[name], value,
                                               rtol=0, atol=0)

    def test_launch_writes_local_training_and_validation_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory, "transformer", max_epochs=1, total_steps=1)
            trainer.launch()
            with open(trainer.globalfile, newline="") as stream:
                train, val = csv.DictReader(stream)
            self.assertEqual((train["split"], val["split"]), ("train", "val"))
            self.assertEqual((train["step"], val["step"]), ("1", "1"))
            self.assertGreaterEqual(float(train["loss"]), 0.)
            self.assertEqual(float(val["loss"]), trainer.logs["val_loss"].item())
            self.assertEqual(float(train["lr"]), trainer.scheduler.get_lr()[0])

    @unittest.skipUnless(HAS_MAMBA3, "Mamba3 is optional")
    def test_mamba3_mup_scales_matrix_groups_and_keeps_no_decay(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory, "mamba3", use_mup=True, mup_base_width=128)
            self.assertEqual(len(trainer.optimizer.param_groups), 3)
            self.assertEqual(trainer._mup_matrix_group_indices, [2])
            trainer.scheduler.step()
            rate = trainer.scheduler.get_lr()[0]
            trainer._scale_mup_matrix_lr()
            for index, group in enumerate(trainer.optimizer.param_groups):
                expected = rate / .5 if index in trainer._mup_matrix_group_indices else rate
                self.assertAlmostEqual(group["lr"], expected)
                if any(getattr(p, "_no_weight_decay", False) for p in group["params"]):
                    self.assertEqual(group["weight_decay"], 0.)


class LegacyOptimizerResumeTest(unittest.TestCase):
    def check_layout(self, version, layout):
        model = build_backbone(params(version), default="mamba1")
        all_params = list(model.parameters())
        trainable = [p for p in all_params if p.requires_grad]
        rank = [{"params": [p for p in trainable if p.ndim <= 1]},
                {"params": [p for p in trainable if p.ndim > 1]}]
        old_groups = (all_params if layout == "single" else rank if layout == "rank" else
                      optimizer_parameters(model))
        old = torch.optim.AdamW(old_groups, lr=.001, weight_decay=.1)
        sum(p.square().sum() for p in trainable).backward()
        old.step()
        saved = old.state_dict()
        new_groups = optimizer_parameters(model, rank[:1]) + optimizer_parameters(model, rank[1:])
        new = torch.optim.AdamW(new_groups, lr=.002, weight_decay=.1)
        restore_optimizer(model, new, {"optimizer_state_dict": saved})
        for p in trainable:
            torch.testing.assert_close(new.state[p]["exp_avg"], old.state[p]["exp_avg"], rtol=0, atol=0)
            torch.testing.assert_close(new.state[p]["exp_avg_sq"], old.state[p]["exp_avg_sq"], rtol=0, atol=0)
        self.assertEqual({id(p) for g in new.param_groups for p in g["params"]}, {id(p) for p in trainable})

    def test_legacy_single_and_current_rank_groups(self):
        for layout in ("single", "rank"):
            with self.subTest(layout=layout):
                self.check_layout("mamba1", layout)

    @unittest.skipUnless(HAS_MAMBA3, "Mamba3 is optional")
    def test_original_mamba3_no_decay_groups(self):
        self.check_layout("mamba3", "no_decay")

    def test_invalid_named_parameter_join_is_rejected(self):
        model = build_backbone(params("mamba2"))
        optimizer = torch.optim.AdamW(model.parameters())
        names = parameter_names(model, optimizer)
        names[0][0] = names[0][1]
        with self.assertRaisesRegex(ValueError, "duplicated"):
            restore_optimizer(model, optimizer, {"optimizer_state_dict": optimizer.state_dict(),
                                                  "optimizer_param_names": names})


@unittest.skipUnless(torch.cuda.is_available() and HAS_MAMBA3,
                     "CUDA and Mamba3 are required for trainer execution")
class PretrainingCUDATest(unittest.TestCase):
    def test_mamba3_mup_center_and_aux_training_validation_and_resume(self):
        for method in ("pos_only", "pos_plus_aux"):
            with self.subTest(embed_method=method), tempfile.TemporaryDirectory() as directory:
                options = dict(use_mup=True, mup_base_width=128, embed_method=method)
                trainer = make_trainer(directory, "mamba3", **options)
                trainer.train_one_epoch()
                self.assertTrue(torch.isfinite(trainer.logs["val_loss"]).all())
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                    for p in trainer.model.parameters()))
                expected = {name: tensor.clone() for name, tensor in trainer.model.state_dict().items()}
                resumed = make_trainer(directory, "mamba3", **options)
                self.assertEqual(resumed.iters, 1)
                for name, tensor in expected.items():
                    torch.testing.assert_close(resumed.model.state_dict()[name], tensor, rtol=0, atol=0)
                resumed.train_one_epoch()
                self.assertEqual(resumed.iters, 2)
                rate = resumed.scheduler.get_lr()[0]
                for index, group in enumerate(resumed.optimizer.param_groups):
                    self.assertAlmostEqual(group["lr"], rate / .5 if index in resumed._mup_matrix_group_indices else rate)


if __name__ == "__main__":
    unittest.main()
