"""Exercise the shared attachment in classification and regression training/evaluation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from ruamel.yaml import YAML

from fm4npp.models.mamba_config import build_backbone
from fm4npp.utils import YParams
from train.downstream.backbone_attachment import (
    attachment_metadata, build_random_control, configure_attachment, configure_attachment_for_evaluation,
    read_backbone_features, validate_attachment_metadata,
)
from train.downstream import eval_point_classification, eval_track_regression
from train.downstream.point_classification_trainer import DownstreamTrainer as Classifier
from train.downstream.track_regression_trainer import DownstreamTrainer as Regressor, build_regression_head


class AttachmentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    @staticmethod
    def params(directory, **updates):
        path = Path(directory) / "model.yaml"
        with path.open("w") as stream:
            YAML().dump({"fixture": dict(
                backbone_version="mamba1", embed_dim=32, num_layers_backbone=2, klen=1,
                embed_method="pos_only", pe_method="nerf", num_output_classes=3,
                num_embedder_layers=0, adapter_version="transformer", adapter_embed_dim=32,
                backbone_batch_padding=3, backbone_sequence_padding=7, use_attention_head=False,
                hilbert_angular_grid="unit_v2", dropout=0., **updates,
            )}, stream)
        return YParams(str(path), "fixture")

    def test_hybrid_replays_embedder_and_random_body(self):
        with TemporaryDirectory() as directory:
            params = self.params(directory, backbone_source="random", backbone_init_seed=42)
            path = Path(directory) / "pretrain.tar"
            reference = build_backbone(params)
            ref_state = reference.state_dict()
            for name, tensor in ref_state.items():
                if name.startswith("embedder.") and tensor.is_floating_point():
                    tensor.fill_(.375)
            self.assertTrue(any(name.startswith("embedder.") for name in ref_state))
            torch.save({"model_state": ref_state, "hilbert_angular_grid": "unit_v2"}, path)
            random_options = configure_attachment(params)
            random, random_hash, _ = build_random_control(params, random_options, reference)

            params["backbone_source"] = "checkpoint_embed_random_body"
            options = configure_attachment(params, checkpoint=str(path))
            hybrid, state_hash, ref_hash = build_random_control(params, options, reference)
            self.assertNotEqual(random_hash, state_hash)
            for name, tensor in hybrid.state_dict().items():
                expected = ref_state if name.startswith("embedder.") else random.state_dict()
                torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)

            trainer = SimpleNamespace(backbone_options=options, backbone_sha256=state_hash,
                                      backbone_reference_sha256=ref_hash)
            checkpoint = attachment_metadata(trainer)
            restored = self.params(directory)
            self.assertEqual(configure_attachment_for_evaluation(
                restored, checkpoint, checkpoint=str(path),
            ), options)
            self.assertEqual(restored.params["backbone_init_seed"], 42)
            validate_attachment_metadata(checkpoint, trainer)
            with self.assertRaisesRegex(ValueError, "backbone_reference_sha256"):
                validate_attachment_metadata({**checkpoint, "backbone_reference_sha256": "wrong"}, trainer)

    def test_evaluation_uses_yaml_reference_for_pid_and_noise_relocation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "relocated.tar"
            params = self.params(root)
            torch.save({"model_state": build_backbone(params).state_dict()}, reference)
            for task in ("pid", "nid"):
                with self.subTest(task=task):
                    params = self.params(root, task=task, pretrained_ckpt=str(reference),
                                         reader_type="hdf5", limit_test_size=3)
                    options = configure_attachment(params)
                    checkpoint = root / "head.pt"
                    torch.save({
                        "backbone_options": options,
                        "hilbert_angular_grid": "unit_v2",
                        "training_config": {**params.params, "pretrained_ckpt": "/old/pretrain.tar",
                                            "pretrained_backbone": None},
                    }, checkpoint)
                    argv = ["--yaml_config", str(root / "model.yaml"), "--config", "fixture",
                            "--root_dir", str(root / task), "--checkpoint", str(checkpoint)]
                    with patch.object(eval_point_classification, "DownstreamTrainer") as trainer, \
                         patch("train.downstream.noise_evaluation.export_noise_evaluation") as export:
                        eval_point_classification.main(argv)
                    replay = trainer.call_args.args[0]
                    self.assertEqual(replay.pretrained_ckpt, str(reference))
                    self.assertTrue(trainer.return_value.launch.called)
                    if task == "pid":
                        self.assertTrue(trainer.return_value.inference.call_args.kwargs["pretrain"])
                    else:
                        export.assert_called_once()

    def test_legacy_pid_resolved_adapter_only_mode_overrides_yaml_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "pretrain.tar"
            params = self.params(root, task="pid", pretrained_ckpt=str(reference))
            torch.save({"model_state": build_backbone(params).state_dict()}, reference)
            # A resolved --no-pretrain setting must win over a stale YAML copy.
            checkpoint = root / "head.pt"
            torch.save({"params": {"params": params.params, "pretrained_ckpt": None}}, checkpoint)
            argv = ["--yaml_config", str(root / "model.yaml"), "--config", "fixture",
                    "--root_dir", directory, "--checkpoint", str(checkpoint)]
            with patch.object(eval_point_classification, "DownstreamTrainer") as trainer:
                eval_point_classification.main(argv)
                replay = trainer.call_args.args[0]
                self.assertIsNone(replay.pretrained_ckpt)
                self.assertIsNone(replay.pretrained_backbone)
                self.assertFalse(trainer.return_value.inference.call_args.kwargs["pretrain"])
                with self.assertRaisesRegex(ValueError, "AdapterOnly"):
                    eval_point_classification.main([*argv, "--pretrained_ckpt", str(reference)])
                trainer.assert_called_once()

    def test_legacy_pid_rejects_wrong_mode_on_direct_load(self):
        saved = {"params": {"pretrained_ckpt": None}}
        trainer = SimpleNamespace(backbone_options={"source": "checkpoint", "readout": "layer_mixture"})
        with self.assertRaisesRegex(ValueError, "input mode mismatch"):
            validate_attachment_metadata(saved, trainer)

    def test_legacy_frozen_replay_requires_a_reference_and_checks_saved_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, relocated, other = (root / name for name in ("original", "relocated", "other"))
            params = self.params(root, task="mom")
            model = build_backbone(params)
            torch.save({"model_state": model.state_dict()}, original)
            configure_attachment(params, checkpoint=str(original))
            saved = {"params": {"params": params.params}}
            original.rename(relocated)
            with torch.no_grad():
                next(model.parameters()).add_(1.)
            torch.save({"model_state": model.state_dict()}, other)

            with self.assertRaisesRegex(ValueError, "Pretrained mode requires"):
                configure_attachment_for_evaluation(self.params(root), saved)
            with self.assertRaisesRegex(ValueError, "mode disagrees"):
                configure_attachment_for_evaluation(self.params(root), saved, enabled=False)
            replay = self.params(root, pretrained_ckpt=str(other))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                configure_attachment_for_evaluation(replay, saved)
            options = configure_attachment_for_evaluation(replay, saved, checkpoint=str(relocated))
            self.assertEqual(options["source"], "checkpoint")
            self.assertEqual(replay.pretrained_ckpt, str(relocated))
            self.assertEqual(replay.pretrained_backbone["sha256"], params.pretrained_backbone["sha256"])

    def test_regression_evaluator_restores_reference_free_random_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            options = configure_attachment(self.params(
                root, task="mom", backbone_source="random", backbone_init_seed=7, backbone_readout="final_normalized",
            ))
            # Evaluate from a recipe that specifies only architecture.
            self.params(root, task="mom")
            checkpoint = root / "head.pt"
            torch.save({"backbone_options": options}, checkpoint)
            argv = ["--yaml_config", str(root / "model.yaml"), "--config", "fixture",
                    "--root_dir", str(root), "--checkpoint", str(checkpoint)]
            with patch.object(eval_track_regression, "DownstreamTrainer") as trainer:
                eval_track_regression.main(argv)
                with self.assertRaisesRegex(ValueError, "mode disagrees"):
                    eval_track_regression.main([*argv, "--no-pretrain"])
            params = trainer.call_args.args[0]
            self.assertEqual((params.backbone_init_seed, params.backbone_readout), (7, "final_normalized"))
            self.assertIsNone(params.pretrained_ckpt)
            self.assertEqual(trainer.return_value.inference.call_args.kwargs["checkpoint_path"], str(checkpoint))
            self.assertTrue(trainer.return_value.inference.call_args.kwargs["pretrain"])

    def test_classifier_and_regressor_update_and_replay_both_readouts(self):
        with TemporaryDirectory() as directory:
            for readout in ("layer_mixture", "final_normalized"):
                with self.subTest(readout=readout):
                    params = self.params(directory, backbone_source="random", backbone_init_seed=42,
                                         backbone_readout=readout)
                    options = configure_attachment(params)
                    backbone = build_backbone(params)
                    # Deterministic CPU residual blocks exercise the backbone forward API
                    # without requiring the CUDA selective-scan implementation.
                    backbone.mamba_layers = nn.ModuleList(nn.Linear(32, 32) for _ in range(2))
                    backbone.eval().requires_grad_(False)
                    points = torch.rand(4, 5, 3)
                    points[1, -2:] = -100
                    mask = points[..., 0] != -100
                    expected = read_backbone_features(backbone, points, options)

                    for trainer_type in (Classifier, Regressor):
                        with self.subTest(task=trainer_type.__module__):
                            trainer = object.__new__(trainer_type)
                            trainer.params, trainer.device, trainer.model = params, "cpu", backbone
                            trainer.backbone_options = options
                            trainer.regression_target_stats = {"mean": None, "std": None}
                            if trainer_type is Classifier:
                                head = trainer.build_head()

                                def predict():
                                    return trainer.predict_batch(points, mask, pretrain=True)["pred_logits"]

                                build_head = trainer.build_head
                            else:
                                head = trainer.down_model = build_regression_head(trainer)
                                torch.testing.assert_close(trainer._backbone_features(points), expected)

                                def predict():
                                    features = trainer._backbone_features(points)
                                    return trainer.down_model(
                                        points, features, pretrain=True, padding_mask=mask,
                                    )["pred_regression"]

                                def build_head():
                                    return build_regression_head(trainer)

                            optimizer = torch.optim.AdamW(head.parameters(), lr=0.01)
                            training_prediction = predict()
                            self.assertTrue(torch.isfinite(training_prediction).all())
                            training_prediction.square().mean().backward()
                            self.assertTrue(all(p.grad is None for p in backbone.parameters()))
                            if readout == "layer_mixture":
                                self.assertIsNotNone(head.weighted_avg_weights.grad)
                            else:
                                self.assertNotIn("weighted_avg_weights", head.state_dict())
                            optimizer.step()
                            head.eval()
                            selected = predict().detach()
                            restored = build_head().eval()
                            restored.load_state_dict(head.state_dict(), strict=True)
                            trainer.down_model = restored
                            torch.testing.assert_close(predict(), selected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
