"""Frozen finder initialization, native readouts and checkpoint compatibility."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from fm4npp.models.frozen_backbone import backbone_fingerprint, random_backbone
from fm4npp.models.mamba_config import build_backbone
from fm4npp.models.mambagpt import MambaGPT
from fm4npp.pretrained import export_backbone_config
from train.downstream.eval.evaluate_track_finding import configure_evaluation_backbone, load_checkpoint
from train.downstream.backbone_attachment import backbone_options
from train.downstream.finding_backbone import finding_head_state
from train.downstream.input_representation import input_config, validate_checkpoint_inputs
from train.downstream.track_finding_contract import decoder_settings
from train.downstream.track_finding_trainer import DownstreamTrainer
from train.downstream.trackinghead import MambaAttentionHead


class FindingBackboneReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def params(self, **settings):
        return SimpleNamespace(**{
            "backbone_version": "mamba1",
            "embed_dim": 16,
            "num_layers_backbone": 2,
            "klen": 1,
            "embed_method": "pos_only",
            "num_prototypes": 2,
            "max_gt_classes": 2,
            "adapter_embed_dim": 16,
            "num_heads_decoder": 2,
            "pretrained_ckpt": None,
            **settings,
        })

    def test_mamba1_pretraining_reset_and_rng_isolation(self):
        params = self.params()
        state_before = torch.random.get_rng_state()
        first = random_backbone(params, 101)
        second = random_backbone(params, 101)
        third = random_backbone(params, 202)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state_before))
        self.assertEqual(backbone_fingerprint(first), backbone_fingerprint(second))
        self.assertNotEqual(backbone_fingerprint(first), backbone_fingerprint(third))
        self.assertFalse(any(p.requires_grad for p in first.parameters()))
        self.assertFalse(any(m.training for m in first.modules()))
        biases = [p for name, p in first.named_parameters() if name.endswith("dt_proj.bias")]
        self.assertEqual(len(biases), params.num_layers_backbone)
        self.assertTrue(all(not torch.any(bias) for bias in biases))

    def test_final_state_matches_prediction_head_input_and_legacy_singleton(self):
        params = self.params(backbone_source="random", backbone_init_seed=101,
                             backbone_readout="final_normalized")
        trainer = object.__new__(DownstreamTrainer)
        trainer.params = params
        trainer.device = torch.device("cpu")
        trainer.backbone_options = backbone_options(params)
        # Linear residual blocks make this test independent of fused CUDA kernels.
        model = MambaGPT(embed_dim=16, num_layers=0, klen=1, embed_method="pos_only")
        model.mamba_layers.extend(nn.Linear(16, 16) for _ in range(2))
        trainer.model = model.eval().requires_grad_(False)

        points = torch.rand(2, 7, 3)
        points[1, -2:] = -100
        mask = points[..., 0] != -100
        captured = []
        hook = model.output_layer.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        try:
            model(points)
        finally:
            hook.remove()

        trainer.down_model = trainer.build_head().eval()
        self.assertNotIn("weighted_avg_weights", trainer.down_model.state_dict())
        legacy = MambaAttentionHead(input_dim=16, embed_dim=16, num_layers=0,
                                    num_embedder_layers=0, num_prototypes=2, num_heads=2,
                                    num_feature_layers=1, num_output_dim=16, embed_method="pos_only").eval()
        legacy.load_state_dict({**trainer.down_model.state_dict(), "weighted_avg_weights": torch.ones(1)})
        expected = legacy(points, captured[0].unsqueeze(0), pretrain=True, padding_mask=mask)
        previous_precision = torch.get_float32_matmul_precision()
        observed = trainer.predict_batch(points, mask, pretrain=True)
        self.assertEqual(torch.get_float32_matmul_precision(), previous_precision)
        for name in ("class_probs", "mask_probs"):
            torch.testing.assert_close(observed[name], expected[name], rtol=0, atol=0)
        observed["mask_probs"].sum().backward()
        self.assertIsNotNone(trainer.down_model.input_proj[1].weight.grad)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_standard_evaluation_infers_archived_readout_and_native_seed(self):
        for readout, archived in (("final_normalized", True), ("layer_mixture", True),
                                  ("final_normalized", False), ("layer_mixture", False)):
            with self.subTest(readout=readout, archived=archived), tempfile.TemporaryDirectory() as directory:
                params = self.params()
                options = {"source": "random", "readout": readout, "init_seed": 101,
                           "init_recipe": "mamba3_native" if archived else "mamba1_legacy",
                           "matmul_precision": "high" if archived else "highest"}
                trainer = object.__new__(DownstreamTrainer)
                trainer.params = params
                trainer.device = torch.device("cpu")
                trainer.backbone_options = options
                trainer.down_model = trainer.build_head()
                state = trainer.down_model.state_dict()
                checkpoint = {"model_state_dict": state, "hilbert_angular_grid": "unit_v2", "forward_config": {
                    "use_pretrained_backbone": True, "backbone_sha256": "weight-fingerprint",
                    "decoder": decoder_settings(vars(params), trainer.down_model),
                }}
                if archived:
                    final = readout == "final_normalized"
                    checkpoint["conventional_audit"] = {
                        "arm": "C" if final else "D_random", "random_seed": 101,
                        "attachment": "random_final_norm" if final else "random_weighted_residuals",
                        "control": {"state_sha256": "weight-fingerprint"},
                    }
                    if final:
                        state["weighted_avg_weights"] = torch.ones(1)
                        with self.assertRaisesRegex(ValueError, "inference only"):
                            finding_head_state(checkpoint, inference=False)
                    params.backbone_version = "mamba3"
                else:
                    checkpoint["forward_config"]["backbone_options"] = options
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    configure_evaluation_backbone(self.params(), {"use_pretrained_backbone": False}, checkpoint)
                use_backbone = configure_evaluation_backbone(params, {}, checkpoint)
                self.assertTrue(use_backbone)
                trainer.backbone_options = backbone_options(params)
                self.assertEqual(trainer.backbone_options, options)
                trainer.backbone_sha256 = "weight-fingerprint"
                trainer.model = nn.Identity()
                trainer.log_to_screen = False
                path = Path(directory) / "adapter.pth"
                torch.save(checkpoint, path)
                load_checkpoint(trainer, path, use_backbone)
                self.assertEqual(trainer.down_model.weighted_avg_weights is None, readout == "final_normalized")
                trainer.backbone_sha256 = "different"
                with self.assertRaisesRegex(ValueError, "different pretrained backbone weights"):
                    load_checkpoint(trainer, path, use_backbone)

    def test_finding_evaluation_resolves_coordinates_from_weights_or_descriptor(self):
        config = dict(backbone_version="transformer", embed_dim=16, num_layers_backbone=2,
                      klen=1, embed_method="pos_only", pe_method="nerf", coord_system="theta")
        model = build_backbone(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "backbone.pt"
            theta = export_backbone_config(config, model)
            unmarked = {key: val for key, val in theta.items() if key != "coord_system"}
            for metadata, descriptor, expected in ((theta, {}, "theta"), (unmarked, {}, "eta"),
                    (unmarked, {"coord_system": "theta"}, "theta"),
                    (unmarked, {"coord_system": "eta"}, "eta")):
                with self.subTest(expected=expected, descriptor=descriptor, metadata=metadata):
                    torch.save({"model_state": model.state_dict(), "backbone_config": metadata}, path)
                    params = self.params()
                    analysis = {"use_pretrained_backbone": True, "pretrained_backbone": {
                        "checkpoint": str(path), "config": descriptor,
                    }}
                    self.assertTrue(configure_evaluation_backbone(params, analysis, {}))
                    self.assertEqual(getattr(params, "coord_system", "eta"), expected)
                    saved = {"input_config": input_config({"coord_system": expected})}
                    validate_checkpoint_inputs(saved, params)
                    opposite = "theta" if expected == "eta" else "eta"
                    with self.assertRaisesRegex(ValueError, "Checkpoint input representation differs"):
                        validate_checkpoint_inputs(saved, {"coord_system": opposite})

    def test_finding_evaluation_infers_historical_mode_without_analysis_flag(self):
        config = dict(backbone_version="transformer", embed_dim=16, num_layers_backbone=2,
                      klen=1, embed_method="pos_only", pe_method="nerf")
        model = build_backbone(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "backbone.pt"
            torch.save({"model_state": model.state_dict(), "backbone_config": export_backbone_config(config, model)}, path)
            analysis = {"pretrained_checkpoint": str(path)}
            for checkpoint in (
                {"forward_config": {"use_pretrained_backbone": True}},
                {"params": {"params": {"pretrained_ckpt": None}, "pretrained_ckpt": "/old/backbone.pt"}},
            ):
                params = self.params()
                self.assertTrue(configure_evaluation_backbone(params, analysis, checkpoint))
                self.assertEqual(params.pretrained_ckpt, str(path))

    def test_random_source_requires_seed_and_supported_initialization(self):
        for params, message in (
            (self.params(backbone_source="random"), "unsigned 64-bit"),
            (self.params(backbone_source="random", backbone_init_seed=True), "unsigned 64-bit"),
            (self.params(backbone_source="random", backbone_init_seed=101, backbone_version="mamba2"),
             "verified Mamba1 or Mamba3"),
            (self.params(backbone_source="checkpoint_embed_random_body", backbone_init_seed=101),
             "requires a backbone checkpoint"),
            (self.params(backbone_readout="final_normalized"), "requires a frozen backbone"),
        ):
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, message):
                backbone_options(params)


if __name__ == "__main__":
    unittest.main()
