import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from fm4npp.models.embed import EmbedderPosOnly
from fm4npp.models.mamba_config import build_backbone
from train.downstream.model import AttentionHead


class CLAS12InputContractTest(unittest.TestCase):
    def test_legacy_center_only_embedder_contract_is_unchanged(self):
        embedder = EmbedderPosOnly(pe_method="nerf", embed_dim=16)
        points = torch.rand(2, 3, 3)
        output, positional = embedder(points)
        torch.testing.assert_close(output, positional)
        self.assertEqual(tuple(output.shape), (2, 3, 16))

    def test_auxiliary_embedding_is_retired(self):
        for family in ("mamba1", "mamba2", "mamba3", "transformer"):
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "Unknown embed_method"):
                build_backbone({"backbone_version": family, "embed_method": "pos_plus_aux"})

    def test_attention_head_preserves_historical_position_encoding(self):
        options = dict(input_dim=32, embed_dim=32, num_layers=1, num_embedder_layers=0,
                       embed_method="pos_only", num_output_dim=2)
        legacy = AttentionHead(**options, pe_method="nerf")
        restored = AttentionHead(**options, pe_method="none")
        restored.load_state_dict(legacy.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
