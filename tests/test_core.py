import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from polyv.geometry import pool_coordinates, sinusoidal_xyz, unproject
from polyv.model import PolyV, PolyVConfig
from polyv.moe import SparseMoE


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(12)  # frozen non-FFN weights, as attention/norms in Qwen
        self.mlp = nn.Sequential(nn.Linear(12, 20), nn.SiLU(), nn.Linear(20, 12))

    def forward(self, hidden):
        return hidden + self.mlp(self.norm(hidden))


class ToyInner(nn.Module):
    """Stands in for Qwen2_5_VLModel: returns last_hidden_state only."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 12)
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([ToyLayer() for _ in range(2)])
        self.visual = nn.Module()
        self.visual.patch_embed = nn.Linear(12, 12)  # frozen, as in Qwen's vision tower
        self.visual.blocks = nn.ModuleList()
        self.visual.merger = nn.Linear(12, 12)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        # Prefix causal context so synergy positions see earlier input in this test.
        hidden = self.embedding(input_ids).cumsum(1)
        for layer in self.language_model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=hidden)


class ToyBackbone(nn.Module):
    """Qwen-shaped test double; does not test real Qwen compatibility."""
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=12))
        self.model = ToyInner()
        self.lm_head = nn.Linear(12, 32)

    def get_input_embeddings(self):
        return self.model.embedding


def full_logits_ce(model, ids, labels):
    """Reference: HF-style CE over full logits, shifted by one."""
    logits = model.backbone.lm_head(model.backbone.model(ids).last_hidden_state)
    return nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten(),
                                       ignore_index=-100)


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_cloned_experts_match_dense_and_roundtrip(self):
        ffn = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8))
        moe = SparseMoE(ffn, 8)
        x = torch.randn(2, 5, 8)
        torch.testing.assert_close(moe(x), ffn(x))
        other = SparseMoE(ffn, 8)
        with tempfile.TemporaryFile() as file:
            torch.save(moe.state_dict(), file)
            file.seek(0)
            other.load_state_dict(torch.load(file, weights_only=True))
        torch.testing.assert_close(other(x), moe(x))

    def test_padding_statistics_and_mask_validation(self):
        moe = SparseMoE(nn.Linear(4, 4), 4)
        x = torch.randn(1, 3, 4)
        moe.valid_mask = torch.tensor([[1, 1, 0]])
        moe(x)
        before = moe.aux_loss.detach().clone()
        x[:, -1] = 10000
        moe(x)
        torch.testing.assert_close(before, moe.aux_loss)
        self.assertAlmostEqual(float(moe.stats["fraction"].sum()), 1)
        moe.valid_mask = torch.ones(1, 2)
        with self.assertRaises(ValueError):
            moe(x)

    def test_router_and_selected_expert_gradients(self):
        moe = SparseMoE(nn.Linear(4, 4), 4)
        with torch.no_grad():
            for i, expert in enumerate(moe.experts):
                expert.weight.mul_(i+1)
        result = moe(torch.randn(2, 5, 4))
        (result.square().mean()+moe.aux_loss*.01).backward()
        self.assertGreater(float(moe.router.weight.grad.abs().sum()), 0)
        self.assertTrue(any(e.weight.grad is not None for e in moe.experts))

    def test_unrouted_trainable_experts_still_get_gradients(self):
        moe = SparseMoE(nn.Linear(4, 4), 4)
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.weight[:, 0] = torch.tensor([3., 2., -5., -5.])
        moe(torch.ones(1, 3, 4)).sum().backward()  # experts 2 and 3 receive no tokens
        for expert in moe.experts:
            self.assertIsNotNone(expert.weight.grad)
        self.assertEqual(float(moe.experts[3].weight.grad.abs().sum()), 0)

    def test_answer_only_logits_match_full_ce(self):
        model = PolyV(ToyBackbone(), PolyVConfig(moe_layers=()))
        ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
        labels = ids.clone()
        labels[0, :4] = -100
        labels[1, :2] = -100
        labels[1, 5] = -100
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        torch.testing.assert_close(result["losses"]["ce"], full_logits_ce(model, ids, labels))
        self.assertEqual(result["outputs"].logits.shape[1], 4)  # positions 1..4 predict labels
        last = model(input_ids=ids, logits_to_keep=1)["outputs"].logits
        full = model.backbone.lm_head(model.backbone.model(ids).last_hidden_state)
        torch.testing.assert_close(last, full[:, -1:])
        with self.assertRaises(ValueError):
            model(input_ids=ids, labels=labels, logits_to_keep=1)

    def test_world_geometry_and_masked_pooling(self):
        depth = torch.tensor([[[1., 0.], [1., 1.]]])
        transform = torch.eye(4)[None]
        transform[:, 0, 3] = 2
        xyz, valid = unproject(depth, torch.eye(3)[None], transform)
        torch.testing.assert_close(xyz[0, 0, 0], torch.tensor([2., 0., 1.]))
        coordinates, mask = pool_coordinates(xyz, valid, (1, 1))
        torch.testing.assert_close(coordinates[0], torch.tensor([7/3, 2/3, 1.]))
        self.assertTrue(mask.item())
        encoded = sinusoidal_xyz(coordinates, 13, torch.tensor([False]))
        self.assertEqual(encoded.shape, (1, 13))
        self.assertEqual(float(encoded.abs().sum()), 0)

    def test_stage_freezing_and_coarse_gradient(self):
        model = PolyV(ToyBackbone(), PolyVConfig(moe_layers=(0,), synergy_token_id=31,
                                               num_synergy_tokens=2, video_dim=5))
        model.set_stage("stage2_1", router_only=True)
        self.assertFalse(next(model.moes[0].experts.parameters()).requires_grad)
        self.assertTrue(model.moes[0].router.weight.requires_grad)
        ids = torch.tensor([[1, 2, 31, 31, 3, 4]])
        labels = ids.clone()
        labels[:, :4] = -100
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                       teacher_targets={"video": torch.randn(1, 5)})
        result["loss"].backward()
        self.assertIsNotNone(next(model.alignment.parameters()).grad)
        self.assertIsNone(model.backbone.model.embedding.weight.grad)
        model.set_stage("stage2_2")
        self.assertFalse(next(model.alignment.parameters()).requires_grad)
        self.assertTrue(next(model.moes[0].experts.parameters()).requires_grad)
        with self.assertRaises(ValueError):
            model(input_ids=ids[:, :2], teacher_targets={"video": torch.randn(1, 5)})

    def test_dense_stages_and_invalid_indices(self):
        model = PolyV(ToyBackbone(), PolyVConfig(moe_layers=()))
        model.set_stage("stage1_1")
        names = [n for n,p in model.named_parameters() if p.requires_grad]
        self.assertTrue(all("visual.merger" in n for n in names))
        self.assertTrue(names)
        model.set_stage("stage1_2", ffn_layers=[1])
        names = [n for n,p in model.named_parameters() if p.requires_grad]
        self.assertTrue(names)
        self.assertTrue(all(".layers.1.mlp." in n for n in names))
        for bad in (None, [], [2]):
            with self.assertRaises(ValueError):
                model.set_stage("stage1_2", ffn_layers=bad)
        with self.assertRaises(ValueError):
            model.set_stage("stage1_1", ffn_layers=[1])
        with self.assertRaises(ValueError):
            PolyV(ToyBackbone(), PolyVConfig(moe_layers=(28,)))


if __name__ == "__main__":
    unittest.main()
