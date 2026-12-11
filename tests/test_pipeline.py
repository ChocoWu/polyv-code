"""Stage hand-off pieces: partial checkpoints, resumable snapshots, generation prompts.

Uses the Qwen-shaped test double and a fake processor; real Qwen runs in
scripts/smoke_test.sh.
"""
import json
import re
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from polyv.checkpoint import is_new_key, load_checkpoint, partial_keys, save_checkpoint
from polyv.data.dataset import PolyVDataset
from polyv.model import PolyV, PolyVConfig
from polyv.training import keep_trainable_fp32, load_snapshot, save_snapshot
from test_core import ToyBackbone


def toy(stage="stage2_1", moe=(0,), seed=0):
    torch.manual_seed(seed)
    model = PolyV(ToyBackbone(), PolyVConfig(moe_layers=moe, synergy_token_id=31,
                                           num_synergy_tokens=2, video_dim=5 if moe else 0))
    model.set_stage(stage, ffn_layers=[0] if stage == "stage1_2" else None)
    keep_trainable_fp32(model)
    return model


def step(model, optimizer, seed):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 30, (1, 6), generator=generator)
    ids[0, 2:4] = 31
    labels = ids.clone()
    labels[0, :4] = -100
    result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                   teacher_targets={"video": torch.randn(1, 5, generator=generator)},
                   teacher_masks={"video": torch.tensor([True])})
    result["loss"].backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


class CheckpointTests(unittest.TestCase):
    def test_new_key_detection(self):
        self.assertTrue(is_new_key("backbone.model.language_model.layers.0.mlp.experts.1.0.weight"))
        self.assertTrue(is_new_key("backbone.model.language_model.layers.0.mlp.router.weight"))
        self.assertTrue(is_new_key("alignment.video.0.weight"))
        self.assertFalse(is_new_key("backbone.model.language_model.layers.1.mlp.0.weight"))

    def test_partial_roundtrip_over_same_backbone(self):
        with tempfile.TemporaryDirectory() as directory:
            backbone = Path(directory) / "backbone"
            backbone.mkdir()
            model = toy()
            with torch.no_grad():
                for p in model.parameters():
                    if p.requires_grad:
                        p.add_(1.0)
            keys = partial_keys(model)
            self.assertTrue(all(is_new_key(k) for k in keys))  # stage2_1: router/experts/alignment
            path = Path(directory) / "c.pt"
            save_checkpoint(model, path, model.state_dict(), keys, backbone, stage="stage2_1")
            fresh = toy()  # same seed: same "backbone" weights, fresh new modules
            fresh.backbone.model.language_model.layers[0].mlp.router.weight.data.zero_()
            load_checkpoint(fresh, path, backbone)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, fresh.state_dict()[name]), name)
            with self.assertRaises(ValueError):  # a different backbone directory is refused
                load_checkpoint(toy(), path, Path(directory))

    def test_partial_without_new_modules_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            dense = toy("stage1_2", moe=())
            path = Path(directory) / "dense.pt"
            save_checkpoint(dense, path, dense.state_dict(), partial_keys(dense), directory, stage="stage1_2")
            stored = torch.load(path, weights_only=True)["state_dict"]
            self.assertTrue(stored and all(".layers.0.mlp." in k for k in stored))  # only trained FFN
            moe = toy()
            with self.assertRaises(ValueError):  # MoE config differs from the dense checkpoint
                load_checkpoint(moe, path, directory)

    def test_carried_keys_are_saved(self):
        model = toy("stage1_2", moe=())
        carried = {"backbone.model.visual.merger.weight"}
        keys = partial_keys(model, carried)
        self.assertIn("backbone.model.visual.merger.weight", keys)
        self.assertNotIn("backbone.model.language_model.layers.1.mlp.0.weight", keys)


class SnapshotTests(unittest.TestCase):
    def test_resume_reproduces_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = toy()
            optimizer = torch.optim.AdamW([p for p in reference.parameters() if p.requires_grad], lr=1e-2)
            for seed in range(2):
                step(reference, optimizer, seed)
            save_snapshot(Path(directory) / "snap", reference, optimizer)
            for seed in range(2, 4):
                step(reference, optimizer, seed)

            resumed = toy(seed=1)  # different initial new-module weights: snapshot must override
            resumed.backbone.load_state_dict(toy().backbone.state_dict())
            reference_frozen = {k: v for k, v in toy().state_dict().items() if not is_new_key(k)}
            resumed.load_state_dict({**resumed.state_dict(), **reference_frozen})
            optimizer2 = torch.optim.AdamW([p for p in resumed.parameters() if p.requires_grad], lr=1e-2)
            load_snapshot(Path(directory) / "snap", resumed, optimizer2)
            for seed in range(2, 4):
                step(resumed, optimizer2, seed)
            for name, value in reference.state_dict().items():
                torch.testing.assert_close(resumed.state_dict()[name], value, msg=name)


class FakeTokenizer:
    SPECIAL = ["<|im_start|>", "<|im_end|>", "<synergy>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"]

    def __init__(self):
        self.vocab = {}

    def _id(self, piece):
        return self.vocab.setdefault(piece, len(self.vocab) + 100)

    def encode(self, text, add_special_tokens=False):
        pattern = "(" + "|".join(re.escape(s) for s in self.SPECIAL) + ")"
        ids = []
        for part in re.split(pattern, text):
            ids.extend([self._id(part)] if part in self.SPECIAL else [self._id(c) for c in part])
        return ids

    def convert_tokens_to_ids(self, token):
        return self._id(token)


class FakeProcessor:
    """Minimal Qwen-like chat template: one <|image_pad|> per merged image token."""

    def __init__(self):
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = ""
        for m in messages:
            content = m["content"] if isinstance(m["content"], str) else "".join(
                "<|vision_start|><|image_pad|><|vision_end|>" if c["type"] == "image" else c["text"]
                for c in m["content"])
            text += f"<|im_start|>{m['role']}\n{content}<|im_end|>\n"
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, images=None, videos=None, return_tensors="pt", **_):
        grids = [[1, i.height // 14, i.width // 14] for i in images or []]
        ids = torch.tensor([self.tokenizer.encode(text[0])])
        batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if grids:
            batch["image_grid_thw"] = torch.tensor(grids)
            batch["pixel_values"] = torch.zeros(sum(g[1] * g[2] for g in grids), 4)
        return batch


class FakeDataset(PolyVDataset):
    @property
    def processor(self):
        if self._processor is None:
            self._processor = FakeProcessor()
            tokenizer = self._processor.tokenizer
            self.synergy_token_id = tokenizer.convert_tokens_to_ids("<synergy>")
            self._start = tokenizer.encode("<|im_start|>assistant\n")
            self._end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        return self._processor


class GenerationPromptTests(unittest.TestCase):
    def test_prompt_matches_training_prefix_with_synergy(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "a.png"
            Image.new("RGB", (56, 56), "red").save(image)
            record = {"id": "x", "source": "t",
                      "turns": [{"role": "user", "text": "<media>\nWhat colour?"},
                                {"role": "assistant", "text": "Red."}],
                      "media": [{"type": "image", "ref": {"kind": "local", "path": str(image)},
                                 "decode": {"max_pixels": 56 * 56}}]}
            manifest = Path(directory) / "m.jsonl"
            manifest.write_text(json.dumps(record) + "\n")
            dataset = FakeDataset([str(manifest)], "unused", directory, synergy_tokens=2)
            train = dataset[0]
            prompt, reference = dataset.prompt(0)
            self.assertEqual(reference, "Red.")
            self.assertNotIn("labels", prompt)
            n = prompt["input_ids"].shape[1]
            # The prompt is exactly the training sequence up to the first supervised token...
            self.assertTrue(torch.equal(prompt["input_ids"][0], train["input_ids"][0, :n]))
            self.assertTrue((train["labels"][0, :n] == -100).all())
            self.assertNotEqual(int(train["labels"][0, n]), -100)
            # ...and ends with the synergy tokens, which are never supervised.
            synergy = dataset.synergy_token_id
            self.assertEqual(prompt["input_ids"][0, -2:].tolist(), [synergy, synergy])
            self.assertFalse((train["labels"] == synergy).any())

    def test_max_records_per_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for name in ("a", "b"):
                path = Path(directory) / f"{name}.jsonl"
                path.write_text("".join(json.dumps({"id": f"{name}{i}"}) + "\n" for i in range(5)))
                paths.append(str(path))
            dataset = FakeDataset(paths, "unused", directory, max_records=2)
            self.assertEqual([r["id"] for r in dataset.records], ["a0", "a1", "b0", "b1"])


if __name__ == "__main__":
    unittest.main()


class CheckpointRoutingTests(unittest.TestCase):
    """Recomputation must reuse the forward's expert choices (otherwise checkpoint recomputation fails)."""

    def build(self):
        from torch import nn
        from polyv.moe import SparseMoE
        torch.manual_seed(0)
        ffn = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8))
        moe = SparseMoE(ffn, 8, num_experts=4, top_k=2)
        for i, expert in enumerate(moe.experts):  # distinct experts
            with torch.no_grad():
                for p in expert.parameters():
                    p.add_(0.1 * (i + 1))
        return moe

    def run_once(self, moe, x, noisy, checkpointed):
        calls = []

        def jitter(module, args, output):
            calls.append(1)
            # Different noise at forward and at recomputation: routing would change.
            return output + torch.randn_like(output) * 5 if noisy and len(calls) > 1 else output

        handle = moe.router.register_forward_hook(jitter)
        try:
            moe.reset_selections()
            x = x.clone().requires_grad_(True)
            if checkpointed:
                out = torch.utils.checkpoint.checkpoint(moe, x, use_reentrant=False)
            else:
                out = moe(x)
            out.square().sum().backward()
        finally:
            handle.remove()
        return x.grad, {n: p.grad.clone() for n, p in moe.named_parameters() if p.grad is not None}

    def test_recompute_replays_routing(self):
        x = torch.randn(1, 64, 8)
        moe = self.build()
        reference = self.run_once(moe, x, noisy=False, checkpointed=False)
        moe.zero_grad(set_to_none=True)
        checkpointed = self.run_once(moe, x, noisy=False, checkpointed=True)
        torch.testing.assert_close(checkpointed[0], reference[0])
        for name in reference[1]:
            torch.testing.assert_close(checkpointed[1][name], reference[1][name], msg=name)
        moe.zero_grad(set_to_none=True)
        # Different router logits at recomputation: the saved choices keep shapes valid.
        self.run_once(moe, x, noisy=True, checkpointed=True)
        self.assertEqual(moe._selections, [])  # consumed by the recomputation

    def test_without_replay_recompute_fails(self):
        """Guards the test itself: the noise does change routing when choices are not kept."""
        moe = self.build()

        class NoReplay(list):
            def append(self, item):
                pass

        moe.reset_selections = lambda: None
        moe._selections = NoReplay()
        with self.assertRaises(torch.utils.checkpoint.CheckpointError):
            self.run_once(moe, torch.randn(1, 64, 8), noisy=True, checkpointed=True)


class VisualCallPaddingTests(unittest.TestCase):
    """FSDP ranks must run the vision tower equally often (otherwise FSDP collectives mismatch and corrupt weights)."""

    def test_every_forward_makes_two_visual_calls_and_loss_is_unchanged(self):
        from torch import nn
        from types import SimpleNamespace

        class ToyVisual(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = SimpleNamespace(in_channels=3, temporal_patch_size=2, patch_size=2)
                self.proj = nn.Linear(24, 12)
                self.merger = nn.Linear(12, 12)
                self.calls = []

            def forward(self, pixels, grid_thw):
                self.calls.append(tuple(grid_thw[0].tolist()))
                return self.merger(self.proj(pixels))

        model = toy("stage2_2")
        visual = ToyVisual()
        model.backbone.model.visual = visual
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        labels = ids.clone()
        labels[0, :4] = -100
        plain = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        self.assertEqual(visual.calls, [])
        model.sync_visual_calls = True
        padded = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        self.assertEqual(len(visual.calls), 2)  # text-only sample: two dummy passes
        torch.testing.assert_close(padded["loss"], plain["loss"])
        visual.calls.clear()
        # One real modality present: one dummy pass (the toy backbone ignores pixel_values).
        model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
              pixel_values=torch.zeros(4, 24))
        self.assertEqual(len(visual.calls), 1)
        padded["loss"].backward()  # dummy passes stay in the graph without changing gradients


class SynergyEmbeddingTests(unittest.TestCase):
    def test_trainable_in_stage2_1_only_and_replaces_synergy_rows(self):
        model = toy("stage2_1")
        table = model.backbone.get_input_embeddings()
        self.assertTrue(model.synergy.weight.requires_grad)
        self.assertFalse(table.weight.requires_grad)
        torch.testing.assert_close(model.synergy.weight[0], table.weight[31].float())
        with torch.no_grad():
            model.synergy.weight.fill_(3.0)
        ids = torch.tensor([[1, 31, 31, 2]])
        out = table(ids)
        self.assertTrue(torch.all(out[0, 1:3] == 3.0))
        self.assertFalse(torch.all(out[0, 0] == 3.0))
        # Gradients reach the synergy row through the full model.
        labels = torch.tensor([[-100, -100, -100, 2]])
        with torch.no_grad():
            model.synergy.weight.normal_()
        model(input_ids=torch.tensor([[1, 2, 31, 31, 5, 6]]), attention_mask=torch.ones(1, 6, dtype=torch.long),
              labels=torch.tensor([[-100, -100, -100, -100, 5, 6]]))["loss"].backward()
        self.assertIsNotNone(model.synergy.weight.grad)
        self.assertGreater(float(model.synergy.weight.grad.abs().sum()), 0)
        self.assertIsNone(table.weight.grad)
        self.assertIn("synergy.weight", partial_keys(model))
        for stage, trainable in (("stage2_2", False),):
            self.assertEqual(toy(stage).synergy.weight.requires_grad, trainable)
        self.assertIsNone(toy("stage1_2", moe=()).synergy)  # Stage 1 models have no synergy token


def test_clip_groups_clips_each_group_separately():
    from polyv.training import clip_groups
    small = torch.nn.Parameter(torch.zeros(4))
    large = torch.nn.Parameter(torch.zeros(4))
    small.grad = torch.full((4,), 0.1)   # norm 0.2: below the limit, untouched
    large.grad = torch.full((4,), 100.0)  # norm 200: clipped to 1 on its own
    total, norms = clip_groups({"router": [small], "synergy": [large]}, 1.0)
    assert abs(norms["router"] - 0.2) < 1e-5 and abs(norms["synergy"] - 200.0) < 1e-3
    assert abs(total - (0.2**2 + 200.0**2) ** 0.5) < 1e-3
    assert torch.allclose(small.grad, torch.full((4,), 0.1))
    assert abs(float(large.grad.norm()) - 1.0) < 1e-4


def test_dataset_pickles_without_cached_processor(tmp_path):
    import pickle
    from polyv.data.dataset import PolyVDataset
    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"id": "a", "conversations": []}\n')
    dataset = PolyVDataset([str(manifest)], "processor-path", str(tmp_path))
    dataset._processor = object()  # stands in for a loaded processor; must not be shipped
    copy = pickle.loads(pickle.dumps(dataset))
    assert copy._processor is None and copy._store is None and copy.records == dataset.records
