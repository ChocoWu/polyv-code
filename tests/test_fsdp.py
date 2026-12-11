"""Two-process FSDP2 check with the Qwen-shaped test double.

Uses CUDA/NCCL when two GPUs are visible, else CPU/gloo where torch supports CPU FSDP2
(>= 2.8; torch 2.6 lacks CPU streams). Covers mixed BF16-frozen/FP32-trainable units,
ranks with different routing, router-only gradient dropping and full state gathering.
It does not test real Qwen; scripts/smoke_fsdp.py does.
"""
import os
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from polyv.model import PolyV, PolyVConfig
from polyv.training import (check_uniform_units, clip_and_check, full_state_dict, keep_trainable_fp32,
                            load_snapshot, qwen_blocks, save_snapshot, shard, trainable_units)

CUDA = torch.cuda.is_available() and torch.cuda.device_count() >= 2
try:
    from polyv.training import fsdp_api
    fsdp_api()
    VERSION = tuple(int(part) for part in torch.__version__.split(".")[:2])
    AVAILABLE = dist.is_available() and (
        (CUDA and dist.is_nccl_available()) or (dist.is_gloo_available() and VERSION >= (2, 8)))
except ImportError:
    AVAILABLE = False


def build():
    from test_core import ToyBackbone
    torch.manual_seed(0)
    model = PolyV(ToyBackbone(), PolyVConfig(moe_layers=(0, 1), synergy_token_id=31,
                                           num_synergy_tokens=2, video_dim=5))
    model.backbone.to(torch.bfloat16)  # frozen weights as loaded from the checkpoint
    model.set_stage("stage2_1")
    keep_trainable_fp32(model)
    return model


def worker(rank, world, path):
    # File rendezvous avoids TCP port races between test runs.
    kind = "cuda" if CUDA else "cpu"
    if CUDA:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if CUDA else "gloo", init_method=f"file://{path}.rendezvous",
                            rank=rank, world_size=world)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        model = build()
        shard(model, init_device_mesh(kind, (world,)), qwen_blocks(model))
        device = torch.device(kind, rank) if CUDA else torch.device("cpu")
        trainable = [p for p in model.parameters() if p.requires_grad]
        experts = [p for m in model.moes for p in m.experts.parameters()]
        optimizer = torch.optim.AdamW(trainable, lr=1e-2)
        before = {k: v.clone() for k, v in full_state_dict(model, True).items()}
        generator = torch.Generator().manual_seed(rank)  # different tokens => routing per rank
        for router_only in (True, False):
            ids = torch.randint(1, 30, (1, 6), generator=generator)
            ids[0, 3:5] = 31
            labels = ids.clone()
            labels[:, :5] = -100
            ids, labels = ids.to(device), labels.to(device)
            with torch.autocast(kind, dtype=torch.bfloat16):
                result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                               teacher_targets={"video": torch.randn(1, 5, generator=generator).to(device)})
            result["loss"].backward()
            if router_only:
                for p in experts:
                    p.grad = None
            clip_and_check(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state = full_state_dict(model, True)
            if rank == 0:
                torch.save({"router_only": router_only, "before": before, "after": state},
                           f"{path}.{int(router_only)}")
            before = {k: v.clone() for k, v in state.items()}

        # Snapshot under FSDP, then one more step on the original and on a resumed copy.
        def extra_step(m, opt):
            ids = torch.arange(1, 7).reshape(1, 6) + rank
            ids[0, 3:5] = 31
            labels = ids.clone()
            labels[:, :5] = -100
            ids, labels = ids.to(device), labels.to(device)
            with torch.autocast(kind, dtype=torch.bfloat16):
                out = m(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                        teacher_targets={"video": torch.ones(1, 5, device=device)})
            out["loss"].backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        save_snapshot(f"{path}.snap", model, optimizer)
        extra_step(model, optimizer)
        torch.manual_seed(100 + rank)
        resumed = build()
        with torch.no_grad():
            for p in resumed.parameters():
                if p.requires_grad:
                    p.normal_()  # snapshot must overwrite every trainable tensor
        shard(resumed, init_device_mesh(kind, (world,)), qwen_blocks(resumed))
        resumed_optimizer = torch.optim.AdamW([p for p in resumed.parameters() if p.requires_grad], lr=1e-2)
        load_snapshot(f"{path}.snap", resumed, resumed_optimizer)
        extra_step(resumed, resumed_optimizer)
        original, restored = full_state_dict(model, True), full_state_dict(resumed, True)
        if rank == 0:
            torch.save({"original": original, "restored": restored}, f"{path}.resume")
        dist.barrier()
    finally:
        dist.destroy_process_group()


class UnitSelectionTests(unittest.TestCase):
    """Mirrors torch 2.6's one-dtype-per-unit rule, which newer torch relaxed."""

    def test_trainable_modules_get_own_units(self):
        model = build()
        units = trainable_units(model)
        self.assertEqual(set(map(id, units)),
                         {id(m) for m in model.moes} | {id(model.alignment["video"]), id(model.synergy)})
        check_uniform_units(model, units + qwen_blocks(model))
        with self.assertRaises(ValueError):  # the earlier layout: MoE inside BF16 layer units
            check_uniform_units(model, qwen_blocks(model))

    def test_stage_units(self):
        from test_core import ToyBackbone
        model = PolyV(ToyBackbone(), PolyVConfig(moe_layers=()))
        model.backbone.to(torch.bfloat16)
        model.set_stage("stage1_2", ffn_layers=[1])
        keep_trainable_fp32(model)
        layers = model.backbone.model.language_model.layers
        self.assertEqual([id(u) for u in trainable_units(model)], [id(layers[1].mlp)])
        model.set_stage("stage1_1")
        self.assertEqual([id(u) for u in trainable_units(model)], [id(model.backbone.model.visual.merger)])


@unittest.skipUnless(AVAILABLE, "needs 2 GPUs (NCCL) or torch>=2.8 CPU FSDP2")
class FSDPTests(unittest.TestCase):
    def test_two_rank_router_then_experts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state")
            mp.spawn(worker, args=(2, path), nprocs=2, join=True)
            first = torch.load(f"{path}.1", weights_only=True)
            second = torch.load(f"{path}.0", weights_only=True)
            resume = torch.load(f"{path}.resume", weights_only=True)
        for key, value in resume["original"].items():
            torch.testing.assert_close(resume["restored"][key], value, rtol=0, atol=0, msg=key)
        expert_keys = [k for k in first["after"] if ".experts." in k]
        router_keys = [k for k in first["after"] if ".router." in k]
        self.assertTrue(expert_keys and router_keys)
        for key in expert_keys:
            self.assertEqual(first["after"][key].dtype, torch.float32)
            torch.testing.assert_close(first["after"][key], first["before"][key], rtol=0, atol=0)
        for key in router_keys:
            self.assertFalse(torch.equal(first["after"][key], first["before"][key]))
        self.assertTrue(any(not torch.equal(second["after"][k], second["before"][k]) for k in expert_keys))
        frozen = [k for k in second["after"] if ".self_attn." in k or "embedding" in k]
        for key in frozen:
            self.assertEqual(second["after"][key].dtype, torch.bfloat16)
            torch.testing.assert_close(second["after"][key], first["before"][key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
