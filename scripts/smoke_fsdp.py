"""FSDP2/NCCL smoke test with a real Transformers tiny random Qwen; no pretrained weights.

torchrun --standalone --nproc_per_node=4 scripts/smoke_fsdp.py
Exercises train.py's path: FP32 trainable / BF16 frozen, gradient checkpointing,
per-rank different inputs, router-only gradient dropping, then experts, full state gather.
"""
import os

import torch
import torch.distributed as dist
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from polyv.model import PolyV, PolyVConfig
from polyv.training import check_visible_gpus, clip_and_check, full_state_dict, keep_trainable_fp32, qwen_blocks, shard


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    check_visible_gpus(local_rank, int(os.environ["WORLD_SIZE"]))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)  # same initialization on every rank
    config = Qwen2_5_VLConfig(
        text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
                     "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                     "rope_scaling": {"type": "default", "mrope_section": [1, 1, 2]}},
        vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 64,
                       "num_heads": 4, "out_hidden_size": 32, "fullatt_block_indexes": [0],
                       "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2},
        image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63)
    config._attn_implementation = "sdpa"
    backbone = Qwen2_5_VLForConditionalGeneration(config).to(torch.bfloat16)
    model = PolyV(backbone, PolyVConfig(moe_layers=(0, 1), synergy_token_id=59, num_synergy_tokens=2,
                                        video_dim=5, geometry_dim=7))
    model.set_stage("stage2_1")
    keep_trainable_fp32(model)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    from torch.distributed.device_mesh import init_device_mesh
    shard(model, init_device_mesh("cuda", (world,)), qwen_blocks(model))
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    experts = [p for m in model.moes for p in m.experts.parameters()]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    device = torch.device("cuda", local_rank)
    generator = torch.Generator().manual_seed(rank)  # different tokens per rank
    before = full_state_dict(model, True)
    for step, router_only in enumerate((True, False)):
        text = torch.randint(1, 58, (3,), generator=generator).tolist()
        ids = torch.tensor([[1, 62, 60, 60, 60, 60, 63, *text, 59, 59, 4, 2]], device=device)
        labels = ids.clone()
        labels[:, :-2] = -100
        # Rank-dependent teacher masks: heads are always present, possibly fully masked.
        masks = {"video": torch.tensor([rank % 2 == 0], device=device),
                 "geometry": torch.tensor([True], device=device)}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                           pixel_values=torch.randn(16, 3*2*14*14, generator=generator).to(device),
                           image_grid_thw=torch.tensor([[1, 4, 4]], device=device),
                           geometry={"xyz": torch.randn(4, 3, generator=generator).to(device),
                                     "valid": torch.ones(4, dtype=torch.bool, device=device)},
                           teacher_targets={"video": torch.randn(1, 5, generator=generator).to(device),
                                            "geometry": torch.randn(1, 7, generator=generator).to(device)},
                           teacher_masks=masks)
        assert torch.isfinite(result["loss"])
        result["loss"].backward()
        if router_only:
            for p in experts:
                p.grad = None
        norm = clip_and_check(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        after = full_state_dict(model, True)
        if rank == 0:
            changed = lambda part: any(not torch.equal(after[k], before[k]) for k in after if part in k)
            assert changed(".router."), "router did not update"
            assert changed(".experts.") != router_only, "expert update does not match phase"
            assert all(after[k].dtype == torch.float32 for k in after if ".experts." in k)
            print(f"step {step+1} router_only={router_only} grad_norm={norm:.4f} OK", flush=True)
        before = after
    dist.barrier()
    if rank == 0:
        print(f"FSDP2 smoke OK on {world} ranks")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
