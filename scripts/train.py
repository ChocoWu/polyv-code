"""PolyV trainer for all four stages.

Default (FSDP2 on every visible GPU):  bash scripts/train.sh CONFIG [--resume]
which runs          torchrun --standalone --nproc_per_node=<GPUs> scripts/train.py --config CONFIG
Single GPU:         python scripts/train.py --config CONFIG [--resume]
Trainable tensors are FP32, compute is BF16. cfg["global_batch"] keeps the samples per optimizer
step fixed for any GPU count.

Outputs in cfg["output"]:
  epoch-<n>.pt   partial checkpoint (trained/new/carried tensors over cfg["backbone"])
  snapshot-<step>/ + latest   trainable weights and optimizer state every
                 cfg["snapshot_every_steps"] steps and at each epoch end (only the newest kept);
                 --resume continues from it with the same config and GPU count.
"""
import argparse
import json
import math
import os
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

from polyv.checkpoint import load_checkpoint, partial_keys, save_checkpoint
from polyv.data.dataset import PolyVDataset, first
from polyv.debug import NonfiniteWatch
from polyv.model import PolyV, PolyVConfig
from polyv.training import (check_visible_gpus, clip_and_check, clip_groups, full_state_dict, group_grad_norms,
                            keep_trainable_fp32, load_snapshot, qwen_blocks, save_snapshot, shard)


def build_dataset(cfg, stage):
    """cfg["data"]: manifests, cache_dir, optional scenes/num_workers/max_tokens/teacher_cache/max_records."""
    data, model = cfg["data"], cfg["model"]
    synergy = model["num_synergy_tokens"] if stage.startswith("stage2") else 0
    if synergy and model["synergy_token_id"] < 0:
        raise ValueError("Stage 2 needs model.synergy_token_id (printed by init_processor.py)")
    teacher_dims = {"video": model["video_dim"], "geometry": model["geometry_dim"]} if stage == "stage2_1" else {}
    if teacher_dims and not data.get("teacher_cache"):
        raise ValueError("stage2_1 needs data.teacher_cache with extracted teacher features")
    return PolyVDataset(data["manifests"], cfg["backbone"], data["cache_dir"], scenes=data.get("scenes"),
                        synergy_tokens=synergy, synergy_token_id=model["synergy_token_id"],
                        max_tokens=data.get("max_tokens", 16384), teacher_cache=data.get("teacher_cache"),
                        teacher_dims=teacher_dims, max_records=data.get("max_records"))


def gradient_accumulation(cfg, world):
    """Micro-batches per optimizer step on each rank (one sample per micro-batch).

    cfg["global_batch"] fixes the samples per optimizer step independently of the GPU count
    (accumulation = global_batch / world); the older cfg["gradient_accumulation"] fixes the
    per-rank accumulation instead, so the global batch grows with the GPU count.
    """
    if "global_batch" in cfg:
        if "gradient_accumulation" in cfg:
            raise ValueError("Set either global_batch or gradient_accumulation, not both")
        global_batch = cfg["global_batch"]
        if global_batch < world or global_batch % world:
            raise ValueError(f"global_batch {global_batch} must be a positive multiple of the "
                             f"number of GPUs ({world})")
        return global_batch // world
    return cfg.get("gradient_accumulation", 1)


def build_model(cfg, distributed, world, device):
    """Backbone + PolyV for cfg["stage"]: freezing, FP32 trainables, initial checkpoint,
    gradient checkpointing and FSDP2 sharding. Returns (model, backbone, carried keys)."""
    from transformers import Qwen2_5_VLForConditionalGeneration, set_seed
    # Same seed on every rank: identical router/head initialization and data order.
    set_seed(cfg.get("seed", 42))
    bf16 = cfg.get("bf16", True)
    if distributed and not bf16:
        raise ValueError("FSDP path uses BF16 compute; set bf16=true")
    dtype = torch.bfloat16 if bf16 else torch.float32
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg["backbone"], dtype=dtype, attn_implementation="sdpa")
    model = PolyV(backbone, PolyVConfig(**cfg["model"]))
    stage = cfg["stage"]
    # Experts stay trainable throughout stage2_1; the router-only phase drops their
    # gradients instead, so FSDP never sees requires_grad change after sharding.
    model.set_stage(stage, ffn_layers=cfg.get("trainable_ffn_layers"))
    keep_trainable_fp32(model)
    carried = set()
    if cfg.get("initial_checkpoint"):
        # After the FP32 cast, so FP32 tensors from the previous stage are not rounded.
        carried = load_checkpoint(model, cfg["initial_checkpoint"], cfg["backbone"])["_keys"]
    elif stage != "stage1_1" and not cfg.get("allow_no_initial_checkpoint"):
        raise ValueError(f"{stage} must start from the previous stage (initial_checkpoint); "
                         "set allow_no_initial_checkpoint for engineering smoke runs")
    if cfg.get("gradient_checkpointing", True):
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if distributed:
        from torch.distributed.device_mesh import init_device_mesh
        model.sync_visual_calls = True  # equal vision all-gathers on every rank
        shard(model, init_device_mesh("cuda", (world,)), qwen_blocks(model))
    else:
        model.to(device)
    return model, backbone, carried


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="Continue from <output>/latest snapshot")
    parser.add_argument("--stop-after-steps", type=int, default=0,
                        help="Test aid: exit after this optimizer step (just after a snapshot) to check --resume")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    world = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        check_visible_gpus(local_rank, world)
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        device = torch.device("cuda", local_rank)
    else:
        rank = 0
        device = torch.device(cfg.get("device", "cuda"))
    main_process = rank == 0
    output = Path(cfg["output"])
    if args.resume:
        if not (output/"latest").exists():
            raise FileNotFoundError(f"--resume: no {output/'latest'}")
        previous = json.loads((output/"config.json").read_text())
        changed = sorted(k for k in cfg if previous.get(k) != cfg[k])
        if changed or previous["world_size"] != world:
            raise ValueError(f"--resume needs the same config and GPU count; differs in {changed}, "
                             f"world {previous['world_size']} vs {world}")
    elif output.exists():
        raise FileExistsError(f"{output} exists; use --resume or a new output")
    model, backbone, carried = build_model(cfg, distributed, world, device)
    stage = cfg["stage"]
    ffn_layers = cfg.get("trainable_ffn_layers")
    save_keys = partial_keys(model, carried)  # names are unchanged by FSDP2
    bf16 = cfg.get("bf16", True)

    router_steps = cfg.get("router_only_steps", 0)
    if stage == "stage2_1" and (router_steps <= 0 or not model.alignment):
        raise ValueError("Coarse stage requires explicit router_only_steps > 0 and teacher heads")
    accumulation = gradient_accumulation(cfg, world)
    if accumulation < 1 or cfg["epochs"] < 1:
        raise ValueError("epochs and gradient_accumulation must be positive")
    dataset = build_dataset(cfg, stage)
    count = len(dataset)
    data = cfg["data"]

    def batches(indices):
        # Media are fetched/decoded in worker processes; one sample per step per rank.
        # Workers are not forked from this process: a forked child inherits CUDA tensors, and
        # when its garbage collector frees one it calls into CUDA and aborts ("CUDA error:
        # initialization error", seen ~200 steps into a Stage 2-1 run).
        workers = data.get("num_workers", 4)
        return iter(torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, indices), batch_size=1, collate_fn=first,
            num_workers=workers, prefetch_factor=data.get("prefetch_factor", 2) if workers else None,
            multiprocessing_context=data.get("worker_start", "forkserver") if workers else None,
            pin_memory=True))

    # Every rank must run the same number of steps, or FSDP collectives deadlock.
    per_rank = count // world
    if per_rank == 0:
        raise ValueError("Fewer batches than ranks")
    steps_per_epoch = math.ceil(per_rank/accumulation)
    total_steps = steps_per_epoch * cfg["epochs"]
    if stage == "stage2_1" and router_steps >= total_steps:
        raise ValueError("router_only_steps must leave steps for expert training")
    trainable = [p for p in model.parameters() if p.requires_grad]
    experts = [p for moe in model.moes for p in moe.experts.parameters() if p.requires_grad]
    # Per-group gradient norms in the log show which module drives clipping.
    named = {"router": [p for moe in model.moes for p in moe.router.parameters() if p.requires_grad],
             "experts": experts, "alignment": [p for p in model.alignment.parameters() if p.requires_grad],
             "synergy": [p for p in (model.synergy.parameters() if model.synergy else []) if p.requires_grad]}
    known = {id(p) for group in named.values() for p in group}
    named["other"] = [p for p in trainable if id(p) not in known]  # Stage 1: merger / FFN
    named = {k: v for k, v in named.items() if v}
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    warmup = max(1, math.ceil(total_steps*cfg["warmup_ratio"]))

    def scale(step):
        if step < warmup:
            return (step+1)/warmup
        if cfg["scheduler"] == "constant":
            return 1.0
        if cfg["scheduler"] != "cosine":
            raise ValueError("Unknown scheduler")
        return 0.5*(1+math.cos(math.pi*(step-warmup)/max(1, total_steps-warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    step, start_epoch, start_position = 0, 0, 0
    if args.resume:
        resume_from = output/(output/"latest").read_text().strip()
        state = json.loads((resume_from/"trainer.json").read_text())
        load_snapshot(resume_from, model, optimizer)
        scheduler.load_state_dict(state["scheduler"])
        step, start_epoch, start_position = state["step"], state["epoch"], state["position"]
        if start_position >= per_rank:
            start_epoch, start_position = start_epoch + 1, 0
        if main_process:
            print(json.dumps({"resumed": str(resume_from), "step": step, "epoch": start_epoch,
                              "position": start_position}), flush=True)
    elif main_process:
        output.mkdir(parents=True)
        run = {**cfg, "world_size": world, "batches": count, "batches_per_rank": per_rank,
               "dropped_batches_per_epoch": count - per_rank*world,
               "global_batch": world*accumulation, "total_steps": total_steps,
               "trainable_parameters": sum(p.numel() for p in trainable),
               "saved_tensors": len(save_keys)}
        (output/"config.json").write_text(json.dumps(run, indent=2))
        print(json.dumps(run), flush=True)
    snapshot_every = cfg.get("snapshot_every_steps", 0)

    def snapshot(epoch, position):
        """Collective. Not during the router-only phase: experts have no optimizer state yet."""
        if stage == "stage2_1" and step <= router_steps:
            return
        path = output/f"snapshot-{step}"
        save_snapshot(path, model, optimizer)
        if main_process:
            (path/"trainer.json").write_text(json.dumps(
                {"step": step, "epoch": epoch, "position": position, "scheduler": scheduler.state_dict()}))
            latest = output/"latest"
            old = latest.read_text().strip() if latest.exists() else None
            (output/"latest.tmp").write_text(path.name)
            (output/"latest.tmp").replace(latest)
            if old and old != path.name:
                shutil.rmtree(output/old, ignore_errors=True)
        if distributed:
            dist.barrier()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    stopped = False
    watch = NonfiniteWatch(backbone) if os.environ.get("POLYV_DEBUG_NONFINITE") == "1" else None

    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        return value

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()

    with (output/"metrics.jsonl").open("a" if args.resume else "w") if main_process else nullcontext() as log:
        for epoch in range(start_epoch, cfg["epochs"]):
            generator = torch.Generator().manual_seed(cfg.get("seed", 42) + epoch)
            order = torch.randperm(count, generator=generator).tolist()
            local = order[rank::world][:per_rank]
            begin = start_position if epoch == start_epoch else 0
            group_losses, group_tokens, step_started = {}, 0, time.time()
            for position, batch in enumerate(batches(local[begin:]), start=begin):
                batch = move(batch)
                sample_id = batch.pop("sample_id", "?")
                if watch:
                    watch.reset()
                if "labels" not in batch:
                    raise ValueError("Prepared training batch requires masked labels")
                if stage == "stage2_1":
                    # Every head must appear in every batch (mask unavailable targets) so
                    # ranks produce the same gradient set and loss keys.
                    missing = set(model.alignment) - set(batch.get("teacher_targets") or {})
                    if missing:
                        raise ValueError(f"Coarse batch lacks teacher targets {sorted(missing)}; "
                                         "provide them with a False mask instead")
                else:
                    batch.pop("teacher_targets", None)
                    batch.pop("teacher_masks", None)
                if stage == "stage1_1" and "pixel_values" not in batch and "pixel_values_videos" not in batch:
                    raise ValueError("Projector stage requires visual input in every batch")
                labels = batch["labels"]
                if not (labels[:, 1:] != -100).any() and cfg["ce_weight"] != 0:
                    raise ValueError("No supervised answer tokens")
                with autocast():
                    result = model(**batch, ce_weight=cfg["ce_weight"], balance_weight=cfg["balance_weight"])
                if not torch.isfinite(result["loss"]):
                    losses = {k: float(v) for k, v in result["losses"].items()}
                    raise FloatingPointError(
                        f"Nonfinite loss at rank {rank} step {step} position {position}, sample {sample_id}, "
                        f"{batch['input_ids'].shape[1]} tokens, geometry {'geometry' in batch}, losses {losses}"
                        + (f"; first non-finite module: {watch.first}" if watch else
                           "; rerun with POLYV_DEBUG_NONFINITE=1 to locate the module"))
                group_start = position//accumulation*accumulation
                group_size = min(accumulation, per_rank-group_start)
                (result["loss"]/group_size).backward()
                # Log the mean over the accumulation group, not just its last sample.
                for name, value in result["losses"].items():
                    group_losses[name] = group_losses.get(name, 0.0) + value.detach().float() / group_size
                group_tokens += batch["input_ids"].shape[1]
                if (position+1) % accumulation == 0 or position+1 == per_rank:
                    router_only = stage == "stage2_1" and step < router_steps
                    if router_only:
                        for parameter in experts:
                            parameter.grad = None  # AdamW skips: no update, no state
                    if cfg.get("clip_per_group", True) and len(named) > 1:
                        norm, norms = clip_groups(named, cfg.get("max_grad_norm", 1.0))
                    else:
                        norms = group_grad_norms(named) if len(named) > 1 else {}
                        norm = clip_and_check(trainable, cfg.get("max_grad_norm", 1.0))
                    lr = scheduler.get_last_lr()[0]  # the rate this step uses
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    names = list(group_losses)
                    values = torch.stack([group_losses[k] for k in names])
                    if distributed:
                        dist.all_reduce(values, op=dist.ReduceOp.AVG)
                    if main_process:
                        loads = [m.stats["fraction"] for m in model.moes if m.stats.get("fraction") is not None]
                        balance_stats = ({"expert_load_max": round(float(torch.stack(loads).max()), 4),
                                          "expert_load_min": round(float(torch.stack(loads).min()), 4)}
                                         if loads else {})  # rank 0, last micro-batch; uniform = 1/experts
                        record = {"step": step, "epoch": epoch, "lr": lr, "grad_norm": norm, **balance_stats,
                                  **{f"grad_norm_{k}": round(v, 4) for k, v in norms.items()},
                                  "router_only": router_only, **dict(zip(names, values.tolist())),
                                  "tokens": group_tokens, "seconds": round(time.time()-step_started, 2),
                                  "peak_memory_gib": round(torch.cuda.max_memory_allocated()/2**30, 1)
                                  if torch.cuda.is_available() else 0.0}
                        print(json.dumps(record), flush=True)
                        log.write(json.dumps(record)+"\n")
                        log.flush()
                    group_losses, group_tokens, step_started = {}, 0, time.time()
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    if snapshot_every and step % snapshot_every == 0 and position+1 < per_rank:
                        snapshot(epoch, position+1)
                    if args.stop_after_steps and step >= args.stop_after_steps:
                        stopped = True
                        break
            if stopped:
                if main_process:
                    print(json.dumps({"stopped_after_step": step}), flush=True)
                break
            state = full_state_dict(model, distributed)
            if main_process:
                save_checkpoint(model, output/f"epoch-{epoch+1}.pt", state, save_keys, cfg["backbone"],
                                stage=stage, step=step, epoch=epoch+1, trainable_ffn_layers=ffn_layers,
                                world_size=world, initial_checkpoint=cfg.get("initial_checkpoint"))
            del state
            if distributed:
                dist.barrier()
            if snapshot_every:
                snapshot(epoch, per_rank)  # after epoch-<n>.pt, so resuming past it is safe
    if not stopped and main_process and not cfg.get("keep_final_snapshot", False):
        # Training is complete: the snapshot (FP32 weights + 2 Adam states, ~70 GB in Stage 2)
        # can no longer be resumed into anything, so free it. epoch-<n>.pt stays.
        latest = output/"latest"
        if latest.exists():
            shutil.rmtree(output/latest.read_text().strip(), ignore_errors=True)
            latest.unlink()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
