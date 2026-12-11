"""Locate the first non-finite activation for the samples a training run sees first.

  python scripts/debug_nonfinite.py --config configs/smoke/s2_2.json --world 4 --ranks 2 3 --per-rank 2

Reproduces train.py's data order (seed + epoch 0 permutation, rank striding), runs
forward passes without gradients on one GPU, and reports per sample the losses and the
first module (vision tower, decoder layer, MoE layer, router) whose output is non-finite.
"""
import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--world", type=int, default=4)
    parser.add_argument("--ranks", type=int, nargs="+", default=[0])
    parser.add_argument("--per-rank", type=int, default=2)
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from train import build_dataset
    from transformers import Qwen2_5_VLForConditionalGeneration, set_seed
    from polyv.checkpoint import load_checkpoint
    from polyv.model import PolyV, PolyVConfig

    cfg = json.loads(Path(args.config).read_text())
    set_seed(cfg.get("seed", 42))
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg["backbone"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PolyV(backbone, PolyVConfig(**cfg["model"]))
    model.set_stage(cfg["stage"], ffn_layers=cfg.get("trainable_ffn_layers"))
    if cfg.get("initial_checkpoint"):
        load_checkpoint(model, cfg["initial_checkpoint"], cfg["backbone"])
    # All BF16, as FSDP gathers parameters for the forward (FP32 experts would not fit 1 GPU).
    model.to(torch.bfloat16).cuda().train()

    first_bad = []

    def watch(name):
        def hook(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            if isinstance(value, torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():
                if not first_bad:
                    finite = value[torch.isfinite(value)]
                    first_bad.append(f"{name}: {(~torch.isfinite(value)).sum().item()} non-finite of "
                                     f"{value.numel()}, finite max |x| "
                                     f"{finite.abs().max().item() if finite.numel() else float('nan'):.3e}")
        return hook

    inner = backbone.model
    handles = [inner.visual.register_forward_hook(watch("visual"))]
    for i, layer in enumerate(inner.language_model.layers):
        handles.append(layer.self_attn.register_forward_hook(watch(f"layers.{i}.self_attn")))
        handles.append(layer.mlp.register_forward_hook(watch(f"layers.{i}.mlp")))
        handles.append(layer.register_forward_hook(watch(f"layers.{i}")))
        if hasattr(layer.mlp, "router"):
            handles.append(layer.mlp.router.register_forward_hook(watch(f"layers.{i}.mlp.router")))
            for e, expert in enumerate(layer.mlp.experts):
                handles.append(expert.register_forward_hook(watch(f"layers.{i}.mlp.experts.{e}")))

    dataset = build_dataset(cfg, cfg["stage"])
    count = len(dataset)
    per_rank = count // args.world
    order = torch.randperm(count, generator=torch.Generator().manual_seed(cfg.get("seed", 42))).tolist()
    for rank in args.ranks:
        for position, index in enumerate(order[rank::args.world][:per_rank][:args.per_rank]):
            record = dataset.records[index]
            batch = dataset[index]
            batch.pop("sample_id", None)
            batch.pop("teacher_targets", None)
            batch.pop("teacher_masks", None)
            batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else
                         {a: b.cuda() for a, b in v.items()} if isinstance(v, dict) else v)
                     for k, v in batch.items()}
            first_bad.clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(**batch, ce_weight=cfg["ce_weight"], balance_weight=cfg["balance_weight"])
            print(json.dumps({
                "rank": rank, "position": position, "index": index, "id": record["id"],
                "source": record.get("source"), "media": [m["type"] for m in record["media"]],
                "tokens": batch["input_ids"].shape[1], "geometry": "geometry" in batch,
                "losses": {k: float(v) for k, v in result["losses"].items()},
                "first_nonfinite": first_bad[0] if first_bad else None}), flush=True)
    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    main()
