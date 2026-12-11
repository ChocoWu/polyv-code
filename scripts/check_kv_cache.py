"""Is KV-cache decoding a bug or BF16 numerics? Compare cached and recomputed logits step by step.

  python scripts/check_kv_cache.py --config configs/smoke/s2_2.json [--checkpoint outputs/smoke/s2_2/epoch-1.pt] \
      --manifests data/manifests/a.jsonl ... --limit 2 --dtype bfloat16|float32

For each record: greedy generate with KV cache (scores of every step kept), then ONE forward
without cache over prompt + generated tokens (teacher forcing) gives the recomputed logits of
the same steps. Per record it reports
  prefill_max_diff  step-0 logits difference (both paths run the same full-prompt forward),
  max_diff          largest logit difference over all steps,
  flips             steps whose argmax differs, with the recomputed top-1/top-2 margin there.
A bug shows as large differences already at prefill or flips with wide margins; numerics as
small differences and flips only where the top two logits are nearly tied, and as no flips
(or far smaller differences) in float32.
"""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from polyv.checkpoint import load_checkpoint
from polyv.data.dataset import PolyVDataset
from polyv.model import PolyV, PolyVConfig


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from transformers import Qwen2_5_VLForConditionalGeneration
    cfg = json.loads(Path(args.config).read_text())
    dtype = getattr(torch, args.dtype)
    model_cfg, stage = dict(cfg["model"]), None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model_cfg, stage = checkpoint["config"], checkpoint.get("metadata", {}).get("stage")
        del checkpoint
    else:
        model_cfg["moe_layers"] = []
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(cfg["backbone"], dtype=dtype,
                                                                  attn_implementation="sdpa")
    model = PolyV(backbone, PolyVConfig(**model_cfg))
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, cfg["backbone"])
    model.to(device=args.device, dtype=dtype).eval()
    synergy = model_cfg["num_synergy_tokens"] if stage in ("stage2_1", "stage2_2") else 0
    data = cfg["data"]
    dataset = PolyVDataset(args.manifests, cfg["backbone"], data["cache_dir"], scenes=data.get("scenes"),
                           synergy_tokens=synergy, synergy_token_id=model_cfg["synergy_token_id"],
                           max_tokens=data.get("max_tokens", 16384), max_records=args.limit)
    def autocast():  # a fresh context manager per use
        return torch.autocast("cuda", dtype=torch.bfloat16) if dtype == torch.bfloat16 else nullcontext()
    with torch.no_grad():
        for index, record in enumerate(dataset.records):
            batch, _ = dataset.prompt(index)
            batch = move(batch, args.device)
            if dtype == torch.float32:
                batch = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                         for k, v in batch.items()}
            prompt = batch["input_ids"].shape[1]
            with autocast():
                out = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
                                     temperature=None, top_p=None, top_k=None,
                                     output_logits=True, return_dict_in_generate=True)
            generated = out.sequences[0, prompt:]
            cached = torch.stack([s[0].float() for s in out.logits])  # [steps, vocab]
            steps = len(generated)
            full = dict(batch)
            full["input_ids"] = torch.cat((batch["input_ids"], generated[None, :-1]), 1)
            full["attention_mask"] = torch.ones_like(full["input_ids"])
            with autocast():
                recomputed = model(**full, logits_to_keep=steps)["outputs"].logits[0].float()
            diff = (cached - recomputed).abs().max(-1).values
            top = recomputed.topk(2, -1)
            margin = top.values[:, 0] - top.values[:, 1]
            flips = (cached.argmax(-1) != recomputed.argmax(-1)).nonzero().flatten().tolist()
            print(json.dumps({
                "id": record["id"], "dtype": args.dtype, "prompt_tokens": prompt, "steps": steps,
                "prefill_max_diff": round(float(diff[0]), 5), "max_diff": round(float(diff.max()), 5),
                "median_diff": round(float(diff.median()), 5),
                "logit_scale": round(float(recomputed.abs().max()), 2),
                "flips": [{"step": s, "margin": round(float(margin[s]), 5), "diff": round(float(diff[s]), 5)}
                          for s in flips[:5]],
                "min_margin": round(float(margin.min()), 5)}), flush=True)


if __name__ == "__main__":
    main()
