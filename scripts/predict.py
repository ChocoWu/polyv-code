"""Teacher-free greedy generation over manifest records (same preprocessing as training).

  python scripts/predict.py --config configs/stage2_2.json --checkpoint outputs/stage2_2/epoch-1.pt \
      --manifests data/manifests/eval_x.jsonl --output outputs/pred/x.jsonl
  python scripts/predict.py --config configs/stage1_1.json --manifests ... --output ...   # backbone baseline

--config supplies backbone, model, cache and scene settings (its stage is not used). The
final assistant turn of each record is the reference answer. Synergy tokens are appended
to the prompt only for Stage 2 checkpoints, matching their training. --compare N reruns
the first N records without KV cache (prefix recomputation) and reports any mismatch.
Failures are written as records with an "error" field, so coverage stays visible.
"""
import argparse
import json
import time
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


def greedy_recompute(model, batch, max_new_tokens, eos):
    """Reference decoding without KV cache: one full forward per token."""
    batch = dict(batch)
    generated = []
    for _ in range(max_new_tokens):
        token = model(**batch, logits_to_keep=1)["outputs"].logits[:, -1].argmax(-1, keepdim=True)
        generated.append(int(token))
        if int(token) in eos:
            break
        batch["input_ids"] = torch.cat((batch["input_ids"], token), 1)
        batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(token)), 1)
    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="PolyV checkpoint; omit to evaluate the backbone")
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, help="First N records of each manifest")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--compare", type=int, default=0, help="Check KV-cache decoding on N records")
    args = parser.parse_args()
    from transformers import Qwen2_5_VLForConditionalGeneration
    cfg = json.loads(Path(args.config).read_text())
    model_cfg, stage = dict(cfg["model"]), None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model_cfg, stage = checkpoint["config"], checkpoint.get("metadata", {}).get("stage")
        del checkpoint
    else:
        model_cfg["moe_layers"] = []
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg["backbone"], dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PolyV(backbone, PolyVConfig(**model_cfg))
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, cfg["backbone"])
    model.to(args.device).eval()
    synergy = model_cfg["num_synergy_tokens"] if stage in ("stage2_1", "stage2_2") else 0
    data = cfg["data"]
    dataset = PolyVDataset(args.manifests, cfg["backbone"], data["cache_dir"], scenes=data.get("scenes"),
                           synergy_tokens=synergy, synergy_token_id=model_cfg["synergy_token_id"],
                           max_tokens=data.get("max_tokens", 16384), max_records=args.limit)
    tokenizer = dataset.processor.tokenizer
    eos = model.backbone.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    mismatches, failures = 0, 0
    with Path(args.output).open("x") as out, torch.no_grad():
        for index, record in enumerate(dataset.records):
            started = time.time()
            result = {"id": record["id"], "source": record.get("source"), "meta": record.get("meta")}
            try:
                batch, reference = dataset.prompt(index)
                batch = move(batch, args.device)
                prompt_length = batch["input_ids"].shape[1]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ids = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                                         num_beams=1, temperature=None, top_p=None, top_k=None)
                generated = ids[0, prompt_length:].tolist()
                result.update(reference=reference, prediction=tokenizer.decode(generated, skip_special_tokens=True),
                              prompt_tokens=prompt_length, new_tokens=len(generated))
                if index < args.compare:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        slow = greedy_recompute(model, batch, args.max_new_tokens, eos)
                    # BF16 rounding differs between the two paths, so greedy choices between nearly
                    # tied tokens can flip at any step; scripts/check_kv_cache.py tells this from a bug.
                    divergence = next((i for i, (a, b) in enumerate(zip(generated, slow)) if a != b),
                                      None if len(generated) == len(slow) else min(len(generated), len(slow)))
                    result["cache_first_divergence"] = divergence
                    mismatches += divergence is not None
            except Exception as error:  # recorded, counted, never silently dropped
                failures += 1
                result["error"] = f"{type(error).__name__}: {error}"
            result["seconds"] = round(time.time() - started, 2)
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
    print(json.dumps({"records": len(dataset.records), "failures": failures,
                      "compared": min(args.compare, len(dataset.records)), "cache_mismatches": mismatches}))
    if mismatches:
        print("KV-cache decoding differs from recomputation on some records. Under BF16 this is "
              "expected (near-tied logits flip); scripts/check_kv_cache.py "
              "compares logits and margins, and in float32 should show no flips")


if __name__ == "__main__":
    main()
