"""Build a few batches from manifests and print what the model will see.

  python scripts/check_data.py --manifests data/manifests/s1_2_image.jsonl --processor models/initialized
Checks tokens, grids, supervised text, geometry and fetch/decode time per sample.
"""
import argparse
import json
import os
import re
import time

from polyv.data.dataset import PolyVDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--processor", required=True, help="Processor dir (init_processor.py output)")
    parser.add_argument("--cache-dir", default=os.environ.get("POLYV_CACHE", "data/cache/media"))
    parser.add_argument("--scenes", help='JSON, e.g. {"scannet": {"layout": "embodiedscan_scannet", "root": "..."}}')
    parser.add_argument("--num", type=int, default=5)
    parser.add_argument("--start", type=int, default=0, help="First record index (manifests are concatenated)")
    parser.add_argument("--synergy-tokens", type=int, default=0)
    parser.add_argument("--synergy-token-id", type=int, default=-1)
    parser.add_argument("--max-tokens", type=int, default=16384)
    args = parser.parse_args()
    dataset = PolyVDataset(args.manifests, args.processor, args.cache_dir,
                           scenes=json.loads(args.scenes) if args.scenes else None,
                           synergy_tokens=args.synergy_tokens, synergy_token_id=args.synergy_token_id,
                           max_tokens=args.max_tokens)
    tokenizer = dataset.processor.tokenizer
    print(f"{len(dataset)} records")
    for index in range(args.start, min(args.start + args.num, len(dataset))):
        started = time.time()
        batch = dataset[index]
        seconds = time.time() - started
        labels = batch["labels"][0]
        supervised = labels[labels != -100]
        report = {"index": index, "id": dataset.records[index]["id"], "seconds": round(seconds, 2),
                  "tokens": batch["input_ids"].shape[1], "supervised_tokens": int(supervised.numel()),
                  "grids": {k: batch[k].tolist()[:3] for k in ("image_grid_thw", "video_grid_thw") if k in batch}}
        if "geometry" in batch:
            geometry = batch["geometry"]
            report["geometry"] = {"tokens": int(geometry["xyz"].shape[0]), "valid": int(geometry["valid"].sum()),
                                  "xyz_min": geometry["xyz"][geometry["valid"]].min(0).values.tolist(),
                                  "xyz_max": geometry["xyz"][geometry["valid"]].max(0).values.tolist()}
        print(json.dumps(report))
        ids = batch["input_ids"][0]
        boundary = int((labels != -100).nonzero()[0])
        # Collapse runs of visual pad tokens so the text around them stays readable.
        text = tokenizer.decode(ids[:boundary])
        for pad in ("<|image_pad|>", "<|video_pad|>"):
            text = re.sub(f"(?:{re.escape(pad)})+", lambda m: f"{pad}x{m.group(0).count(pad)}", text)
        print("  prompt  :", text[-400:].replace("\n", "\\n"))
        print("  target  :", tokenizer.decode(supervised[:80]).replace("\n", "\\n"))


if __name__ == "__main__":
    main()
