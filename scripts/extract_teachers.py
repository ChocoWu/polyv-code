"""Extract frozen-teacher features for Stage 2-1 manifests (offline, before training).

  python scripts/extract_teachers.py --head video    --manifests data/manifests/s2_1_sharegpt4video.jsonl
  python scripts/extract_teachers.py --head geometry --manifests data/manifests/s2_1_scan2cap.jsonl --scenes '{...}'
  python scripts/extract_teachers.py --head video --stats      # after all shards finish
Parallel GPUs: give each job --shard i --num-shards n. Reruns skip existing features.
Output: <teacher-cache>/<head>/<xx>/<key>.pt (Tensor[D]), meta.json, stats.pt.
Each distinct teacher input is computed once even when many records share it.
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import torch

from polyv.data.dataset import MediaStore, teacher_path
from polyv.data.media import _atomic_write, cache_key


def unique_inputs(manifests, head):
    """Teacher inputs for head, deduplicated by cache key, in a stable order."""
    seen = {}
    for manifest in manifests:
        with open(manifest) as handle:
            for line in handle:
                item = json.loads(line).get("teacher", {}).get(head)
                if item:
                    seen.setdefault(cache_key(item["ref"], item["decode"]), item)
    return [seen[key] for key in sorted(seen)]


def load_input(store, item):
    if item["type"] == "video":
        return store.video(item)[0]
    if item["type"] == "views":
        return store.views(item)[0]
    raise ValueError(f"Unsupported teacher input {item['type']}")


def check_meta(directory, meta):
    path = directory / "meta.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if {k: v for k, v in existing.items() if k != "created"} != meta:
            raise ValueError(f"{path} describes different features:\n{existing}\nvs\n{meta}")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, json.dumps({**meta, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                                       indent=2).encode())


def extract(items, head, teacher, load, root, log=print):
    """Compute and save missing features; returns (done, skipped, failed)."""
    done = skipped = failed = 0
    started = time.time()
    for index, item in enumerate(items, 1):
        path = teacher_path(root, head, item)
        if path.exists():
            skipped += 1
            continue
        try:
            feature = teacher(load(item))
            if feature.shape != (teacher.dim,) or not torch.isfinite(feature).all():
                raise ValueError(f"bad feature {tuple(feature.shape)}")
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            failed += 1
            log(f"FAILED {item['ref']}: {type(error).__name__}: {error}")
            continue
        buffer = io.BytesIO()
        torch.save(feature.clone(), buffer)
        _atomic_write(path, buffer.getvalue())
        done += 1
        if index % 100 == 0:
            log(f"{index}/{len(items)}: {done} new, {skipped} cached, {failed} failed, "
                f"{done / (time.time() - started):.2f}/s")
    return done, skipped, failed


def write_stats(directory, log=print):
    """Per-dimension mean/std over all cached features of a head (z-scored at training)."""
    files = [p for p in directory.glob("*/*.pt")]
    if not files:
        raise ValueError(f"No features under {directory}")
    values = torch.stack([torch.load(p, weights_only=True) for p in files]).double()
    stats = {"mean": values.mean(0).float(), "std": values.std(0).clamp_min(1e-6).float(), "count": len(files)}
    torch.save(stats, directory / "stats.pt")
    log(f"stats over {len(files)} features: mean |x| {values.abs().mean():.4f}, "
        f"median std {stats['std'].median():.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", required=True, choices=["video", "geometry"])
    parser.add_argument("--manifests", nargs="+")
    parser.add_argument("--teacher-cache", default=os.environ.get("POLYV_TEACHERS", "data/cache/teachers"))
    parser.add_argument("--cache-dir", default=os.environ.get("POLYV_CACHE", "data/cache/media"))
    parser.add_argument("--scenes", help="JSON scene readers, required for geometry")
    parser.add_argument("--model", help="Teacher checkpoint (default per head, see polyv/teachers.py)")
    parser.add_argument("--revision", help="Checkpoint revision to pin")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--stats", action="store_true", help="Only compute stats.pt from cached features")
    args = parser.parse_args()
    directory = Path(args.teacher_cache) / args.head

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)

    if args.stats:
        write_stats(directory, log)
        return
    if not args.manifests:
        parser.error("--manifests is required")
    from polyv.teachers import TEACHERS
    cls, default = TEACHERS[args.head]
    teacher = cls(args.model or default, revision=args.revision)
    check_meta(directory, teacher.meta)
    items = unique_inputs(args.manifests, args.head)[args.shard::args.num_shards]
    log(f"{len(items)} distinct {args.head} inputs in shard {args.shard}/{args.num_shards}; dim {teacher.dim}")
    store = MediaStore(args.cache_dir, json.loads(args.scenes) if args.scenes else None)
    done, skipped, failed = extract(items, args.head, teacher, lambda item: load_input(store, item),
                                    Path(args.teacher_cache), log)
    log(f"finished: {done} new, {skipped} cached, {failed} failed")
    if failed:
        log("failed inputs stay masked (no MSE) during training; rerun to retry")


if __name__ == "__main__":
    main()
