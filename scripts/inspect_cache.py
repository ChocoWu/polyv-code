"""Summarize the media/teacher caches, optionally mapping manifest records to cache files.

  python scripts/inspect_cache.py                                  # what is in the caches
  python scripts/inspect_cache.py --manifests data/manifests/s2_1_sharegpt4video.jsonl --show 2
Cache files are named by content hashes; --manifests resolves them back to records.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from polyv.data.dataset import teacher_path
from polyv.data.media import cache_key, cache_path


def size(paths):
    return sum(p.stat().st_size for p in paths) / 2**30


def summarize_media(root):
    files = [p for p in root.glob("[0-9a-f][0-9a-f]/*") if p.is_file()]
    kinds = defaultdict(list)
    for path in files:
        kinds[path.suffix].append(path)
    print(f"media cache {root}")
    labels = {".bin": "raw image bytes", ".npz": "decoded frame clips", ".part": "unfinished writes"}
    for suffix, paths in sorted(kinds.items()):
        print(f"  {suffix:5s} {len(paths):7d} files {size(paths):8.2f} GiB  {labels.get(suffix, '')}")
    clips = kinds.get(".npz", [])
    if clips:
        frames = Counter()
        for path in clips[:200]:
            with np.load(path) as archive:
                frames[sum(name.startswith("frame") for name in archive.files)] += 1
        print(f"  frames per clip (first {min(200, len(clips))}): {dict(sorted(frames.items()))}")
    indexes = list((root / "zipindex").glob("*.json.gz"))
    print(f"  zipindex: {len(indexes)} remote zip directories cached ({size(indexes):.3f} GiB)")
    if (root / "annotations").exists():
        print("  annotations/: legacy location (now data/annotations); safe to delete after rebuilding")


def summarize_teachers(root):
    print(f"teacher cache {root}")
    for head in sorted(p for p in root.iterdir() if p.is_dir()):
        features = list(head.glob("*/*.pt"))
        meta = json.loads((head / "meta.json").read_text()) if (head / "meta.json").exists() else {}
        print(f"  {head.name}: {len(features)} features, {size(features)*1024:.1f} MiB, "
              f"model {meta.get('model')}, dim {meta.get('dim')}")
        print(f"    definition: {meta.get('features')}")
        if (head / "stats.pt").exists():
            stats = torch.load(head / "stats.pt", weights_only=True)
            print(f"    stats.pt over {stats['count']} features (rerun --stats after adding more)")
        if features:
            sample = torch.load(features[0], weights_only=True)
            print(f"    e.g. {features[0].name}: shape {tuple(sample.shape)}, dtype {sample.dtype}, "
                  f"norm {sample.norm():.3f}")


def media_files(cache, item):
    ref, decode = item["ref"], item.get("decode", {})
    if ref["kind"] == "scene":
        return "local scene (not cached)", None
    if item["type"] == "image" and "frame_time" not in decode:
        return "raw image", cache_path(cache, cache_key(ref), ".bin")
    if "frame_time" in decode:
        return "keyframe", cache_path(cache, cache_key(ref, "frame", decode["frame_time"], decode["max_pixels"]), ".npz")
    return "clip", cache_path(cache, cache_key(ref, decode["num_frames"], decode["max_pixels"]), ".npz")


def map_manifests(manifests, cache, teachers, show):
    status = Counter()
    shown = 0
    for manifest in manifests:
        with open(manifest) as handle:
            for line in handle:
                record = json.loads(line)
                rows = []
                for item in record["media"]:
                    kind, path = media_files(cache, item)
                    ok = path is None or path.exists()
                    status[(record["source"], "media " + kind, ok)] += 1
                    rows.append((kind, path, ok))
                for head, item in record.get("teacher", {}).items():
                    path = teacher_path(teachers, head, item)
                    status[(record["source"], f"teacher {head}", path.exists())] += 1
                    rows.append((f"teacher {head}", path, path.exists()))
                if shown < show:
                    shown += 1
                    print(f"\n{record['id']}")
                    print(f"  user: {record['turns'][0]['text'][:100]!r}")
                    for kind, path, ok in rows:
                        print(f"  {kind:16s} {'cached ' if ok else 'MISSING'} {path or ''}")
    print("\nper source (cached / missing):")
    keys = sorted({(s, k) for s, k, _ in status})
    for source, kind in keys:
        print(f"  {source:15s} {kind:22s} {status[(source, kind, True)]:6d} / {status[(source, kind, False)]:6d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=os.environ.get("POLYV_CACHE", "data/cache/media"))
    parser.add_argument("--teacher-cache", default=os.environ.get("POLYV_TEACHERS", "data/cache/teachers"))
    parser.add_argument("--manifests", nargs="+")
    parser.add_argument("--show", type=int, default=3, help="Records to print with their cache files")
    args = parser.parse_args()
    cache, teachers = Path(args.cache_dir), Path(args.teacher_cache)
    if cache.exists():
        summarize_media(cache)
    if teachers.exists():
        summarize_teachers(teachers)
    if args.manifests:
        map_manifests(args.manifests, cache, teachers, args.show)


if __name__ == "__main__":
    main()
