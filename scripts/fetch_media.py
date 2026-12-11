"""Optional prefetch of zip-backed media into the local cache before training.

Training fetches missing zip media lazily, but videos (ShareGPT4Video clips are ~80 MB)
are better fetched once here: each remote file is downloaded once and decoded for every
use in the manifests (student keyframe and teacher clip). Safe to rerun; cached items
are skipped. tar-backed and scene media are not handled here.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from polyv.data.dataset import MediaStore
from polyv.data.media import cache_key, cache_path


def needed(cache_dir, item):
    ref, decode = item["ref"], item["decode"]
    if item["type"] == "image" and "frame_time" not in decode:
        return not cache_path(cache_dir, cache_key(ref), ".bin").exists()
    if "frame_time" in decode:
        key = cache_key(ref, "frame", decode["frame_time"], decode["max_pixels"])
    else:
        key = cache_key(ref, decode["num_frames"], decode["max_pixels"])
    return not cache_path(cache_dir, key, ".npz").exists()


def fetch(cache_dir, ref, items):
    try:
        store = MediaStore(cache_dir)
        if all(i["type"] == "image" and "frame_time" not in i["decode"] for i in items):
            store.raw(ref)
            return None
        data = store._zip(ref).read(ref["member"])  # one download for all decodes
        for item in items:
            if item["type"] == "image" and "frame_time" not in item["decode"]:
                store.raw(ref)
            else:
                store.frames(ref, item["decode"], data=data)
        return None
    except Exception as error:
        return f"{ref['member']}: {type(error).__name__}: {error}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--cache-dir", default=os.environ.get("POLYV_CACHE", "data/cache/media"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--teachers", action="store_true", help="Also fetch teacher media")
    args = parser.parse_args()
    groups = defaultdict(list)
    for manifest in args.manifests:
        with open(manifest) as handle:
            for line in handle:
                record = json.loads(line)
                items = list(record["media"])
                if args.teachers:
                    items += list(record.get("teacher", {}).values())
                for item in items:
                    if item["ref"]["kind"] == "hf_zip" and needed(args.cache_dir, item):
                        groups[json.dumps(item["ref"], sort_keys=True)].append(item)
    print(f"{len(groups)} remote files to fetch", flush=True)
    # Build each zip index once in this process so workers only read it.
    store = MediaStore(args.cache_dir)
    for ref in {json.dumps({k: v for k, v in json.loads(r).items() if k != "member"}, sort_keys=True)
                for r in groups}:
        store._zip(json.loads(ref))
    started, failures = time.time(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(fetch, args.cache_dir, json.loads(ref), items) for ref, items in groups.items()]
        for done, job in enumerate(as_completed(jobs), 1):
            error = job.result()
            if error:
                failures += 1
                print("FAILED", error, file=sys.stderr, flush=True)
            if done % 200 == 0 or done == len(jobs):
                rate = done / (time.time() - started)
                print(f"{done}/{len(jobs)} files, {failures} failed, {rate:.1f}/s", flush=True)


if __name__ == "__main__":
    main()
