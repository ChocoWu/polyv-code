"""Build a manifest (JSONL) for one source; see polyv/data/sources.py for each rule.

Examples:
  python scripts/build_manifest.py --source llava_pretrain --num 15000 --output data/manifests/s1_2_image.jsonl
  python scripts/build_manifest.py --source llava_video --num 15000 --output data/manifests/s1_2_video.jsonl
  python scripts/build_manifest.py --source llava3d --num 40000 --output data/manifests/s1_1_3d.jsonl
  python scripts/build_manifest.py --source csqa --input csqa.jsonl --output data/manifests/s2_2_csqa.jsonl
tar-backed sources (llava_665k, llava_video) stream archives now and fill --cache-dir.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from polyv.data.sources import BUILDERS, VIDEO_FOLDERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, choices=sorted(BUILDERS))
    parser.add_argument("--output", required=True)
    parser.add_argument("--num", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=os.environ.get("POLYV_CACHE", "data/cache/media"))
    parser.add_argument("--annotation-dir", default="data/annotations",
                        help="Where annotation files are downloaded (media go to --cache-dir)")
    parser.add_argument("--revision", default="main", help="Dataset revision; the resolved sha is recorded")
    parser.add_argument("--image-max-pixels", type=int, help="Default per source (see sources.py)")
    parser.add_argument("--max-pixels", type=int, default=644*476, help="Per video frame / 3D view")
    parser.add_argument("--num-frames", type=int, default=32)
    # llava3d
    parser.add_argument("--prefixes", nargs="+", default=["scannet"], help="llava3d scene sources")
    parser.add_argument("--datasets", nargs="+", help="llava3d metadata.dataset filter, e.g. scan2cap")
    parser.add_argument("--boxes", choices=["exclude", "text"], default="exclude",
                        help="llava3d <boxes> samples: drop, or write coordinates as text")
    parser.add_argument("--student", choices=["views", "single_view"], default="views")
    parser.add_argument("--max-scenes", type=int, help="llava3d: sample from this many scenes only")
    # llava_video
    parser.add_argument("--folders", nargs="+", default=list(VIDEO_FOLDERS))
    parser.add_argument("--per-video", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8, help="Video decode processes")
    # csqa
    parser.add_argument("--input", help="csqa: manifest-format JSONL")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if args.source != "csqa" and not args.num:
        parser.error("--num is required")

    common = {"num": args.num, "seed": args.seed, "cache_dir": args.cache_dir, "revision": args.revision,
              "annotation_dir": args.annotation_dir}
    if args.image_max_pixels:
        common["image_max_pixels"] = args.image_max_pixels
    options = {
        "llava_pretrain": common,
        "llava_665k": common,
        "sharegpt4video": {**common, "teacher_frames": args.num_frames, "teacher_max_pixels": args.max_pixels},
        "llava_video": {**{k: v for k, v in common.items() if k != "image_max_pixels"},
                        "folders": args.folders, "per_video": args.per_video,
                        "num_frames": args.num_frames, "max_pixels": args.max_pixels, "workers": args.workers},
        "llava3d": {**{k: v for k, v in common.items() if k != "image_max_pixels"},
                    "prefixes": tuple(args.prefixes), "datasets": args.datasets,
                    "boxes": args.boxes, "num_views": args.num_frames,
                    "max_pixels": args.max_pixels, "student": args.student,
                    "max_scenes": args.max_scenes},
        "csqa": {"input_path": args.input},
    }[args.source]

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)

    if args.source in ("llava_665k", "llava_video"):
        options["log"] = log
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    started, count, ids = time.time(), 0, set()
    with temporary.open("w") as handle:
        for record in BUILDERS[args.source](**options):
            if record["id"] in ids:
                raise ValueError(f"Duplicate id {record['id']}")
            ids.add(record["id"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            if count % 1000 == 0:
                log(f"{count} records")
    if count == 0:
        raise RuntimeError("No records produced")
    temporary.replace(output)
    info = {"args": vars(args), "records": count, "seconds": round(time.time() - started, 1),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    output.with_suffix(".info.json").write_text(json.dumps(info, indent=2))
    log(f"wrote {count} records to {output}" + (f" (requested {args.num})" if args.num and count < args.num else ""))


if __name__ == "__main__":
    main()
