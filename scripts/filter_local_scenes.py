"""Keep manifest records whose 3D scenes (student media and teacher inputs) exist locally.

  python scripts/filter_local_scenes.py --config configs/stage1_1.json \
      --input data/manifests/s1_1_3d.jsonl --output data/manifests/s1_1_3d_local.jsonl [--num 1000]

Needed while only part of the scans are on disk (e.g. 3RScan without ScanNet). Checks the
camera info and that one frame per scene can be read; records of other sources pass.
"""
import argparse
import json
from pathlib import Path

from polyv.data.scenes import EmbodiedScanInfos, build_readers


def scene_refs(record):
    items = list(record.get("media", [])) + list(record.get("teacher", {}).values())
    return {(i["ref"]["dataset"], i["ref"]["scene"]) for i in items if i["ref"]["kind"] == "scene"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Training config with data.scenes")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num", type=int, help="Stop after this many kept records")
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    readers = build_readers(json.loads(Path(args.config).read_text())["data"].get("scenes"))
    available = {}

    def present(dataset, scene):
        if (dataset, scene) not in available:
            reader = readers[dataset]
            try:
                if not isinstance(reader, EmbodiedScanInfos):
                    raise NotImplementedError(dataset)
                _, frames = reader.frames(dataset, scene)
                reader.read(frames[0])
                available[(dataset, scene)] = True
            except (OSError, ValueError, KeyError, NotImplementedError):
                available[(dataset, scene)] = False
        return available[(dataset, scene)]

    kept = total = 0
    with open(args.input) as source, open(args.output, "x") as out:
        for line in source:
            if not line.strip():
                continue
            total += 1
            record = json.loads(line)
            if all(present(*ref) for ref in scene_refs(record)):
                out.write(line if line.endswith("\n") else line + "\n")
                kept += 1
                if args.num and kept >= args.num:
                    break
    scenes = sum(available.values())
    print(json.dumps({"read": total, "kept": kept, "scenes_present": scenes,
                      "scenes_missing": len(available) - scenes}))
    if kept == 0:
        raise SystemExit("No record has its scenes on disk; check data.scenes roots")


if __name__ == "__main__":
    main()
