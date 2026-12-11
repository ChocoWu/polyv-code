"""Split LLaVA-3D's embodiedscan_infos_full.json into one small file per scene.

The full file (~290 MB) would otherwise be parsed by every DataLoader worker.
  python scripts/split_scene_infos.py --infos embodiedscan_infos_full.json --output data/scene_infos
  python scripts/split_scene_infos.py --infos ... --output ... --list-files 3rscan --scenes 3rscan0002 3rscan0911
The source is LLaVA-3D's "Camera Parameters File" (README, Google Drive id
1a-1MCFLkfoXNgn9XdlmS9Gnzplrzw7vf). --list-files prints the scan folders a set of scenes
needs (e.g. to rsync only those 3RScan sequence.zip files).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infos", required=True, help="embodiedscan_infos_full.json")
    parser.add_argument("--output", required=True, help="Directory for <dataset>/<scene>.json")
    parser.add_argument("--list-files", metavar="DATASET",
                        help="Print scan folders of DATASET scenes (all, or --scenes/--manifests)")
    parser.add_argument("--scenes", nargs="+", help="Scene names, e.g. 3rscan0002")
    parser.add_argument("--manifests", nargs="+", help="Take scene names from these manifests")
    args = parser.parse_args()
    infos = json.loads(Path(args.infos).read_text())
    output = Path(args.output)
    counts = Counter()
    for key, value in infos.items():
        dataset, scene = key.split("/", 1)
        path = output / dataset / f"{scene}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        counts[dataset] += 1
    print(f"wrote {dict(counts)} scene files under {output}", file=sys.stderr, flush=True)
    if args.list_files:
        wanted = set(args.scenes or [])
        for manifest in args.manifests or []:
            with open(manifest) as handle:
                for line in handle:
                    record = json.loads(line)
                    for item in record["media"] + list(record.get("teacher", {}).values()):
                        ref = item["ref"]
                        if ref.get("kind") == "scene" and ref["dataset"] == args.list_files:
                            wanted.add(ref["scene"])
        folders = set()
        for key, value in infos.items():
            dataset, scene = key.split("/", 1)
            if dataset != args.list_files or (wanted and scene not in wanted):
                continue
            frame = next(k for k in value if k.startswith(dataset + "/"))
            folders.add(Path(frame).parts[1])  # 3rscan/<uuid>/sequence/... -> <uuid>
        print("\n".join(sorted(folders)))


if __name__ == "__main__":
    main()
