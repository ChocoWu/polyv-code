"""Engineering stand-in for CSQA: paired image + video records from a ShareGPT4Video manifest.

  python scripts/make_smoke_pairs.py --input data/manifests/smoke_sharegpt4video.jsonl \
      --output data/manifests/smoke_pairs.jsonl

Each record shows a keyframe image and a whole clip and asks whether the image comes from
the clip (half matched, half mismatched). It exercises two media in one sample and the
Stage 2-2 data path; it is NOT CSQA and must not be used for experiments.
"""
import argparse
import json
import random

QUESTION = ("<media>\n<media>\nThe first input is an image and the second is a video. "
            "Is the image a frame from this video? Answer yes or no.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="sharegpt4video manifest (image + teacher video)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with open(args.input) as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    records = [r for r in records if r.get("teacher", {}).get("video")]
    if len(records) < 2:
        raise SystemExit("Need at least two sharegpt4video records with teacher videos")
    rng = random.Random(args.seed)
    with open(args.output, "x") as out:
        for i, record in enumerate(records):
            match = i % 2 == 0
            other = record if match else records[(i + 1 + rng.randrange(len(records) - 1)) % len(records)]
            if not match and other["teacher"]["video"]["ref"] == record["teacher"]["video"]["ref"]:
                continue
            out.write(json.dumps({
                "id": f"smoke_pairs/{i}", "source": "smoke_pairs",
                "turns": [{"role": "user", "text": QUESTION},
                          {"role": "assistant", "text": "Yes." if match else "No."}],
                "media": [record["media"][0], other["teacher"]["video"]],
                "meta": {"image_from": record["id"], "video_from": other["id"], "smoke_only": True}}) + "\n")


if __name__ == "__main__":
    main()
