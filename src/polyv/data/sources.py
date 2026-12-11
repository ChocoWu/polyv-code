"""
Per-dataset annotation readers producing normalized manifest records.
"""
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

from . import hub
from .media import cache_key, cache_path, decode_video, save_bytes, save_frames

MARKER = "<media>"
ANNOTATIONS = "data/annotations"
REPOS = {
    "llava_pretrain": "liuhaotian/LLaVA-Pretrain",
    "llava_665k": "kaiyuyue/llava-1.5-665k-instructions",
    "llava_video": "lmms-lab/LLaVA-Video-178K",
    "sharegpt4video": "ShareGPT4Video/ShareGPT4Video",
    "llava3d": "ChaimZhu/LLaVA-3D-Data",
}


def convert_turns(conversations, tokens=("<image>", "<video>"), media_count=1):
    """LLaVA human/gpt turns -> user/assistant with one MARKER per media item."""
    turns = []
    for turn in conversations:
        role = {"human": "user", "gpt": "assistant"}[turn["from"]]
        text = turn["value"]
        for token in tokens:
            text = text.replace(token, MARKER)
        turns.append({"role": role, "text": text})
    found = sum(t["text"].count(MARKER) for t in turns if t["role"] == "user")
    if found == 0 and media_count:
        turns[0]["text"] = MARKER + "\n" + turns[0]["text"]
        found = 1
    if any(MARKER in t["text"] for t in turns if t["role"] == "assistant"):
        raise ValueError("Media marker inside an assistant turn")
    if found != (1 if media_count else 0):
        raise ValueError(f"Expected {1 if media_count else 0} media marker(s), found {found}")
    if turns[0]["role"] != "user" or turns[-1]["role"] != "assistant":
        raise ValueError("Conversation must start with user and end with assistant")
    return turns


def validate(record):
    for key in ("id", "source", "turns", "media"):
        if key not in record:
            raise ValueError(f"Record lacks {key}")
    markers = sum(t["text"].count(MARKER) for t in record["turns"] if t["role"] == "user")
    if markers != len(record["media"]):
        raise ValueError(f"{record['id']}: {markers} markers for {len(record['media'])} media")
    for item in record["media"]:
        if item["type"] not in ("image", "video", "views"):
            raise ValueError(f"{record['id']}: media type {item['type']}")
    return record


def _annotation(name, path, revision, annotation_dir):
    """Annotation files live apart from the media cache: <annotation_dir>/<repo>/<sha>/<path>."""
    repo = REPOS[name]
    local = Path(annotation_dir) / repo.replace("/", "__") / revision / path
    return hub.download(repo, revision, path, local)


def _load_json(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open() as handle:
            return [json.loads(line) for line in handle if line.strip()]
    return json.loads(path.read_text())


def _image(ref, max_pixels, **decode):
    return {"type": "image", "ref": ref, "decode": {"max_pixels": max_pixels, **decode}}


# ---- LLaVA-Pretrain 558K (images.zip, random access) -------------------------------------

def llava_pretrain(num, seed, cache_dir, revision="main", annotation_dir=ANNOTATIONS, image_max_pixels=1280*28*28):
    revision = hub.resolve_revision(REPOS["llava_pretrain"], revision)
    entries = _load_json(_annotation("llava_pretrain", "blip_laion_cc_sbu_558k.json", revision, annotation_dir))
    for entry in random.Random(seed).sample(entries, min(num, len(entries))):
        ref = {"kind": "hf_zip", "repo": REPOS["llava_pretrain"], "revision": revision,
               "archive": "images.zip", "member": entry["image"]}
        yield validate({"id": f"llava_pretrain/{entry['id']}", "source": "llava_pretrain",
                        "turns": convert_turns(entry["conversations"]),
                        "media": [_image(ref, image_max_pixels)]})


# ---- ShareGPT4Video (per-source zips, random access) -------------------------------------

FRAME_PROMPT = "Describe this image in detail."


def sharegpt4video(num, seed, cache_dir, revision="main", annotation_dir=ANNOTATIONS, image_max_pixels=644*476,
                   teacher_frames=32, teacher_max_pixels=644*476):
    """Coarse-stage pairs: student = one keyframe image (its caption is the CE target),
    teacher = the whole clip (for V-JEPA 2 features). Pairing rule is a reproduction choice."""
    repo = REPOS["sharegpt4video"]
    revision = hub.resolve_revision(repo, revision)
    zips = {}
    for folder in [e["path"] for e in _tree(repo, revision, "zip_folder") if e["type"] == "directory"]:
        if folder.endswith("instruction_data"):
            continue
        for entry in hub.list_files(repo, revision, folder):
            zips[os.path.basename(entry["path"])] = entry["path"]
    entries = _load_json(_annotation("sharegpt4video", "sharegpt4video_40k.jsonl", revision, annotation_dir))
    rng = random.Random(seed)
    for entry in rng.sample(entries, min(num, len(entries))):
        if entry["zip_folder"] not in zips:
            continue  # zip not listed in this revision
        captions = {c["idx"]: c["content"] for c in entry["captions"]}
        # Only the first keyframe caption is self-contained; later ones describe changes
        # relative to the previous frame ("remains focused ... as the previous frame").
        k = 0
        if "1" not in captions or not entry["keyframe"]:
            continue
        ref = {"kind": "hf_zip", "repo": repo, "revision": revision,
               "archive": zips[entry["zip_folder"]], "member": os.path.basename(entry["video_path"])}
        yield validate({
            "id": f"sharegpt4video/{entry['video_id']}/k{k}", "source": "sharegpt4video",
            "turns": [{"role": "user", "text": f"{MARKER}\n{FRAME_PROMPT}"},
                      {"role": "assistant", "text": captions[str(k + 1)]}],
            "media": [_image(ref, image_max_pixels, frame_time=float(entry["keyframe"][k]))],
            "teacher": {"video": {"type": "video", "ref": ref,
                                  "decode": {"num_frames": teacher_frames, "max_pixels": teacher_max_pixels}}},
            "meta": {"keyframe": k, "summary": captions.get("-1")}})


def _tree(repo, revision, folder):
    with hub._open(f"{hub.ENDPOINT}/api/datasets/{repo}/tree/{revision}/{folder}") as response:
        return json.load(response)


# ---- LLaVA-3D-Instruct-860K (annotations only; scenes are local) -------------------------

def _has_boxes(entry):
    return ("target" in entry or "box" in entry
            or any("<boxes>" in turn["value"] for turn in entry["conversations"]))


def boxes_as_text(entry):
    """Replace each <boxes> with its boxes' numbers, e.g. "[1.20, -0.30, 0.85, 0.40, 0.50, 0.90]".

    Uses target.boxes indexed by each turn's boxes_seq (one list per <boxes>). Returns
    None when the entry has no such structure (e.g. multi3drefer's "box" field).
    """
    boxes = entry.get("target", {}).get("boxes")
    if boxes is None:
        return None
    conversations = []
    for turn in entry["conversations"]:
        text, sequence = turn["value"], turn.get("boxes_seq", [])
        if text.count("<boxes>") != len(sequence):
            return None
        for indices in sequence:
            rendered = "; ".join("[" + ", ".join(f"{v:.2f}" for v in boxes[i]) + "]" for i in indices)
            text = text.replace("<boxes>", rendered, 1)
        conversations.append({"from": turn["from"], "value": text})
    return {**entry, "conversations": conversations}


def llava3d(num, seed, cache_dir, revision="main", annotation_dir=ANNOTATIONS, prefixes=("scannet",), datasets=None,
            boxes="exclude", num_views=32, max_pixels=644*476, student="views", max_scenes=None):
    """student="views": multi-view input with geometry (Stage 1, replay).
    student="single_view": one view as image, all views as the VGGT teacher input (Stage 2-1).
    boxes="exclude" drops box-referring samples (LLaVA-3D encodes boxes with dedicated
    modules); boxes="text" writes box coordinates as text in LLaVA-3D's box frame, an
    independent choice whose frame must match the poses (check before relying on it).
    max_scenes keeps a seeded subset of scenes first (small runs need few local scans)."""
    if boxes not in ("exclude", "text"):
        raise ValueError(boxes)
    revision = hub.resolve_revision(REPOS["llava3d"], revision)
    entries = _load_json(_annotation("llava3d", "LLaVA-3D-Instruct-860K.json", revision, annotation_dir))
    keep = []
    for entry in entries:
        if entry["video"].split("/")[0] not in prefixes:
            continue
        if datasets is not None and entry.get("metadata", {}).get("dataset") not in datasets:
            continue
        if _has_boxes(entry):
            entry = boxes_as_text(entry) if boxes == "text" else None
            if entry is None:
                continue
        keep.append(entry)
    rng = random.Random(seed)
    if max_scenes:
        scenes = sorted({e["video"] for e in keep})
        chosen = set(rng.sample(scenes, min(max_scenes, len(scenes))))
        keep = [e for e in keep if e["video"] in chosen]
    for entry in rng.sample(keep, min(num, len(keep))):
        dataset, scene = entry["video"].split("/", 1)
        views = {"type": "views", "ref": {"kind": "scene", "dataset": dataset, "scene": scene},
                 "decode": {"num_views": num_views, "max_pixels": max_pixels}}
        record = {"id": f"llava3d/{entry['id']}", "source": "llava3d",
                  "turns": convert_turns(entry["conversations"]),
                  "meta": {"dataset": entry.get("metadata", {}).get("dataset"), "scene": entry["video"]}}
        if student == "views":
            record["media"] = [views]
        elif student == "single_view":
            record["media"] = [{"type": "image", "ref": views["ref"],
                                "decode": {"view_fraction": rng.random(), "max_pixels": max_pixels}}]
            record["teacher"] = {"geometry": views}
        else:
            raise ValueError(student)
        yield validate(record)


# ---- tar.gz-backed sources: stream once, keep a quota ------------------------------------

def _decode_clip(args):
    """Worker: decode one clip and write its frame cache; returns an error string or None."""
    data, path, num_frames, max_pixels = args
    try:
        frames, times = decode_video(data, num_frames=num_frames, max_pixels=max_pixels)
        save_frames(path, frames, times)
        return None
    except Exception as error:  # corrupt clips are skipped, not fatal
        return f"{type(error).__name__}: {error}"


def _quotas(sizes, total):
    """Largest-remainder split of total proportional to group sizes."""
    whole = sum(sizes.values())
    raw = {k: total * v / whole for k, v in sizes.items()}
    quota = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - quota[k], reverse=True)[:total - sum(quota.values())]:
        quota[k] += 1
    return quota


def llava_665k(num, seed, cache_dir, revision="main", annotation_dir=ANNOTATIONS, image_max_pixels=1280*28*28, log=print):
    """Mix-665K proportions are kept per image source (coco/gqa/ocr_vqa/textvqa/vg) and for
    text-only samples. Annotation paths differ from tar layout (coco/train2017 vs
    coco/images/train2017), so members are matched by (source, basename)."""
    repo = REPOS["llava_665k"]
    revision = hub.resolve_revision(repo, revision)
    entries = _load_json(_annotation("llava_665k", "llava_v1_5_mix665k.json", revision, annotation_dir))
    groups = defaultdict(list)
    for entry in entries:
        groups[entry["image"].split("/")[0] if "image" in entry else "text"].append(entry)
    quota = _quotas({k: len(v) for k, v in groups.items()}, min(num, len(entries)))
    rng = random.Random(seed)
    for entry in rng.sample(groups.pop("text", []), quota.pop("text", 0)):
        yield validate({"id": f"llava_665k/{entry['id']}", "source": "llava_665k",
                        "turns": convert_turns(entry["conversations"], media_count=0), "media": []})
    for group in sorted(groups):
        wanted = defaultdict(list)
        for entry in groups[group]:
            wanted[os.path.basename(entry["image"])].append(entry)
        archive = f"train_split/{group}.tar.gz"
        url = hub.file_url(repo, revision, archive)
        kept = 0
        for _ in range(hub.RETRIES):
            if kept >= quota[group]:
                break
            try:
                with closing(hub.stream_tar(url, lambda n: os.path.basename(n) in wanted)) as stream:
                    for name, data in stream:
                        choices = wanted.pop(os.path.basename(name), None)
                        if not choices:
                            continue
                        ref = {"kind": "hf_tar", "repo": repo, "revision": revision, "archive": archive,
                               "member": name}
                        save_bytes(cache_path(cache_dir, cache_key(ref), ".bin"), data)
                        entry = rng.choice(choices)
                        kept += 1
                        yield validate({"id": f"llava_665k/{entry['id']}", "source": "llava_665k",
                                        "turns": convert_turns(entry["conversations"]),
                                        "media": [_image(ref, image_max_pixels)]})
                        if kept >= quota[group]:
                            break  # closing() ends the download here
                break
            except hub.STREAM_ERRORS as error:  # restart; already kept members were popped
                log(f"{archive}: stream interrupted ({error}); restarting")
        log(f"{archive}: kept {kept}/{quota[group]}")


VIDEO_FOLDERS = ("0_30_s_academic_v0_1", "0_30_s_youtube_v0_1", "0_30_s_activitynetqa",
                 "0_30_s_nextqa", "0_30_s_perceptiontest")


def llava_video(num, seed, cache_dir, revision="main", annotation_dir=ANNOTATIONS, folders=VIDEO_FOLDERS, per_video=1,
                num_frames=32, max_pixels=644*476, workers=8, log=print):
    """Streams the folders' video shards in seeded order, decodes kept clips into the frame
    cache (raw videos are not stored) and emits up to per_video annotations per clip.
    Default folders are the 0-30 s clips to bound streamed bytes."""
    repo = REPOS["llava_video"]
    revision = hub.resolve_revision(repo, revision)
    rng = random.Random(seed)
    annotations, shards = defaultdict(list), []
    for folder in folders:
        for entry in hub.list_files(repo, revision, folder):
            path = entry["path"]
            if path.endswith(".json"):
                for item in _load_json(_annotation("llava_video", path, revision, annotation_dir)):
                    if "video" in item:
                        annotations[item["video"]].append(item)
            elif path.endswith(".tar.gz"):
                shards.append(path)
    rng.shuffle(shards)
    produced, failures = 0, 0
    with ProcessPoolExecutor(workers) as pool:
        for archive in shards:
            if produced >= num:
                break
            pending = []
            url = hub.file_url(repo, revision, archive)

            def finish(job):
                nonlocal produced, failures
                future, video, ref, path = job
                error = future.result()
                if error:
                    failures += 1
                    log(f"skip {video}: {error}")
                    return []
                records = []
                for item in rng.sample(annotations[video], min(per_video, len(annotations[video]))):
                    if produced >= num:
                        break
                    produced += 1
                    records.append(validate({
                        "id": f"llava_video/{item['data_source']}/{item['id']}/{len(records)}",
                        "source": "llava_video", "turns": convert_turns(item["conversations"]),
                        "media": [{"type": "video", "ref": ref,
                                   "decode": {"num_frames": num_frames, "max_pixels": max_pixels}}],
                        "meta": {"data_source": item["data_source"], "video": video}}))
                return records

            try:
                with closing(hub.stream_tar(url, lambda n: n in annotations)) as stream:
                    for name, data in stream:
                        if produced + len(pending) >= num:
                            break  # closing() ends the download here
                        ref = {"kind": "hf_tar", "repo": repo, "revision": revision, "archive": archive,
                               "member": name}
                        path = cache_path(cache_dir, cache_key(ref, num_frames, max_pixels), ".npz")
                        pending.append((pool.submit(_decode_clip, (data, str(path), num_frames, max_pixels)),
                                        name, ref, path))
                        while len(pending) > 2 * workers:  # bound memory of in-flight clips
                            yield from finish(pending.pop(0))
            except hub.STREAM_ERRORS as error:
                log(f"{archive}: stream interrupted ({error}); continuing with next shard")
            for job in pending:
                yield from finish(job)
            log(f"{archive}: {produced}/{num} records, {failures} decode failures so far")


# ---- CSQA (placeholder) -------------------------------------------------------------------

def csqa(input_path=None, **_):
    """Placeholder until CSQA is generated (scene graphs -> GPT-4o -> Qwen2.5-VL-72B check).

    Accepts a local JSONL already in manifest format, e.g.
      {"id": "csqa/0001", "source": "csqa",
       "turns": [{"role": "user", "text": "<media>\\n<media>\\nIs the red cup in the image
                  also visible in the video?"}, {"role": "assistant", "text": "Yes."}],
       "media": [{"type": "image", "ref": ..., "decode": ...},
                 {"type": "video", "ref": ..., "decode": ...}],
       "meta": {"pair": "image-video", "scene_graph": "...", "verified_by": "Qwen2.5-VL-72B"}}
    Refs may be any kind the dataset resolves (hf_zip, cache, scene, local).
    """
    if not input_path:
        raise NotImplementedError("CSQA generation is not implemented; pass --input with a "
                                  "manifest-format JSONL (see polyv.data.sources.csqa)")
    with open(input_path) as handle:
        for line in handle:
            if line.strip():
                record = validate(json.loads(line))
                if record["source"] != "csqa":
                    raise ValueError(f"{record['id']}: source must be csqa")
                yield record


BUILDERS = {"llava_pretrain": llava_pretrain, "llava_665k": llava_665k, "llava_video": llava_video,
            "sharegpt4video": sharegpt4video, "llava3d": llava3d, "csqa": csqa}
