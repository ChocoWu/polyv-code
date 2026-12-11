"""
Manifest records -> model batches, built on the fly in DataLoader workers.

"""
import json
import logging
from pathlib import Path

import torch

from . import hub
from .media import (FACTOR, cache_key, cache_path, decode_image, decode_video, even_frames, load_frames,
                    save_bytes, save_frames)
from .scenes import build_readers
from .sources import MARKER

log = logging.getLogger(__name__)
SYNERGY = "<synergy>"


class SampleError(Exception):
    """Sample cannot be used (too long, missing media); the dataset substitutes another."""


def supervised_labels(ids, start, end_id, ignore=()):
    """Copy ids inside assistant replies (after `start` up to and including end_id)."""
    labels = [-100] * len(ids)
    i, width = 0, len(start)
    while i < len(ids):
        if ids[i:i + width] == start:
            j = i + width
            k = j
            while k < len(ids) and ids[k] != end_id:
                k += 1
            for position in range(j, min(k + 1, len(ids))):
                if ids[position] not in ignore:
                    labels[position] = ids[position]
            i = k + 1
        else:
            i += 1
    return labels


def first(batch):
    return batch[0]


class MediaStore:
    def __init__(self, cache_dir, scenes=None):
        self.cache_dir = Path(cache_dir)
        self.scenes = build_readers(scenes)
        self.archives = {}

    def _zip(self, ref):
        url = hub.file_url(ref["repo"], ref["revision"], ref["archive"])
        if url not in self.archives:
            self.archives[url] = hub.ZipArchive(url, self.cache_dir / "zipindex")
        return self.archives[url]

    def raw(self, ref):
        """Bytes of a remote member; zip members are fetched and cached on first use."""
        path = cache_path(self.cache_dir, cache_key(ref), ".bin")
        if path.exists():
            return path.read_bytes()
        if ref["kind"] == "hf_tar":
            raise SampleError(f"{ref['member']} not cached; tar media must be cached by build_manifest")
        if ref["kind"] != "hf_zip":
            raise ValueError(f"No raw bytes for ref kind {ref['kind']}")
        data = self._zip(ref).read(ref["member"])
        save_bytes(path, data)
        return data

    def frames(self, ref, decode, data=None):
        """Decoded frames for a video ref (decode.num_frames) or one frame (decode.frame_time)."""
        if "frame_time" in decode:
            spec = {"times": [decode["frame_time"]]}
            path = cache_path(self.cache_dir, cache_key(ref, "frame", decode["frame_time"], decode["max_pixels"]), ".npz")
        else:
            spec = {"num_frames": decode["num_frames"]}
            path = cache_path(self.cache_dir, cache_key(ref, decode["num_frames"], decode["max_pixels"]), ".npz")
        if path.exists():
            return load_frames(path)
        if ref["kind"] == "hf_tar":
            raise SampleError(f"{ref['member']} not cached; tar media must be cached by build_manifest")
        if data is None:
            data = Path(ref["path"]).read_bytes() if ref["kind"] == "local" else self._zip(ref).read(ref["member"])
        frames, times = decode_video(data, max_pixels=decode["max_pixels"], **spec)
        save_frames(path, frames, times)
        return frames, times

    def image(self, item):
        ref, decode = item["ref"], item["decode"]
        if ref["kind"] == "scene":
            images, xyz, valid, _ = self.scenes[ref["dataset"]].load(
                ref["scene"], 1, decode["max_pixels"], view_fraction=decode["view_fraction"])
            return images[0]
        if "frame_time" in decode:
            return self.frames(ref, decode)[0][0]
        data = Path(ref["path"]).read_bytes() if ref["kind"] == "local" else self.raw(ref)
        return decode_image(data, decode["max_pixels"])

    def video(self, item):
        frames, times = self.frames(item["ref"], item["decode"])
        return even_frames(frames), times

    def views(self, item):
        ref, decode = item["ref"], item["decode"]
        if ref["kind"] != "scene":
            raise ValueError("views media must reference a local scene")
        images, xyz, valid, _ = self.scenes[ref["dataset"]].load(ref["scene"], decode["num_views"],
                                                                  decode["max_pixels"])
        return images, xyz, valid


def _pil_to_tensor(frames):
    import numpy as np
    return torch.from_numpy(np.stack([np.asarray(f) for f in frames])).permute(0, 3, 1, 2).contiguous()


class PolyVDataset(torch.utils.data.Dataset):
    """Map-style dataset over one or more manifests; returns batch-size-1 model inputs.

    Failed samples (missing media, decode errors, over max_tokens) are replaced by a
    deterministic substitute index so every rank still yields a batch at each position.
    """

    def __init__(self, manifests, processor, cache_dir, scenes=None, synergy_tokens=0,
                 synergy_token_id=-1, max_tokens=16384, teacher_cache=None, teacher_dims=None,
                 substitutes=8, max_records=None):
        """max_records: keep the first N records of each manifest (smoke runs)."""
        self.records = []
        for manifest in manifests:
            with open(manifest) as handle:
                records = [json.loads(line) for line in handle if line.strip()]
            self.records.extend(records[:max_records] if max_records else records)
        if not self.records:
            raise ValueError("Empty manifests")
        self.processor_path = processor
        self.cache_dir = cache_dir
        self.scene_config = scenes
        self.synergy_tokens = synergy_tokens
        self.synergy_token_id = synergy_token_id
        self.max_tokens = max_tokens
        self.teacher_cache = Path(teacher_cache) if teacher_cache else None
        self.teacher_dims = {k: v for k, v in (teacher_dims or {}).items() if v > 0}
        self.substitutes = substitutes
        self._processor = None
        self._store = None

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        # Workers started by forkserver/spawn get a pickled copy: rebuild the processor and
        # media store (open archives, readers) lazily in the worker instead of shipping them.
        state = self.__dict__.copy()
        state["_processor"] = None
        state["_store"] = None
        return state

    @property
    def processor(self):
        if self._processor is None:  # per worker process
            from transformers import AutoProcessor
            self._processor = AutoProcessor.from_pretrained(self.processor_path)
            tokenizer = self._processor.tokenizer
            if self.synergy_tokens:
                token = tokenizer.convert_tokens_to_ids(SYNERGY)
                if token != self.synergy_token_id:
                    raise ValueError(f"{SYNERGY} id {token} != configured {self.synergy_token_id}; "
                                     "use the processor saved by init_processor.py")
            self._start = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
            self._end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        return self._processor

    @property
    def store(self):
        if self._store is None:
            self._store = MediaStore(self.cache_dir, self.scene_config)
        return self._store

    def __getitem__(self, index):
        tried = []
        for attempt in range(self.substitutes + 1):
            record = self.records[index]
            try:
                return self.example(record)
            # NotImplementedError (unconfigured/unsupported scene source) is deliberately not
            # caught: configuration problems must stop training rather than be skipped.
            except (SampleError, OSError, ValueError, KeyError) as error:
                tried.append(f"{record['id']}: {type(error).__name__}: {error}")
                log.warning("Substituting sample %s", tried[-1])
                index = (index * 7919 + 104729) % len(self.records)
        raise RuntimeError("Too many unusable samples in a row:\n" + "\n".join(tried))

    def prompt(self, index):
        """Generation input for record `index`: (batch without labels, final reference answer).

        No substitution: an unusable evaluation sample raises, so coverage is reported.
        """
        record = self.records[index]
        if record["turns"][-1]["role"] != "assistant":
            raise ValueError(f"{record['id']}: last turn must be the reference answer")
        return self.example(record, generation=True), record["turns"][-1]["text"]

    def example(self, record, generation=False):
        """generation=True: drop the final assistant turn, end with the generation prompt
        (plus the synergy tokens when that reply is the first), and return no labels."""
        processor = self.processor
        images, videos, fps, xyz, valid, expected = [], [], [], [], [], []
        items = []
        for item in record["media"]:
            if item["type"] == "image":
                image = self.store.image(item)
                images.append(image)
                xyz.append(torch.zeros((image.height // FACTOR) * (image.width // FACTOR), 3))
                valid.append(torch.zeros((image.height // FACTOR) * (image.width // FACTOR), dtype=torch.bool))
                expected.append(("image", [1, image.height // 14, image.width // 14]))
                items.append([{"type": "image"}])
            elif item["type"] == "video":
                frames, times = self.store.video(item)
                videos.append(_pil_to_tensor(frames))
                span = times[-1] - times[0] if len(times) > 1 else 0
                fps.append((len(times) - 1) / span if span > 0 else 2.0)
                expected.append(("video", [len(frames) // 2, frames[0].height // 14, frames[0].width // 14]))
                items.append([{"type": "video"}])
            else:
                views, coordinates, mask = self.store.views(item)
                images.extend(views)
                xyz.append(coordinates)
                valid.append(mask)
                expected.extend(("image", [1, v.height // 14, v.width // 14]) for v in views)
                items.append([{"type": "image"}] * len(views))
        messages, pending, first_reply = [], list(items), True
        turns = record["turns"][:-1] if generation else record["turns"]
        for turn in turns:
            if turn["role"] == "user":
                content, parts = [], turn["text"].split(MARKER)
                for i, part in enumerate(parts):
                    if part.strip():
                        content.append({"type": "text", "text": part.strip()})
                    if i < len(parts) - 1:
                        content.extend(pending.pop(0))
                messages.append({"role": "user", "content": content})
            else:
                text = turn["text"]
                if first_reply and self.synergy_tokens:
                    text = SYNERGY * self.synergy_tokens + text
                first_reply = False
                messages.append({"role": "assistant", "content": text})
        if pending:
            raise ValueError(f"{record['id']}: unused media")
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation)
        if generation and first_reply and self.synergy_tokens:
            text += SYNERGY * self.synergy_tokens  # as at the start of the first training reply
        kwargs = {"images": images or None, "videos": videos or None, "return_tensors": "pt"}
        if videos:
            kwargs["fps"] = fps
        batch = dict(processor(text=[text], **kwargs))
        length = batch["input_ids"].shape[1]
        if length > self.max_tokens:
            raise SampleError(f"{length} tokens > max_tokens {self.max_tokens}")
        for kind, key in (("image", "image_grid_thw"), ("video", "video_grid_thw")):
            want = [grid for k, grid in expected if k == kind]
            got = batch[key].tolist() if key in batch else []
            if got != want:
                raise ValueError(f"{record['id']}: processor changed {kind} grid {got} != {want}")
        if any(item["type"] == "views" for item in record["media"]):
            batch["geometry"] = {"xyz": torch.cat(xyz).float(), "valid": torch.cat(valid)}
        if generation:
            return batch
        ids = batch["input_ids"][0].tolist()
        ignore = {self.synergy_token_id} if self.synergy_tokens else set()
        labels = torch.tensor([supervised_labels(ids, self._start, self._end, ignore)])
        if not (labels != -100).any():
            raise SampleError("No supervised tokens")
        batch["labels"] = labels
        if self.teacher_dims:
            batch.update(self.teachers(record))
        batch["sample_id"] = record["id"]  # popped by the trainer before the forward
        return batch

    def teachers(self, record):
        """Targets for every configured head; heads without a feature are masked out.

        Features are keyed by the teacher input (see teacher_path), standardized with the
        head's stats.pt when present (written by extract_teachers.py --stats).
        """
        targets, masks = {}, {}
        for head, dim in self.teacher_dims.items():
            item = record.get("teacher", {}).get(head)
            path = teacher_path(self.teacher_cache, head, item) if item and self.teacher_cache else None
            value = torch.load(path, map_location="cpu", weights_only=True) if path and path.exists() else None
            if value is not None:
                if value.shape != (dim,):
                    raise ValueError(f"{record['id']}: teacher {head} shape {tuple(value.shape)} != ({dim},)")
                stats = self._stats(head)
                if stats is not None:
                    value = (value - stats["mean"]) / stats["std"]
            targets[head] = (value if value is not None else torch.zeros(dim)).float()[None]
            masks[head] = torch.tensor([value is not None])
        return {"teacher_targets": targets, "teacher_masks": masks}

    def _stats(self, head):
        if not hasattr(self, "_stat_cache"):
            self._stat_cache = {}
        if head not in self._stat_cache:
            path = self.teacher_cache / head / "stats.pt"
            self._stat_cache[head] = torch.load(path, weights_only=True) if path.exists() else None
        return self._stat_cache[head]


def teacher_path(root, head, item):
    """<root>/<head>/<xx>/<key>.pt, key from the teacher input (shared across records)."""
    key = cache_key(item["ref"], item["decode"])
    return Path(root) / head / key[:2] / f"{key}.pt"
