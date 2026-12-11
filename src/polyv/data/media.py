"""Image/video decoding, Qwen-compatible resizing and the local media cache."""
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

FACTOR = 28  # patch 14 x spatial merge 2: every side must be a multiple of this


def fit_to_grid(height, width, max_pixels, min_pixels=FACTOR*FACTOR):
    """Aspect-preserving size with both sides multiples of 28 and area in bounds.

    Like Qwen's smart_resize, but when downscaling it tries floor/ceil per side and keeps
    the largest in-budget area (then the closest aspect): 1296x968 -> 644x476 rather
    than 616x476. Applied by us so the processor never resizes again and visual tokens
    match geometry computed for this exact size.
    """
    if min(height, width) <= 0:
        raise ValueError("Empty image")
    h = max(FACTOR, round(height / FACTOR) * FACTOR)
    w = max(FACTOR, round(width / FACTOR) * FACTOR)
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        options = [(max(FACTOR, a * FACTOR), max(FACTOR, b * FACTOR))
                   for a in {math.floor(height / scale / FACTOR), math.ceil(height / scale / FACTOR)}
                   for b in {math.floor(width / scale / FACTOR), math.ceil(width / scale / FACTOR)}]
        fitting = [o for o in options if o[0] * o[1] <= max_pixels]
        if not fitting:
            return FACTOR, FACTOR
        aspect = width / height
        h, w = max(fitting, key=lambda o: (o[0] * o[1], -abs(o[1] / o[0] - aspect)))
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / FACTOR) * FACTOR
        w = math.ceil(width * scale / FACTOR) * FACTOR
    return h, w


def resize(image, max_pixels, min_pixels=FACTOR*FACTOR):
    image = image.convert("RGB")
    h, w = fit_to_grid(image.height, image.width, max_pixels, min_pixels)
    return image if (h, w) == (image.height, image.width) else image.resize((w, h), Image.BICUBIC)


def decode_image(data, max_pixels, min_pixels=FACTOR*FACTOR):
    return resize(Image.open(io.BytesIO(data)), max_pixels, min_pixels)


def decode_video(source, num_frames=None, times=None, max_pixels=644*476):
    """Frames at uniformly spaced times (num_frames) or at given times (seconds).

    source: bytes or a path. Decodes sequentially (robust for any container) and keeps
    the frame nearest each target time. Returns (frames, times_used).
    """
    import av  # imported lazily: only video paths need PyAV
    if (num_frames is None) == (times is None):
        raise ValueError("Give exactly one of num_frames or times")
    handle = av.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source))
    try:
        stream = handle.streams.video[0]
        stream.thread_type = "AUTO"
        duration = (float(stream.duration * stream.time_base) if stream.duration
                    else handle.duration / 1e6 if handle.duration else None)
        if times is None:
            if not duration:
                raise ValueError("Video duration unknown; cannot sample uniformly")
            times = [(i + 0.5) * duration / num_frames for i in range(num_frames)]
        targets = sorted(times)
        chosen, previous, j = [], None, 0
        for frame in handle.decode(stream):  # presentation order
            if frame.pts is None:
                continue
            t = float(frame.pts * stream.time_base)
            # Nearest frame to a target is the last one before it or the first at/after it;
            # only chosen frames are converted to images.
            while j < len(targets) and t >= targets[j]:
                pick = previous if previous and targets[j] - previous[0] <= t - targets[j] else (t, frame)
                chosen.append((pick[0], pick[1].to_image()))
                j += 1
            if j == len(targets):
                break
            previous = (t, frame)
        while j < len(targets) and previous:  # targets past the last decoded frame
            chosen.append((previous[0], previous[1].to_image()))
            j += 1
        if len(chosen) != len(targets):
            raise ValueError("Could not decode requested frames")
    finally:
        handle.close()
    return [resize(image, max_pixels) for _, image in chosen], [t for t, _ in chosen]


def even_frames(frames):
    """Qwen merges frame pairs (temporal patch 2); repeat the last frame if odd."""
    return frames + frames[-1:] if len(frames) % 2 else frames


def cache_key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def cache_path(cache_dir, key, suffix):
    return Path(cache_dir) / key[:2] / f"{key}{suffix}"


def _atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    temporary.write_bytes(data)
    temporary.replace(path)


def save_frames(path, frames, times, quality=95):
    """One file per clip: JPEG-encoded frames inside an npz (avoids many small files)."""
    encoded = []
    for frame in frames:
        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG", quality=quality)
        encoded.append(np.frombuffer(buffer.getvalue(), dtype=np.uint8))
    buffer = io.BytesIO()
    np.savez(buffer, times=np.asarray(times, dtype=np.float64),
             **{f"frame{i:04d}": data for i, data in enumerate(encoded)})
    _atomic_write(Path(path), buffer.getvalue())


def load_frames(path):
    with np.load(path) as archive:
        names = sorted(name for name in archive.files if name.startswith("frame"))
        frames = [Image.open(io.BytesIO(archive[name].tobytes())).convert("RGB") for name in names]
        return frames, archive["times"].tolist()


def save_bytes(path, data):
    _atomic_write(Path(path), data)
