"""Local 3D scenes (multi-view RGB-D + poses) -> views and per-token world coordinates.

LLaVA-3D on HF only ships annotations ("video": "scannet/scene0000_00"); frames, depth
and poses must exist locally (ScanNet requires its own terms of use).

Layout "embodiedscan_infos" (recommended; what LLaVA-3D itself reads): per-scene camera
info split from LLaVA-3D's embodiedscan_infos_full.json by scripts/split_scene_infos.py
(<infos>/<dataset>/<scene>.json: frame -> pose/depth, intrinsic, depth_intrinsic,
axis_align_matrix). Scene names are LLaVA-3D's ("3rscan/3rscan0911"); frame paths carry
the real ids ("3rscan/<uuid>/sequence/frame-000000.color.jpg"). Coordinates are
axis-aligned, matching LLaVA-3D box annotations.
  3RScan: <root>/<uuid>/sequence.zip (or an extracted sequence/ folder); Tango frames are
          stored sideways, so rotate="cw" turns colour and coordinate maps upright.
  ScanNet: <root>/posed_images/<scene>/00000.jpg|png.
Layout "embodiedscan_scannet": raw posed_images with per-frame pose files (no alignment).
Matterport3D (per-frame intrinsics) is not implemented yet.
"""
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..geometry import pool_coordinates, unproject
from .media import FACTOR, resize


def _matrix(path):
    return np.loadtxt(path, dtype=np.float64).reshape(4, 4)


class EmbodiedScanScanNet:
    def __init__(self, root, depth_scale=1000.0):
        self.root = Path(root)
        self.depth_scale = depth_scale

    def frames(self, scene):
        directory = self.root / scene
        if not directory.is_dir():
            raise FileNotFoundError(f"Scene not found: {directory}")
        valid = []
        for colour in sorted(directory.glob("*.jpg")):
            pose = colour.with_suffix(".txt")
            if pose.exists() and colour.with_suffix(".png").exists() and np.isfinite(_matrix(pose)).all():
                valid.append(colour.stem)
        if not valid:
            raise ValueError(f"No valid posed frames in {directory}")
        return directory, valid

    def load(self, scene, num_views, max_pixels, view_fraction=None):
        """Uniformly spaced views (or one view at view_fraction in [0, 1)).

        Returns images, xyz [N_merged, 3] (world metres), valid [N_merged], view ids.
        Depth is unprojected with its own intrinsics and pooled onto each colour view's
        merged-token grid. This assumes colour and depth cover the same field of view,
        an approximation for ScanNet's registered streams.
        """
        directory, stems = self.frames(scene)
        if view_fraction is not None:
            chosen = [stems[min(len(stems) - 1, int(view_fraction * len(stems)))]]
        else:
            count = min(num_views, len(stems))
            chosen = [stems[int((i + 0.5) * len(stems) / count)] for i in range(count)]
        depth_k = torch.from_numpy(_matrix(directory / "depth_intrinsic.txt")[:3, :3]).float()
        images, coordinates, masks = [], [], []
        for stem in chosen:
            image = resize(Image.open(directory / f"{stem}.jpg"), max_pixels)
            depth = np.asarray(Image.open(directory / f"{stem}.png"), dtype=np.float32) / self.depth_scale
            pose = torch.from_numpy(_matrix(directory / f"{stem}.txt")).float()
            xyz, valid = unproject(torch.from_numpy(depth)[None], depth_k[None], pose[None])
            grid = (image.height // FACTOR, image.width // FACTOR)
            pooled, mask = pool_coordinates(xyz, valid, grid)
            images.append(image)
            coordinates.append(pooled)
            masks.append(mask)
        return images, torch.cat(coordinates), torch.cat(masks), chosen


class EmbodiedScanInfos:
    """Scenes described by LLaVA-3D/EmbodiedScan camera infos (see module docstring)."""

    def __init__(self, infos, root, depth_scale=1000.0, rotate=None):
        if rotate not in (None, "cw"):
            raise ValueError("rotate must be null or 'cw'")
        self.infos = Path(infos)
        self.root = Path(root)
        self.depth_scale = depth_scale
        self.rotate = rotate

    @lru_cache(maxsize=64)
    def info(self, dataset, scene):
        path = self.infos / dataset / f"{scene}.json"
        if not path.exists():
            raise FileNotFoundError(f"No camera info {path}; run scripts/split_scene_infos.py")
        return json.loads(path.read_text())

    @lru_cache(maxsize=8)
    def _zip(self, path):
        return zipfile.ZipFile(path)

    def read(self, frame_path):
        """Bytes of '<dataset>/<rest>' from <root>/<rest>, or from the scan's sequence.zip."""
        rest = Path(*Path(frame_path).parts[1:])
        direct = self.root / rest
        if direct.exists():
            return direct.read_bytes()
        if "sequence" in rest.parts:  # 3RScan: <uuid>/sequence/<file> inside <uuid>/sequence.zip
            index = rest.parts.index("sequence")
            archive = self.root.joinpath(*rest.parts[:index]) / "sequence.zip"
            if archive.exists():
                return self._zip(archive).read("/".join(rest.parts[index + 1:]))
        raise FileNotFoundError(f"{frame_path} not under {self.root}")

    def frames(self, dataset, scene):
        info = self.info(dataset, scene)
        valid = [k for k in sorted(info) if k.startswith(dataset + "/")
                 and np.isfinite(np.asarray(info[k]["pose"], dtype=np.float64)).all()]
        if not valid:
            raise ValueError(f"No valid posed frames for {dataset}/{scene}")
        return info, valid

    def load(self, scene, num_views, max_pixels, view_fraction=None, dataset=None):
        import io
        dataset = dataset or self.dataset
        info, frames = self.frames(dataset, scene)
        if view_fraction is not None:
            chosen = [frames[min(len(frames) - 1, int(view_fraction * len(frames)))]]
        else:
            count = min(num_views, len(frames))
            chosen = [frames[int((i + 0.5) * len(frames) / count)] for i in range(count)]
        align = np.asarray(info["axis_align_matrix"], dtype=np.float64)
        depth_k = torch.tensor(info["depth_intrinsic"], dtype=torch.float32)[:3, :3]
        images, coordinates, masks = [], [], []
        for frame in chosen:
            image = Image.open(io.BytesIO(self.read(frame))).convert("RGB")
            depth = np.asarray(Image.open(io.BytesIO(self.read(info[frame]["depth"]))), dtype=np.float32)
            pose = torch.from_numpy(align @ np.asarray(info[frame]["pose"], dtype=np.float64)).float()
            xyz, valid = unproject(torch.from_numpy(depth / self.depth_scale)[None], depth_k[None], pose[None])
            if self.rotate == "cw":  # rotate pixels, not coordinates: world xyz stay the same
                image = image.transpose(Image.ROTATE_270)
                xyz, valid = torch.rot90(xyz, -1, (1, 2)), torch.rot90(valid, -1, (1, 2))
            image = resize(image, max_pixels)
            pooled, mask = pool_coordinates(xyz, valid, (image.height // FACTOR, image.width // FACTOR))
            images.append(image)
            coordinates.append(pooled)
            masks.append(mask)
        return images, torch.cat(coordinates), torch.cat(masks), chosen


class NotAvailable:
    def __init__(self, dataset):
        self.dataset = dataset

    def load(self, *args, **kwargs):
        # NotImplementedError: stops training instead of silently substituting samples.
        if self.dataset in ("scannet", "3rscan"):
            raise NotImplementedError(
                f"{self.dataset} scenes not configured: set data.scenes.{self.dataset} "
                '{"layout": "embodiedscan_infos", "infos": ".../scene_infos", "root": "..."'
                + (', "rotate": "cw"}' if self.dataset == "3rscan" else "}"))
        raise NotImplementedError(
            f"No reader for '{self.dataset}' scenes yet: implement its frame/depth/pose layout "
            "in polyv/data/scenes.py once the data is downloaded (see LAYOUTS)")


LAYOUTS = {"embodiedscan_scannet": EmbodiedScanScanNet, "embodiedscan_infos": EmbodiedScanInfos}


def build_readers(config):
    """config: {"3rscan": {"layout": "embodiedscan_infos", "infos": ".../scene_infos",
    "root": ".../3RScan", "rotate": "cw"}, "scannet": {...}}."""
    readers = {}
    for dataset, options in (config or {}).items():
        options = dict(options)
        layout = options.pop("layout")
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown scene layout {layout}; available {sorted(LAYOUTS)}")
        readers[dataset] = LAYOUTS[layout](**options)
        readers[dataset].dataset = dataset
    for dataset in ("scannet", "3rscan", "matterport3d"):
        readers.setdefault(dataset, NotAvailable(dataset))
    return readers
