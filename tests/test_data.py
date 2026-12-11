"""Data pipeline tests against a local fake Hugging Face server (no network, no processor).
"""
import gzip
import io
import json
import re
import tarfile
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from polyv.data import hub, sources
from polyv.data.dataset import MediaStore, supervised_labels
from polyv.data.media import (cache_key, cache_path, fit_to_grid, load_frames, save_frames)
from polyv.data.scenes import EmbodiedScanScanNet, build_readers


class FakeHub:
    """Serves {path: bytes} under /datasets/<repo>/resolve/<rev>/<path> with Range support."""

    def __init__(self, files):
        self.files = files
        self.requests = []
        hub_self = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _body(self):
                hub_self.requests.append(self.path)
                if "/revision/" in self.path:
                    return json.dumps({"sha": "abc123"}).encode()
                match = re.match(r"/datasets/[^/]+/[^/]+/resolve/[^/]+/(.+)", self.path)
                return hub_self.files.get(match.group(1)) if match else None

            def do_HEAD(self):
                body = self._body()
                self.send_response(200 if body is not None else 404)
                self.send_header("Content-Length", str(len(body or b"")))
                self.end_headers()

            def do_GET(self):
                body = self._body()
                if body is None:
                    self.send_error(404)
                    return
                status, ranged = 200, self.headers.get("Range")
                if ranged:
                    start, end = map(int, ranged.split("=")[1].split("-"))
                    body, status = body[start:end + 1], 206
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # client stopped streaming early

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()


def jpeg(color, size=(64, 48)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def targz(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class PureFunctionTests(unittest.TestCase):
    def test_supervised_labels_multi_turn_and_ignore(self):
        start, end, synergy = [1, 2, 3], 9, 7
        ids = [5, 1, 2, 3, 7, 7, 40, 41, 9, 6, 8, 1, 2, 3, 50, 9, 6]
        labels = supervised_labels(ids, start, end, ignore={synergy})
        self.assertEqual([i for i, v in enumerate(labels) if v != -100], [6, 7, 8, 14, 15])

    def test_convert_turns(self):
        turns = sources.convert_turns([{"from": "human", "value": "Describe.\n<image>"},
                                       {"from": "gpt", "value": "A cat."}])
        self.assertEqual(turns[0], {"role": "user", "text": "Describe.\n<media>"})
        missing = sources.convert_turns([{"from": "human", "value": "What?"}, {"from": "gpt", "value": "x"}])
        self.assertTrue(missing[0]["text"].startswith("<media>"))
        text_only = sources.convert_turns([{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "x"}],
                                          media_count=0)
        self.assertNotIn("<media>", text_only[0]["text"])
        with self.assertRaises(ValueError):
            sources.convert_turns([{"from": "human", "value": "<image>"}, {"from": "gpt", "value": "<image>"}])

    def test_boxes_as_text(self):
        entry = {"id": 1, "video": "scannet/scene0000_00", "target": {"boxes": [[1, 2, 3, 0.5, 0.25, 1]]},
                 "conversations": [{"from": "human", "value": "<video>\nObject at <boxes>.", "boxes_seq": [[0]]},
                                   {"from": "gpt", "value": "A chair."}]}
        converted = sources.boxes_as_text(entry)
        self.assertEqual(converted["conversations"][0]["value"],
                         "<video>\nObject at [1.00, 2.00, 3.00, 0.50, 0.25, 1.00].")
        self.assertIsNone(sources.boxes_as_text({**entry, "target": {}}))

    def test_fit_to_grid(self):
        self.assertEqual(fit_to_grid(968, 1296, 644 * 476), (476, 644))
        for h, w in [(480, 640), (20, 3000), (1080, 1920), (30, 30)]:
            gh, gw = fit_to_grid(h, w, 644 * 476)
            self.assertEqual((gh % 28, gw % 28), (0, 0))
            self.assertLessEqual(gh * gw, 644 * 476)

    def test_quotas(self):
        quota = sources._quotas({"a": 50, "b": 30, "text": 20}, 7)
        self.assertEqual(sum(quota.values()), 7)
        self.assertEqual(quota, {"a": 4, "b": 2, "text": 1})

    def test_frames_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.npz"
            frames = [Image.new("RGB", (56, 28), c) for c in ("red", "blue")]
            save_frames(path, frames, [0.5, 1.5])
            loaded, times = load_frames(path)
            self.assertEqual(times, [0.5, 1.5])
            self.assertEqual(loaded[1].size, (56, 28))
            self.assertGreater(loaded[1].getpixel((5, 5))[2], 200)


class HubTests(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("00001/a.jpg", jpeg("red"), compress_type=zipfile.ZIP_STORED)
            archive.writestr("deep/dir/b.txt", b"hello " * 200, compress_type=zipfile.ZIP_DEFLATED)
        self.fake = FakeHub({"images.zip": buffer.getvalue(),
                             "big.tar.gz": targz([(f"x/{i}.bin", bytes([i]) * 1000) for i in range(50)])})
        patcher = mock.patch.object(hub, "ENDPOINT", self.fake.endpoint)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.fake.close)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def test_zip_random_access_index_cache_and_basename(self):
        url = hub.file_url("org/data", "abc123", "images.zip")
        archive = hub.ZipArchive(url, self.directory.name)
        self.assertEqual(archive.read("deep/dir/b.txt"), b"hello " * 200)
        self.assertEqual(archive.read("other/prefix/b.txt"), b"hello " * 200)  # basename fallback
        before = len(self.fake.requests)
        again = hub.ZipArchive(url, self.directory.name)  # index from disk: no directory reads
        self.assertEqual(len(self.fake.requests), before)
        self.assertEqual(Image.open(io.BytesIO(again.read("00001/a.jpg"))).size, (64, 48))
        with self.assertRaises(KeyError):
            archive.read("missing.jpg")

    def test_tar_stream_select_and_stop_early(self):
        url = hub.file_url("org/data", "abc123", "big.tar.gz")
        from contextlib import closing
        seen = []
        with closing(hub.stream_tar(url, lambda name: name.endswith(("3.bin", "7.bin")))) as stream:
            for name, data in stream:
                seen.append((name, data[:1]))
                if len(seen) == 3:
                    break
        self.assertEqual([n for n, _ in seen], ["x/3.bin", "x/7.bin", "x/13.bin"])
        self.assertEqual(seen[1][1], bytes([7]))

    def test_media_store_fetches_and_caches_zip_image(self):
        ref = {"kind": "hf_zip", "repo": "org/data", "revision": "abc123", "archive": "images.zip",
               "member": "00001/a.jpg"}
        store = MediaStore(self.directory.name)
        image = store.image({"type": "image", "ref": ref, "decode": {"max_pixels": 56 * 56}})
        self.assertEqual((image.height % 28, image.width % 28), (0, 0))
        self.assertTrue(cache_path(self.directory.name, cache_key(ref), ".bin").exists())
        before = len(self.fake.requests)
        MediaStore(self.directory.name).image({"type": "image", "ref": ref, "decode": {"max_pixels": 56 * 56}})
        self.assertEqual(len(self.fake.requests), before)  # served from cache
        with self.assertRaises(Exception):
            store.raw({**ref, "kind": "hf_tar"} | {"member": "never/cached.jpg"})


class LLaVA665kBuilderTests(unittest.TestCase):
    def test_quota_sampling_from_tar_with_layout_mismatch(self):
        entries = [{"id": f"c{i}", "image": f"coco/train2017/{i:04d}.jpg",
                    "conversations": [{"from": "human", "value": "<image>\nQ?"}, {"from": "gpt", "value": "A."}]}
                   for i in range(30)]
        entries += [{"id": f"t{i}", "conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hey"}]}
                    for i in range(10)]
        # Tar uses coco/images/train2017/..., unlike the annotations.
        tar = targz([(f"coco/images/train2017/{i:04d}.jpg", jpeg((i, 0, 0))) for i in range(30)])
        fake = FakeHub({"llava_v1_5_mix665k.json": json.dumps(entries).encode(), "train_split/coco.tar.gz": tar})
        self.addCleanup(fake.close)
        with tempfile.TemporaryDirectory() as cache, mock.patch.object(hub, "ENDPOINT", fake.endpoint):
            records = list(sources.llava_665k(num=8, seed=0, cache_dir=cache, annotation_dir=cache,
                                               log=lambda m: None))
            images = [r for r in records if r["media"]]
            self.assertEqual((len(records), len(images)), (8, 6))  # 3:1 image:text proportions
            for record in images:
                ref = record["media"][0]["ref"]
                self.assertEqual(ref["kind"], "hf_tar")
                self.assertTrue(ref["member"].startswith("coco/images/train2017/"))
                self.assertTrue(cache_path(cache, cache_key(ref), ".bin").exists())
                self.assertEqual(record["turns"][0]["text"], "<media>\nQ?")
            self.assertEqual(len({r["id"] for r in records}), 8)


class SceneTests(unittest.TestCase):
    def test_embodiedscan_views_and_geometry(self):
        with tempfile.TemporaryDirectory() as root:
            scene = Path(root) / "scene0000_00"
            scene.mkdir()
            k = np.eye(4)
            k[0, 0] = k[1, 1] = 50.0
            k[0, 2], k[1, 2] = 32.0, 24.0
            np.savetxt(scene / "intrinsic.txt", k)
            np.savetxt(scene / "depth_intrinsic.txt", k)
            for i in range(3):
                Image.new("RGB", (64, 48), "gray").save(scene / f"{i:05d}.jpg")
                Image.fromarray(np.full((48, 64), 2000, dtype=np.uint16)).save(scene / f"{i:05d}.png")
                pose = np.eye(4)
                pose[0, 3] = i  # camera moves along x
                np.savetxt(scene / f"{i:05d}.txt", pose)
            np.savetxt(scene / "00002.txt", np.full((4, 4), -np.inf))  # invalid pose is skipped
            reader = EmbodiedScanScanNet(root)
            images, xyz, valid, chosen = reader.load("scene0000_00", num_views=8, max_pixels=56 * 56)
            self.assertEqual(chosen, ["00000", "00001"])
            tokens = sum((im.height // 28) * (im.width // 28) for im in images)
            self.assertEqual(xyz.shape, (tokens, 3))
            self.assertTrue(valid.all())
            torch.testing.assert_close(xyz[:, 2], torch.full((tokens,), 2.0))  # depth 2 m
            half = tokens // 2
            torch.testing.assert_close(xyz[half:, 0] - xyz[:half, 0], torch.ones(half))  # second view +1 m
            single = reader.load("scene0000_00", 32, 56 * 56, view_fraction=0.99)[3]
            self.assertEqual(single, ["00001"])
        with self.assertRaises(NotImplementedError):
            build_readers({})["scannet"].load("scene0000_00", 1, 1)

    def test_embodiedscan_infos_zip_alignment_and_rotation(self):
        """3RScan-style scene: frames inside sequence.zip, axis alignment, sideways frames."""
        with tempfile.TemporaryDirectory() as directory:
            root, infos = Path(directory) / "3RScan", Path(directory) / "infos"
            (root / "uuid-1").mkdir(parents=True)
            k = [[80.0, 0, 64.0, 0], [0, 80.0, 48.0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            # Depth grows down the stored image rows (rows = original y); camera looks along +z.
            depth = (np.arange(96)[:, None] * 10 + 1000 + np.zeros((96, 128))).astype(np.uint16)
            info = {"intrinsic": k, "depth_intrinsic": k,
                    "axis_align_matrix": [[1, 0, 0, 5.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
            with zipfile.ZipFile(root / "uuid-1" / "sequence.zip", "w") as archive:
                for i in range(2):
                    colour = io.BytesIO()
                    Image.new("RGB", (128, 96), "white").save(colour, format="JPEG")
                    archive.writestr(f"frame-{i:06d}.color.jpg", colour.getvalue())
                    png = io.BytesIO()
                    Image.fromarray(depth).save(png, format="PNG")
                    archive.writestr(f"frame-{i:06d}.depth.pgm", png.getvalue())
                    info[f"3rscan/uuid-1/sequence/frame-{i:06d}.color.jpg"] = {
                        "pose": np.eye(4).tolist(), "depth": f"3rscan/uuid-1/sequence/frame-{i:06d}.depth.pgm"}
            (infos / "3rscan").mkdir(parents=True)
            (infos / "3rscan" / "3rscan0001.json").write_text(json.dumps(info))
            plain = build_readers({"3rscan": {"layout": "embodiedscan_infos", "infos": str(infos), "root": str(root)}})
            rotated = build_readers({"3rscan": {"layout": "embodiedscan_infos", "infos": str(infos), "root": str(root),
                                                "rotate": "cw"}})
            images, xyz, valid, chosen = plain["3rscan"].load("3rscan0001", 2, 128 * 96)
            self.assertEqual(len(chosen), 2)
            self.assertTrue(valid.all())
            self.assertAlmostEqual(float(xyz[:, 0].mean()), 5.0, delta=0.2)  # axis alignment applied (x shifted by 5)
            h, w = images[0].height // 28, images[0].width // 28
            grid = xyz[: h * w].reshape(h, w, 3)
            self.assertGreater(float(grid[-1, :, 2].mean()), float(grid[0, :, 2].mean()))  # depth grows down
            images, xyz, valid, _ = rotated["3rscan"].load("3rscan0001", 1, 128 * 96)
            self.assertGreater(images[0].height, images[0].width)  # landscape frame turned upright
            h, w = images[0].height // 28, images[0].width // 28
            grid = xyz[: h * w].reshape(h, w, 3)
            # Clockwise turn: original bottom rows (deeper) now form the left columns.
            self.assertGreater(float(grid[:, 0, 2].mean()), float(grid[:, -1, 2].mean()))
            with self.assertRaises(FileNotFoundError):
                plain["3rscan"].load("3rscan9999", 1, 128 * 96)


if __name__ == "__main__":
    unittest.main()
