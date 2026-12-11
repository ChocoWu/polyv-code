"""Teacher feature pipeline with a fake teacher (the real V-JEPA 2 / VGGT need a GPU)."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from polyv.data.dataset import PolyVDataset, teacher_path
from polyv.teachers import vggt_preprocess

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "extract_teachers.py"
spec = importlib.util.spec_from_file_location("extract_teachers", SCRIPT)
extract_teachers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract_teachers)


def video_item(name):
    return {"type": "video", "ref": {"kind": "hf_zip", "repo": "r", "revision": "s", "archive": "a.zip",
                                     "member": name}, "decode": {"num_frames": 4, "max_pixels": 784}}


class FakeTeacher:
    dim = 4

    def __init__(self):
        self.calls = 0

    def __call__(self, frames):
        self.calls += 1
        return torch.full((4,), float(len(frames)))


class TeacherPipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        shared = video_item("clip.mp4")
        records = [{"id": "a", "source": "s", "turns": [], "media": [], "teacher": {"video": shared}},
                   {"id": "b", "source": "s", "turns": [], "media": [], "teacher": {"video": shared}},
                   {"id": "c", "source": "s", "turns": [], "media": [], "teacher": {"video": video_item("bad.mp4")}},
                   {"id": "d", "source": "s", "turns": [], "media": []}]
        self.manifest = self.root / "m.jsonl"
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in records))

    def test_extract_dedup_skip_failures_and_stats(self):
        items = extract_teachers.unique_inputs([self.manifest], "video")
        self.assertEqual(len(items), 2)  # a and b share one clip

        def load(item):
            if item["ref"]["member"] == "bad.mp4":
                raise OSError("corrupt")
            return [Image.new("RGB", (28, 28))] * 3

        teacher = FakeTeacher()
        cache = self.root / "teachers"
        quiet = lambda message: None
        self.assertEqual(extract_teachers.extract(items, "video", teacher, load, cache, quiet), (1, 0, 1))
        self.assertEqual(extract_teachers.extract(items, "video", teacher, load, cache, quiet), (0, 1, 1))
        self.assertEqual(teacher.calls, 1)
        path = teacher_path(cache, "video", items[0] if items[0]["ref"]["member"] == "clip.mp4" else items[1])
        torch.testing.assert_close(torch.load(path, weights_only=True), torch.full((4,), 3.0))
        extract_teachers.write_stats(cache / "video", quiet)
        self.assertEqual(torch.load(cache / "video" / "stats.pt", weights_only=True)["count"], 1)

    def test_meta_mismatch_refused(self):
        directory = self.root / "teachers" / "video"
        extract_teachers.check_meta(directory, {"model": "a", "dim": 4})
        extract_teachers.check_meta(directory, {"model": "a", "dim": 4})  # same definition is fine
        with self.assertRaises(ValueError):
            extract_teachers.check_meta(directory, {"model": "b", "dim": 4})

    def test_dataset_targets_standardized_and_masked(self):
        cache = self.root / "teachers"
        item = video_item("clip.mp4")
        path = teacher_path(cache, "video", item)
        path.parent.mkdir(parents=True)
        torch.save(torch.tensor([3.0, 5.0, 7.0, 9.0]), path)
        torch.save({"mean": torch.ones(4), "std": torch.full((4,), 2.0), "count": 1}, cache / "video" / "stats.pt")
        dataset = PolyVDataset([self.manifest], "unused", self.root, teacher_cache=cache,
                               teacher_dims={"video": 4, "geometry": 3})
        out = dataset.teachers(dataset.records[1])
        torch.testing.assert_close(out["teacher_targets"]["video"], torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
        self.assertTrue(out["teacher_masks"]["video"].item())
        self.assertFalse(out["teacher_masks"]["geometry"].item())  # no geometry input: masked, zeros
        self.assertEqual(out["teacher_targets"]["geometry"].shape, (1, 3))
        missing = dataset.teachers(dataset.records[3])
        self.assertFalse(missing["teacher_masks"]["video"].item())
        torch.save(torch.zeros(5), path)
        with self.assertRaises(ValueError):
            dataset.teachers(dataset.records[0])

    def test_vggt_preprocess_crop_mode(self):
        views = [Image.new("RGB", (644, 476)), Image.new("RGB", (644, 476))]
        self.assertEqual(tuple(vggt_preprocess(views).shape), (2, 3, 378, 518))
        tall = vggt_preprocess([Image.new("RGB", (476, 644))])
        self.assertEqual(tuple(tall.shape), (1, 3, 518, 518))  # height centre-cropped


if __name__ == "__main__":
    unittest.main()
