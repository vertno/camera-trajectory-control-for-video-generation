"""用小例子检查几处会悄悄改变实验结论的约定。"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from camera import compare, frame_indices, read_camera_rows, relative, sample_for_scoring, save_camera_rows, sekai_rows
from summarize import summarize


class GeometryTest(unittest.TestCase):
    def test_video_and_pose_use_same_instants(self):
        indices = frame_indices(121, 30, 24)
        np.testing.assert_array_equal(indices[:7], [0, 1, 3, 4, 5, 6, 8])
        self.assertEqual(indices[-1], 150)
        np.testing.assert_array_equal(sample_for_scoring(121, 41), np.arange(0, 121, 3))

    def test_sampling_includes_last_frame(self):
        with self.assertRaises(ValueError):
            sample_for_scoring(121, 42)

    def test_camera_direction_header_and_static_condition(self):
        c2w = np.repeat(np.eye(4)[None], 5, axis=0)
        c2w[:, 0, 3] = [3, 4, 6, 8, 9]
        with tempfile.TemporaryDirectory() as folder:
            src, txt = Path(folder) / "poses.npz", Path(folder) / "poses.txt"
            np.savez(src, extrinsic=c2w, intrinsic=np.diag([0.5, 0.9, 1.0]))
            rows = sekai_rows(src, np.array([0, 2, 4]))
            np.testing.assert_array_equal(rows[:, 10], [-3, -6, -9])
            save_camera_rows(txt, rows)
            np.testing.assert_allclose(read_camera_rows(txt), rows)
            text = txt.read_text(encoding="ascii")
            self.assertTrue(text.startswith("\n"))
            txt.write_text(text.lstrip("\n"), encoding="ascii")
            with self.assertRaises(ValueError):
                read_camera_rows(txt)
        target = rows[:, 7:].reshape(-1, 3, 4)
        score = compare(target, np.repeat(target[0:1], len(target), axis=0))
        self.assertAlmostEqual(score["nrmse"], 1.0)

    def test_translation_keeps_direction_but_fits_one_scale(self):
        target = np.repeat(np.eye(4)[None], 3, axis=0)
        target[:, 0, 3] = [0, -1, -2]
        longer = target.copy()
        longer[:, 0, 3] *= 2
        score = compare(target, longer)
        self.assertAlmostEqual(score["nrmse"], 0.0)
        self.assertAlmostEqual(score["fitted_scale"], 0.5)
        longer[:, 0, 3] *= -1
        self.assertAlmostEqual(compare(target, longer)["nrmse"], 1.0)
        with self.assertRaises(ValueError):
            compare(np.repeat(target[0:1], 3, axis=0), target)

    def test_first_camera_removes_world_origin_and_orientation(self):
        c2w = np.repeat(np.eye(4)[None], 3, axis=0)
        c2w[:, :3, 3] = [[0, 0, 0], [1, 2, 0], [3, 1, 0]]
        world = np.array([[0, -1, 0, 3], [1, 0, 0, -1], [0, 0, 1, 4], [0, 0, 0, 1]])
        truth, moved = np.linalg.inv(c2w), np.linalg.inv(world @ c2w)
        np.testing.assert_allclose(relative(truth), relative(moved), atol=1e-10)
        self.assertAlmostEqual(compare(truth, moved)["rotation_deg_mean"], 0.0)


class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "results/per_video.csv").open(encoding="utf-8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_paired_test_result(self):
        result = summarize(self.rows)
        self.assertEqual((len(self.rows), result["clips"], result["improved"]), (72, 12, 9))
        self.assertAlmostEqual(result["moving"], 0.2716078998365501)
        self.assertAlmostEqual(result["static"], 0.5845425104467151)
        self.assertAlmostEqual(result["relative_reduction_pct"], 24.06571788042267)

    def test_duplicate_and_incomplete_pairs(self):
        test = [row for row in self.rows if row["split"] == "test"]
        for rows in (test[1:], [*test, test[0]]):
            with self.assertRaises(ValueError):
                summarize(rows)
        dev = summarize(self.rows, split="dev")
        self.assertEqual(dev["clips"], 4)
        self.assertIsNone(dev["static"])

    def test_no_site_in_two_splits(self):
        with (ROOT / "reference/splits.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len({r["clip"] for r in rows}), 136)
        self.assertEqual([sum(r["split"] == s for r in rows) for s in ("train", "dev", "test")], [120, 4, 12])
        for site in {r["site"] for r in rows}:
            self.assertEqual(len({r["split"] for r in rows if r["site"] == site}), 1)


if __name__ == "__main__":
    unittest.main()
