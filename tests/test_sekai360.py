"""验证公开片单、五组配对和相机模块的加载约定，不依赖完整模型或 GPU。"""
import importlib.util
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adapters import check_pair, temporal_loss
from camera import half_distance
from compare import RESULTS, SCOPES, load_paired, pair, read_rows, speed_ok, summarize
from settings import digest, read_toml
from train import training_arguments


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(ROOT / "reference/sekai360.csv")
        cls.test = [r for r in cls.rows if r["split"] == "test"]
        cls.groups = load_paired()

    def test_split_and_prompts(self):
        self.assertEqual(Counter((r["split"], r["kind"]) for r in self.rows),
                         {("train", "walking"): 228, ("train", "drone"): 132,
                          ("test", "walking"): 19, ("test", "drone"): 11})
        self.assertEqual(len({r["clip"] for r in self.rows}), 390)
        self.assertTrue(all(r["prompt"].strip() for r in self.rows))
        self.assertFalse({r["site"] for r in self.test} & {r["site"] for r in self.rows if r["split"] == "train"})
        old = read_rows(ROOT / "reference/splits.csv")
        self.assertFalse({r["clip"] for r in self.test} & {r["clip"] for r in old})

    def test_summary(self):
        expected = read_rows(RESULTS / "summary.csv")
        actual = [r for scope in SCOPES for r in summarize(self.groups, scope)]
        self.assertEqual([int(g["base"]["sample"]) for g in self.groups if not speed_ok(g)], [8, 11, 18, 20, 22])
        for row, stored in zip(actual, expected, strict=True):
            self.assertEqual(row.keys(), stored.keys())
            for key in row:
                if key in ("arm", "scope"):
                    self.assertEqual(row[key], stored[key])
                else:
                    self.assertAlmostEqual(row[key], float(stored[key]), places=10)

    def test_reject_unpaired_conditions(self):
        scores = read_rows(RESULTS / "per_video.csv")
        originals = read_rows(RESULTS / "calibration.csv")
        half = read_rows(RESULTS / "half_distance.csv")
        self.assertEqual([r["sample"] for r in half], ["17", "30"])
        for altered in (scores[1:], scores + [scores[0]], scores + half,
                        [dict(scores[0], generation_seed="99"), *scores[1:]]):
            with self.assertRaises(ValueError):
                pair(originals, altered, self.test)

    def test_half_translation_with_nonzero_origin(self):
        rotation = np.array([np.eye(3), [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]])
        centers = np.array([[2, 1, 3], [4, 3, 7]], float)[..., None]
        rows = np.zeros((2, 19))
        rows[:, 7:] = np.concatenate([rotation, -rotation @ centers], axis=2).reshape(2, 12)
        result = half_distance(rows)[:, 7:].reshape(2, 3, 4)
        np.testing.assert_array_equal(result[:, :, :3], rotation)
        np.testing.assert_allclose(-np.linalg.solve(rotation, result[:, :, 3:]),
                                   (centers + centers[:1]) / 2)


class TrainingTest(unittest.TestCase):
    def test_branches(self):
        source = read_toml(ROOT / "reference/sources.toml")["videox"]
        recipe = read_toml(ROOT / "reference/sekai360.toml")
        for arm, overrides in recipe["variants"].items():
            config = recipe["train"] | overrides
            args = SimpleNamespace(arm=arm, steps=None, learning_rate=None, seed=None,
                                   model="models", data="data", metadata="train.json", out="runs", low_vram=False)
            argv, steps = training_arguments(dict(recipe, train=config), source, args)
            self.assertEqual(steps * config["world_size"], 1080)
            self.assertEqual(steps, 3 * config["checkpoint_every"])
            self.assertEqual("--use_peft_lora" in argv, arm != "control_adapter")
            self.assertEqual("control_adapter." in argv, arm == "control_adapter")
            self.assertEqual(config["text_drop_ratio"], 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "需要 PyTorch")
    def test_first_frame_excluded_from_temporal_loss(self):
        import torch

        target = torch.zeros(1, 1, 3, 1, 1)
        noise = torch.tensor([20., 2., 5.]).reshape_as(target)
        mask = torch.tensor([0, 1, 1]).reshape_as(target)
        loss = temporal_loss(noise, torch.ones_like(target), torch.tensor(1.), target, mask)
        self.assertAlmostEqual(loss.item(), 2.0)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                         "需要 PyTorch 和 safetensors")
    def test_staged_pair_uses_frozen_camera(self):
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "staged.safetensors"
            camera = Path(tmp) / "camera.safetensors"
            camera.write_bytes(b"test camera")
            save_file({"test": torch.ones(1)}, str(path),
                      metadata={"arm": "staged", "frozen_camera_sha256": digest(camera)})
            check_pair(path, camera)
            for wrong in (None, path):
                with self.assertRaises(ValueError):
                    check_pair(path, wrong)


if __name__ == "__main__":
    unittest.main()
