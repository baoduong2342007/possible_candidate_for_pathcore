"""Checks for serialization, metric definitions, and runner/lock integration."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from study.__main__ import locked_choices, valid_records
from study.bank import Bank, fit_bank
from study.metrics import calibrate, evaluate
from study.protocol import GRID, Variant
from study.report import report
from study.runner import run_category


class FeatureFixture:
    device = "cpu"

    def get(self, name, samples, source, split):
        # Positional variation permits nontrivial score maps without loading a model.
        generator = np.random.default_rng({"build": 2, "probe": 3, "calibration": 4, "test": 5}[split])
        return generator.normal(size=(len(samples), GRID, GRID, 5)).astype(np.float32)


def write_fixture(root, phase, category):
    base = root / category
    for index in range(6):
        write_image(base / "train" / "good" / f"{index:03d}.png", index)
    if phase == "external":
        for index in range(2):
            write_image(base / "validation" / "good" / f"{index:03d}.png", index + 10)
        test = base / "test_public"
        gt = test / "ground_truth"
        bad = "bad"
    else:
        test = base / "test"
        gt = base / "ground_truth"
        bad = "scratch"
    write_image(test / "good" / "000.png", 20)
    write_image(test / bad / "000.png", 21)
    mask = np.zeros((40, 50), np.uint8)
    mask[5, 9] = 255
    mask[6, 10] = 255
    write_image(gt / bad / "000_mask.png", mask)


def write_image(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.full((40, 50), pixels, np.uint8) if np.isscalar(pixels) else pixels
    Image.fromarray(values).save(path)


class StudyChecks(unittest.TestCase):
    def test_disk_bytes_and_exact_distance(self):
        rng = np.random.default_rng(30)
        patches = rng.normal(size=(128, 5)).astype(np.float32)
        queries = rng.normal(size=(30, 5)).astype(np.float32)
        for codec in ("fp32", "fp16", "int8", "int4"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bank.bin"
                bank = fit_bank(patches, "random", codec, 213, 17)
                bank.save(path)
                copy = Bank.load(path)
                self.assertEqual(copy.nbytes, path.stat().st_size)
                self.assertLessEqual(copy.nbytes, 213)
                wanted = np.linalg.norm(queries[:, None] - copy.vectors()[None], axis=-1).min(axis=1)
                np.testing.assert_allclose(copy.prepare("cpu")(queries), wanted, rtol=1e-6)

    def test_primary_uses_component_average_and_strict_threshold(self):
        background = np.array([[0, 1, 2], [3, 4, 5]], np.float32)
        self.assertEqual(calibrate([background], 1 / 3), 3)
        scores = np.zeros((40, 50), np.float32)
        mask = np.zeros_like(scores, dtype=bool)
        mask[9, 10] = mask[10, 11] = True
        scores[9, 10] = 2
        scores[10, 11] = 1
        metrics, components = evaluate([scores, scores], [mask, np.zeros_like(mask)],
                                       ["defect", "normal"], 1.0, cutoff=.05)
        self.assertEqual(metrics["small_pro"], .5)
        self.assertEqual(metrics["normal_fpr"], 1 / 2000)
        self.assertEqual(len(components), 1)
        self.assertEqual(components[0]["area"], 2)

    def test_external_layout_and_two_seed_runner_report(self):
        specs = [Variant("cnn", "full", "fp32"), Variant("cnn", "random", "fp16", 32768)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            out = Path(directory) / "results"
            write_fixture(root, "external", "can")
            run_category(root, out, "external", "can", (13, 37), specs,
                         "fixture-code", FeatureFixture(), {"device": "cpu"})
            want = {("can", seed, spec.name): spec for seed in (13, 37) for spec in specs}
            with patch("study.__main__.expected", return_value=want):
                records = valid_records(out, "external", "locked", "fixture-code", verify_files=True)
            full = records["can", 13, "cnn__full__fp32"]
            self.assertEqual(full["bank_file"], records["can", 37, "cnn__full__fp32"]["bank_file"])
            self.assertEqual(full["metrics"]["n_small_components"], 1)
            directory = report(out, "external", records=records)
            self.assertTrue((directory / "small_pro_by_budget.png").is_file())
            self.assertTrue((directory / "decision.json").is_file())
            bank_file = out / full["bank_file"]
            with bank_file.open("ab") as stream:
                stream.write(b"tamper")
            with (patch("study.__main__.expected", return_value=want),
                  self.assertRaisesRegex(ValueError, "size or digest")):
                valid_records(out, "external", "locked", "fixture-code", verify_files=True)

    def test_holdout_requires_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Freeze"):
                locked_choices(Path(directory), "fixture-code")


if __name__ == "__main__":
    unittest.main()
