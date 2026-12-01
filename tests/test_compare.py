"""Check the common comparison route using only synthetic score maps."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from study.compare import compare, reference_provenance, score_map
from study.data import digest, image_shape, normal_splits, test_split as load_test_split
from study.protocol import PROTOTYPE_SEARCH, SEEDS, Variant
from study.runner import run_category
from study.trace import canonical_hash, write_json
from test_study import FeatureFixture, write_fixture


class ComparisonChecks(unittest.TestCase):
    def test_native_map_and_matched_bytes_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            filename = root / "view.v2.npy"
            np.save(filename, np.zeros((5, 7), np.float32))
            self.assertEqual(score_map(root, "view.v2.png", (5, 7)).shape, (5, 7))
            with self.assertRaisesRegex(ValueError, "native shape"):
                score_map(root, "view.v2.png", (7, 5))
            np.save(filename, np.zeros((5, 7), np.uint8))
            with self.assertRaisesRegex(ValueError, "floating-point"):
                score_map(root, "view.v2.png", (5, 7))
            artifact = root / "bank"
            artifact.write_bytes(b"bank")
            manifest = root / "provenance.json"
            inputs = {"build": [("build/good.png", "train")],
                      "calibration": [("view.v2.png", "cal")], "test": []}
            settings = {"seed": 13, "lock_sha256": "lock"}
            entry = {"fit_ids": ["build/good.png"], "artifact_files": {"bank": digest(artifact)},
                     "inputs_sha256": canonical_hash(inputs), "map_sha256": {"view.v2.png": digest(filename)}}
            payload = {"version": 2, "settings": settings, "categories": {"can": entry}}
            write_json(manifest, payload)
            report = reference_provenance(root, "can", inputs, "matched-bytes", settings, 4)
            self.assertTrue(report["declared_same_build_ids"])
            self.assertEqual(report["reference_artifact_bytes"], 4)
            with self.assertRaisesRegex(ValueError, "within 3 bytes"):
                reference_provenance(root, "can", inputs, "matched-bytes", settings, 3)
            with self.assertRaisesRegex(ValueError, "does not match"):
                reference_provenance(root, "can", inputs, "matched-bytes", {"seed": 37}, 4)
            np.save(filename, np.ones((5, 7), np.float32))
            with self.assertRaisesRegex(ValueError, "map changed"):
                reference_provenance(root, "can", inputs, "matched-bytes", settings, 4)
            entry["fit_ids"] = ["view.v2.png"]
            write_json(manifest, payload)
            with self.assertRaisesRegex(ValueError, "calibration or test"):
                reference_provenance(root, "can", inputs, "native", settings, 4)

    def test_fixed_reference_compares_same_images_and_sizes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, study, maps, out = [root / component for component in ("data", "study", "maps", "out")]
            write_fixture(data, "external", "can")
            mask_path = data / "can/test_public/ground_truth/bad/000_mask.png"
            with Image.open(mask_path) as existing:
                mask = np.array(existing)
            mask[14:16, 20:22] = 255
            mask[20:25, 32:37] = 255
            Image.fromarray(mask).save(mask_path)
            candidate = Variant("cnn", "random", "fp16", 65536)
            specs = [Variant("cnn", "full", "fp32"), candidate]
            run_category(data, study, "external", "can", SEEDS, specs, "fixture",
                         FeatureFixture(), {"device": "cpu"})
            normal, _ = normal_splits(data, "can", "external")
            for sample in [*normal["calibration"], *load_test_split(data, "can", "external")]:
                path = (maps / sample.image_id).with_suffix(".npy")
                path.parent.mkdir(parents=True, exist_ok=True)
                values = np.zeros(image_shape(sample), np.float32)
                if sample.mask:
                    values[5, 9] = values[6, 10] = 1
                np.save(path, values)
            write_json(study / "lock.json", {"choices": {"65536": candidate.name}, "lock_sha256": "fixture"})
            expected = {("can", seed, v.name): v for seed in SEEDS for v in specs}
            with (patch("study.compare.locked_choices", return_value=[candidate.name]),
                  patch("study.compare.implementation_digest", return_value="fixture"),
                  patch("study.compare.CATEGORIES", {"external": ("can",)}),
                  patch("study.__main__.expected", return_value=expected)):
                compare(study, data, maps, out, "external", PROTOTYPE_SEARCH, 65536,
                        "frontier", "fixed", "native")
            with (out / "paired_metrics.csv").open(encoding="utf-8", newline="") as file:
                rows = {row["metric"]: row for row in csv.DictReader(file)}
            self.assertEqual(float(rows["small_pro"]["reference_macro"]), 1.0)
            self.assertAlmostEqual(float(rows["pro"]["reference_macro"]), 1 / 3)
            self.assertEqual(rows["small_pro"]["reference_mode"], "fixed")
            self.assertEqual(float(rows["medium_pro"]["reference_macro"]), 0.0)
            self.assertEqual(float(rows["large_pro"]["reference_macro"]), 0.0)
            self.assertTrue((out / "comparison.json").is_file())
