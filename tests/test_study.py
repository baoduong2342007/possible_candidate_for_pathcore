"""Checks for serialization, metric definitions, and runner/lock integration."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from study.__main__ import locked_choices, valid_records
from study.bank import Bank, fit_bank
from study.data import normal_splits, test_split
from study.audit import category_counts
from study.metrics import calibrate, calibration, evaluate
from study.protocol import BUDGETS, CATEGORIES, GRID, SEGMENT_SUITE, Variant, variants
from study.report import _decision, _t_lower, report
from study.runner import NativeMaps, run_category


class FeatureFixture:
    device = "cpu"

    def get(self, name, samples, source, split):
        # Positional variation permits nontrivial score maps without loading a model.
        generator = np.random.default_rng({"build": 2, "probe": 3, "calibration": 4, "test": 5}[split])
        return generator.normal(size=(len(samples), GRID, GRID, 5)).astype(np.float32)


def write_fixture(root, phase, category):
    mask = np.zeros((40, 50), np.uint8)
    mask[5, 9] = 255
    mask[6, 10] = 255
    if phase == "visa":
        csv_path = root / "split_csv" / "1cls.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for index in range(6):
            rel = f"{category}/Data/Images/Normal/{index:04d}.png"
            write_image(root / rel, index)
            rows.append((category, "train", "normal", rel, ""))
        normal_test = f"{category}/Data/Images/Normal/test_0000.png"
        bad_test = f"{category}/Data/Images/Anomaly/0000.png"
        bad_mask = f"{category}/Data/Masks/Anomaly/0000.png"
        write_image(root / normal_test, 20)
        write_image(root / bad_test, 21)
        write_image(root / bad_mask, mask)
        rows.append((category, "test", "normal", normal_test, ""))
        rows.append((category, "test", "anomaly", bad_test, bad_mask))
        exists = csv_path.is_file()
        with csv_path.open("a" if exists else "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if not exists:
                writer.writerow(["object", "split", "label", "image", "mask"])
            writer.writerows(rows)
        return
    if phase == "ksdd2":
        for index in range(6):
            write_image(root / "train" / f"{index:03d}.png", index)
            write_image(root / "train" / f"{index:03d}_GT.png", 0)
        # Positive training samples must be ignored by normal_splits.
        for index in range(6, 8):
            write_image(root / "train" / f"{index:03d}.png", index + 30)
            write_image(root / "train" / f"{index:03d}_GT.png", mask)
        write_image(root / "train" / "006 (copy).png", 36)
        write_image(root / "train" / "006_GT (copy).png", mask)
        write_image(root / "test" / "000.png", 20)
        write_image(root / "test" / "000_GT.png", 0)
        write_image(root / "test" / "001.png", 21)
        write_image(root / "test" / "001_GT.png", mask)
        return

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
    write_image(gt / bad / "000_mask.png", mask)


def decision_fixture(spec, categories=5, reference_pro=0.5):
    """Build _decision inputs with constant category deltas; spec maps budget -> (variant, delta)."""
    cnn_full = "cnn__full__fp32"
    lock = {"budgets": list(BUDGETS),
            "choices": {str(b): spec[b][0] if b in spec else None for b in BUDGETS}}
    grouped, pair_summary, pair_categories = {}, {}, []
    for budget, (variant, delta) in spec.items():
        grouped[variant] = [{"backbone": "cnn", "artifact_bytes": budget, "bank_bytes": budget}]
        pair_summary[variant, cnn_full, "small_pro"] = {
            "reference_macro": reference_pro, "candidate_macro": reference_pro + delta, "delta": delta,
        }
        pair_summary[variant, cnn_full, "small_aupro"] = {
            "reference_macro": .5, "candidate_macro": .5 + delta, "delta": delta,
        }
        pair_summary[variant, cnn_full, "normal_fpr"] = {
            "paired_categories": categories, "reference_macro": .01, "candidate_macro": .01, "delta": 0.0,
        }
        for category in CATEGORIES["visa"][:categories]:
            for metric in ("small_pro", "small_aupro"):
                pair_categories.append({
                    "variant": variant, "reference": cnn_full, "metric": metric,
                    "category": category, "delta": delta, "delta_hist_lower": delta,
                })
    return lock, grouped, pair_summary, pair_categories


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

    def test_calibration_uses_exact_native_pixel_order_on_repeated_columns(self):
        grid = np.zeros((GRID, GRID), np.float32)
        grid[:, 2] = 1
        native = NativeMaps([grid], [(1024, 2048)])
        values = native[0].ravel()
        kth = values.size - int(values.size * .01) - 1
        threshold, achieved = calibration(native)
        self.assertEqual(threshold, np.partition(values, kth)[kth])
        self.assertEqual(achieved, np.mean(values > threshold))
        self.assertLessEqual(achieved, .01)
        self.assertGreater(achieved, .008)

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
            self.assertGreater(full["runtime_memory"]["bank_decoded_fp32_bytes"], 0)
            self.assertIsNotNone(full["runtime_memory"]["process_peak_rss_bytes"])
            directory = report(out, "external", records=records)
            self.assertTrue((directory / "small_pro_by_budget.png").is_file())
            self.assertTrue((directory / "decision.json").is_file())
            bank_file = out / full["bank_file"]
            with bank_file.open("ab") as stream:
                stream.write(b"tamper")
            with (patch("study.__main__.expected", return_value=want),
                  self.assertRaisesRegex(ValueError, "size or digest")):
                valid_records(out, "external", "locked", "fixture-code", verify_files=True)

    def test_resume_repairs_missing_maps_and_verify_rejects_mixed_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, out = root / "data", root / "results"
            write_fixture(data, "external", "can")
            full = Variant("cnn", "full", "fp32")
            env = {"device": "cpu", "batch_size": 1}
            run_category(data, out, "external", "can", (13,), [full], "fixture", FeatureFixture(), env)
            maps = out / "external" / "can" / "13" / f"{full.name}.maps.npz"
            maps.unlink()
            run_category(data, out, "external", "can", (13,), [full], "fixture", FeatureFixture(), env)
            self.assertTrue(maps.is_file())
            run_category(data, out, "external", "can", (37,), [full], "fixture",
                         FeatureFixture(), {**env, "batch_size": 2})
            with patch("study.__main__.expected", return_value={("can", s, full.name): full for s in (13, 37)}):
                with self.assertRaisesRegex(ValueError, "different runtime"):
                    valid_records(out, "external", "locked", "fixture", verify_files=True)

    def test_holdout_requires_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Freeze"):
                locked_choices(Path(directory), "fixture-code")

    def test_legacy_uses_disjoint_internal_probe_from_same_build_pool(self):
        specs = [Variant("cnn", "full", "fp32"), Variant("cnn", "supported_tail", "fp16", 65536)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            out = Path(directory) / "results"
            write_fixture(root, "holdout", "capsule")
            run_category(root, out, "holdout", "capsule", (13,), specs,
                         "fixture-code", FeatureFixture(), {"device": "cpu"})
            want = {("capsule", 13, spec.name): spec for spec in specs}
            with patch("study.__main__.expected", return_value=want):
                records = valid_records(out, "holdout", "all", "fixture-code", verify_files=True)
            legacy = records["capsule", 13, "cnn__supported_tail__fp16__65536"]
            full = records["capsule", 13, "cnn__full__fp32"]
            self.assertEqual(legacy["normal_digest"], full["normal_digest"])
            self.assertLessEqual(legacy["bank_bytes"], 65536)

    def test_decision_requires_same_backbone_noninferiority(self):
        candidate = "fusion__emeans_soft__int8__32768"
        own_full = "fusion__full__fp32"
        cnn_full = "cnn__full__fp32"
        lock = {
            "budgets": list(BUDGETS),
            "choices": {str(b): candidate if b == BUDGETS[0] else None for b in BUDGETS},
        }
        grouped = {candidate: [{"backbone": "fusion", "artifact_bytes": BUDGETS[0], "bank_bytes": BUDGETS[0]}]}
        pair_summary = {
            (candidate, cnn_full, "small_pro"): {
                "reference_macro": 0.50, "candidate_macro": 0.50, "delta": 0.0,
            },
            (candidate, cnn_full, "small_aupro"): {
                "reference_macro": 0.50, "candidate_macro": 0.50, "delta": 0.0,
            },
            (candidate, cnn_full, "normal_fpr"): {
                "paired_categories": 5, "reference_macro": 0.01, "candidate_macro": 0.01, "delta": 0.0,
            },
            (candidate, own_full, "small_pro"): {
                "reference_macro": 0.60, "candidate_macro": 0.50, "delta": -0.10,
            },
            (candidate, own_full, "small_aupro"): {
                "reference_macro": 0.60, "candidate_macro": 0.50, "delta": -0.10,
            },
            (candidate, own_full, "normal_fpr"): {
                "paired_categories": 5, "reference_macro": 0.01, "candidate_macro": 0.01, "delta": 0.0,
            },
        }
        pair_categories = []
        for cat in CATEGORIES["holdout"][:5]:
            for metric, ref, delta in (
                ("small_pro", cnn_full, 0.0), ("small_aupro", cnn_full, 0.0),
                ("small_pro", own_full, -0.10), ("small_aupro", own_full, -0.10),
            ):
                pair_categories.append({
                    "variant": candidate, "reference": ref, "metric": metric,
                    "category": cat, "delta": delta, "delta_hist_lower": delta,
                })
        decision = _decision(lock, grouped, pair_summary, pair_categories, "holdout")
        first = decision["budgets"][0]
        self.assertTrue(first["gates"]["noninferiority_margin"])
        self.assertTrue(first["gates"]["small_aupro_noninferiority"])
        self.assertFalse(first["gates"]["same_backbone_noninferiority_margin"])
        self.assertFalse(first["gates"]["same_backbone_small_aupro_noninferiority"])
        self.assertEqual(first["status"], "does_not_qualify")

    def test_decision_rejects_when_threshold_free_small_aupro_drops(self):
        candidate = "cnn__greedy__int4__32768"
        cnn_full = "cnn__full__fp32"
        lock = {
            "budgets": list(BUDGETS),
            "choices": {str(b): candidate if b == BUDGETS[0] else None for b in BUDGETS},
        }
        grouped = {candidate: [{"backbone": "cnn", "artifact_bytes": BUDGETS[0], "bank_bytes": BUDGETS[0]}]}
        pair_summary = {
            (candidate, cnn_full, "small_pro"): {
                "reference_macro": 0.50, "candidate_macro": 0.50, "delta": 0.0,
            },
            (candidate, cnn_full, "small_aupro"): {
                "reference_macro": 0.50, "candidate_macro": 0.42, "delta": -0.08,
            },
            (candidate, cnn_full, "normal_fpr"): {
                "paired_categories": 5, "reference_macro": 0.01, "candidate_macro": 0.019, "delta": 0.009,
            },
        }
        pair_categories = [
            {"variant": candidate, "reference": cnn_full, "metric": metric, "category": cat,
             "delta": delta, "delta_hist_lower": delta}
            for cat in CATEGORIES["holdout"][:5]
            for metric, delta in (("small_pro", 0.0), ("small_aupro", -0.08))
        ]
        decision = _decision(lock, grouped, pair_summary, pair_categories, "holdout")
        first = decision["budgets"][0]
        self.assertTrue(first["gates"]["noninferiority_margin"])
        self.assertFalse(first["gates"]["small_aupro_noninferiority"])
        self.assertEqual(first["status"], "does_not_qualify")
        for row in pair_categories:
            if row["metric"] == "small_aupro":
                row["delta"] = 0.0
        decision = _decision(lock, grouped, pair_summary, pair_categories, "holdout")
        self.assertEqual(decision["budgets"][0]["status"], "aupro_resolution_limited")

    def test_t_bound_matches_hand_computation(self):
        deltas = [0.01, 0.02, 0.03, 0.04, 0.05]
        spread = np.std(deltas, ddof=1) / np.sqrt(len(deltas))
        self.assertAlmostEqual(_t_lower(deltas, 0.05), 0.03 - 2.131846786 * spread, places=9)
        self.assertIsNone(_t_lower([0.01], 0.05))

    def test_fixed_sequence_stops_at_first_failure_and_minimum_is_monotone(self):
        spec = {
            BUDGETS[3]: ("cnn__greedy__fp16__2097152", 0.0),
            BUDGETS[2]: ("cnn__greedy__fp16__524288", -0.10),
            BUDGETS[1]: ("cnn__greedy__fp16__131072", 0.0),
            BUDGETS[0]: ("cnn__greedy__fp16__32768", 0.0),
        }
        decision = _decision(*decision_fixture(spec), "holdout")
        by_budget = {row["budget_bytes"]: row for row in decision["budgets"]}
        self.assertEqual(by_budget[BUDGETS[3]]["status"], "qualifies")
        self.assertEqual(by_budget[BUDGETS[2]]["status"], "does_not_qualify")
        for budget in BUDGETS[:2]:
            self.assertEqual(by_budget[budget]["status"], "not_tested_after_stop")
            self.assertEqual(by_budget[budget]["unadjusted_status"], "qualifies")
        self.assertEqual(decision["minimum_qualifying_budget"], BUDGETS[3])
        self.assertEqual([row["budget_bytes"] for row in decision["budgets"]], sorted(BUDGETS))
        external = _decision(*decision_fixture({b: (v, 0.0) for b, (v, _) in spec.items()}), "external")
        self.assertEqual(external["minimum_qualifying_budget"], BUDGETS[0])

    def test_missing_categories_and_weak_baseline_are_not_compression_failures(self):
        spec = {BUDGETS[0]: ("cnn__greedy__fp16__32768", 0.0)}
        sparse = _decision(*decision_fixture(spec, categories=1), "ksdd2")
        self.assertEqual(sparse["budgets"][0]["status"], "insufficient_data")
        weak = _decision(*decision_fixture(spec, reference_pro=0.1), "holdout")
        self.assertEqual(weak["budgets"][0]["status"], "baseline_below_floor")
        self.assertIsNone(weak["minimum_qualifying_budget"])

    def test_ladder_references_precede_candidates_with_distinct_names(self):
        matrix = variants("dev", SEGMENT_SUITE)
        names = [v.name for v in matrix]
        self.assertEqual(len(names), len(set(names)))
        for name in ("fusion__pca_full__fp32__pca32", "fusion__pool_full__fp32__pca32",
                     "fusion__pca_full__fp32__pca64", "fusion__pool_full__fp32__raw"):
            self.assertIn(name, names)
        first_candidate = next(i for i, v in enumerate(matrix) if v.budget is not None)
        self.assertTrue(all(v.budget is None for v in matrix[:first_candidate]))
        self.assertTrue(all(v.budget is not None for v in matrix[first_candidate:]))

    def test_audit_counts_images_and_component_strata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_fixture(root, "holdout", "capsule")
            row = category_counts(root, "capsule", "holdout")
        self.assertEqual((row["build_images"], row["calibration_images"]), (4, 2))
        self.assertEqual((row["test_normal_images"], row["test_defect_images"]), (1, 1))
        self.assertEqual((row["small_components"], row["medium_components"], row["large_components"]), (1, 0, 0))
        self.assertEqual(row["subcell_components"], 1)

    def test_aupro_histogram_bounds_are_tight(self):
        rng = np.random.default_rng(3)
        scores = rng.normal(1.0, 0.05, size=(64, 64)).astype(np.float32)
        mask = np.zeros(scores.shape, bool)
        mask[10:12, 10:12] = True
        scores[mask] += 0.2
        normal = rng.normal(1.0, 0.05, size=(64, 64)).astype(np.float32)

        def gap():
            metrics, _ = evaluate([scores, normal], [mask, np.zeros_like(mask)],
                                  ["defect", "normal"], 1.2, cutoff=.05)
            return metrics["aupro_hist_upper"] - metrics["aupro_hist_lower"]

        fine = gap()
        with patch("study.metrics.PIXEL_SCORE_SHIFT", 16), patch("study.metrics.PIXEL_SCORE_BINS", 1 << 16):
            coarse = gap()
        self.assertLess(fine, 2e-3)
        self.assertLess(fine * 8, coarse)

    def test_feature_store_records_and_aggregates_encoder_stats(self):
        import torch
        from study.data import Sample
        from study.features import FeatureStore, GRID

        class DummyEncoder:
            def __init__(self, name, device):
                size = 8 if name == "cnn" else 4
                self.model = torch.nn.Linear(size, 384)
                self.param_count = sum(p.numel() for p in self.model.parameters())
                self.param_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())

            def __call__(self, samples):
                return np.zeros((len(samples), GRID, GRID, 384), dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            img = root / "sample.png"
            write_image(img, 10)
            samples = [Sample(img, "sample.png")]
            store = FeatureStore(root / "cache", "cpu", 1, {"device": "cpu"})
            with patch("study.features.Encoder", side_effect=DummyEncoder):
                store.get("cnn", samples, [("sample.png", "abc")], "build")
                store.get("vit", samples, [("sample.png", "abc")], "build")
            cnn_stats = store.backbone_stats("cnn")
            vit_stats = store.backbone_stats("vit")
            fusion_stats = store.backbone_stats("fusion")
            self.assertEqual(
                fusion_stats["encoder_param_bytes"],
                cnn_stats["encoder_param_bytes"] + vit_stats["encoder_param_bytes"],
            )
            # Re-read from disk cache without instantiating Encoder again.
            reloaded = FeatureStore(root / "cache", "cpu", 1, {"device": "cpu"})
            reloaded.get("cnn", samples, [("sample.png", "abc")], "build")
            self.assertEqual(reloaded.backbone_stats("cnn")["encoder_param_bytes"], cnn_stats["encoder_param_bytes"])

    def test_visa_csv_and_converted_layouts_run_and_report(self):
        specs = [Variant("cnn", "full", "fp32"), Variant("cnn", "random", "fp16", 32768)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "visa_raw"
            out = Path(directory) / "results"
            write_fixture(root, "visa", "candle")
            run_category(root, out, "visa", "candle", (13,), specs,
                         "fixture-code", FeatureFixture(), {"device": "cpu"})
            want = {("candle", 13, spec.name): spec for spec in specs}
            with patch("study.__main__.expected", return_value=want):
                records = valid_records(out, "visa", "locked", "fixture-code", verify_files=True)
            report_dir = report(out, "visa", records=records)
            self.assertTrue((report_dir / "decision.json").is_file())

            converted = Path(directory) / "visa_pytorch"
            for index in range(6):
                write_image(converted / "pcb1" / "train" / "good" / f"{index:03d}.png", index)
            write_image(converted / "pcb1" / "test" / "good" / "000.png", 20)
            write_image(converted / "pcb1" / "test" / "anomaly" / "000.png", 21)
            mask = np.zeros((40, 50), np.uint8)
            mask[3, 4] = 1
            write_image(converted / "pcb1" / "ground_truth" / "anomaly" / "000.png", mask)
            groups, _ = normal_splits(converted, "pcb1", "visa")
            tests = test_split(converted, "pcb1", "visa")
            self.assertEqual(len(groups["build"]) + len(groups["calibration"]), 6)
            self.assertEqual(sum(s.mask is not None for s in tests), 1)

    def test_ksdd2_filters_positive_training_images_and_runs(self):
        specs = [Variant("cnn", "full", "fp32"), Variant("cnn", "random", "fp16", 32768)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ksdd2"
            out = Path(directory) / "results"
            write_fixture(root, "ksdd2", "surface")
            groups, _ = normal_splits(root, "surface", "ksdd2")
            train_ids = {s.image_id for split in groups.values() for s in split}
            self.assertEqual(len(train_ids), 6)
            self.assertNotIn("train/006.png", train_ids)
            self.assertNotIn("train/007.png", train_ids)
            run_category(root, out, "ksdd2", "surface", (13,), specs,
                         "fixture-code", FeatureFixture(), {"device": "cpu"})
            want = {("surface", 13, spec.name): spec for spec in specs}
            with patch("study.__main__.expected", return_value=want):
                records = valid_records(out, "ksdd2", "locked", "fixture-code", verify_files=True)
            report_dir = report(out, "ksdd2", records=records)
            self.assertIn("single-domain", (report_dir / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
