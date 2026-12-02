"""Synthetic checks for prototype support, artifact accounting, and integration."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from study.__main__ import create_lock, locked_choices, valid_records
from study.bank import Bank
from study.protocol import CATEGORIES, GRID, PROTOTYPE_BUDGETS, PROTOTYPE_SEARCH, SEEDS, Variant
from study.protocol import prototype_choices, search_trials, variants, with_ladder
from study.prototype import Projection, PrototypeFit, centre_support, suspicious_centers
from study.report import report
from study.runner import run_category
from test_study import write_fixture


class PrototypeFeatureFixture:
    device = "cpu"

    def get(self, name, samples, source, split):
        rng = np.random.default_rng({"build": 6, "probe": 7, "calibration": 8, "test": 9}[split])
        return rng.normal(size=(len(samples), GRID, GRID, 68)).astype(np.float32)


class PrototypeChecks(unittest.TestCase):
    def test_support_counts_images_and_protects_a_recurring_small_cluster(self):
        patch_counts, image_counts = centre_support(
            np.array([0, 0, 1, 1, 2, 2, 2]), np.array([0, 0, 0, 1, 0, 1, 1]), 3
        )
        np.testing.assert_array_equal(patch_counts, [2, 2, 3])
        np.testing.assert_array_equal(image_counts, [1, 2, 2])
        counts = np.array([2, 2] + [12] * 9 + [20] * 9)
        images = np.array([1, 2] + [3] * 18)
        distances = np.array([10., 11.] + [0.] * 18)
        suspicious, single_image = suspicious_centers(counts, images, distances)
        np.testing.assert_array_equal(np.flatnonzero(suspicious), [0, 1])
        np.testing.assert_array_equal(np.flatnonzero(single_image), [0])

    def test_prototype_lock_keeps_fixed_variants_and_cannot_drive_core(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            mock_dev = {("bottle", 13, "fixture"): {"metrics": {"small_pro": 0.21}}}
            with patch("study.__main__.valid_records", return_value=mock_dev):
                create_lock(out, "fixture", "prototype")
                self.assertEqual(locked_choices(out, "fixture", "prototype"), prototype_choices())
                with self.assertRaisesRegex(ValueError, "different study suite"):
                    locked_choices(out, "fixture")
            lock = json.loads((out / "lock.json").read_text(encoding="utf-8"))
            self.assertEqual(lock["development_suite"], "prototype")

    def test_search_locks_distinct_winners_and_matched_controls_by_budget(self):
        trials = search_trials()
        names = {v.name for v in trials}
        self.assertEqual(len(trials), len(names))
        self.assertFalse(any(v.pca_dim == 128 and v.budget == 65536 for v in trials))
        preferred = {
            65536: Variant("fusion", "emeans_soft", "int4", 65536, pca_dim=32),
            131072: Variant("fusion", "pca_greedy", "fp16", 131072, pca_dim=0),
            262144: Variant("fusion", "emeans_soft", "fp32", 262144, pca_dim=16),
        }
        rows = {}
        for group in CATEGORIES["dev"]:
            for seed in SEEDS:
                for model in ("cnn", "vit", "fusion"):
                    full = Variant(model, "full", "fp32").name
                    rows[group, seed, full] = {
                        "metrics": {"normal_fpr": .01, "small_pro": .30, "small_aupro": .40},
                    }
        for trial in trials:
            best = preferred.get(trial.budget) == trial
            fpr = .03 if trial.budget == PROTOTYPE_BUDGETS[-1] else .01
            for group in CATEGORIES["dev"]:
                for seed in SEEDS:
                    rows[group, seed, trial.name] = {
                        "artifact_bytes": trial.budget,
                        "metrics": {"normal_fpr": fpr, "small_pro": .7 if best else .3, "small_aupro": .40},
                    }
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch("study.__main__.valid_records", return_value=rows):
                create_lock(out, "fixture", PROTOTYPE_SEARCH)
                included = set(locked_choices(out, "fixture", PROTOTYPE_SEARCH))
            saved = json.loads((out / "lock.json").read_text(encoding="utf-8"))
        for budget, winner in preferred.items():
            self.assertEqual(saved["choices"][str(budget)], winner.name)
        self.assertIsNone(saved["choices"]["524288"])
        control = Variant("fusion", "pca_greedy", "int4", 65536, pca_dim=32).name
        self.assertIn(control, included)
        holdout = variants("holdout", PROTOTYPE_SEARCH, included)
        self.assertEqual({v.name for v in holdout if v.budget}, included)
        self.assertLessEqual(len(included), 3 * len(PROTOTYPE_BUDGETS))

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "optional prototype dependency")
    def test_all_selectors_fit_the_same_rows_and_reload(self):
        import faiss

        threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(2)
        self.addCleanup(faiss.omp_set_num_threads, threads)
        features = np.random.default_rng(5).normal(size=(6, 6, 6, 12)).astype(np.float32)
        fit = PrototypeFit(features, 13, dimensions=6)
        selectors = (
            "pca_greedy", "emeans_only", "emeans_greedy", "emeans_hard",
            "emeans_soft_count", "emeans_soft", "lloyd_greedy", "emeans_late",
        )
        with tempfile.TemporaryDirectory() as directory:
            pca, bankfile = [Path(directory) / name for name in ("projection.pca", "memory.bank")]
            fit.projection.save(pca)
            projection = Projection.load(pca)
            for selector in selectors:
                with self.subTest(selector=selector):
                    bank, _ = fit.fit(selector, "int8", 434)
                    bank.save(bankfile)
                    self.assertEqual(bank.count, 28)
                    self.assertLessEqual(pca.stat().st_size + bankfile.stat().st_size, 434)
                    query = features[0, 0]
                    expected = bank.score(fit.projection.transform(query))
                    actual = projection.prepare(Bank.load(bankfile), "cpu")(query)
                    np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "optional prototype dependency")
    def test_runner_records_and_verifies_pca_as_part_of_budget(self):
        import faiss

        threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(2)
        self.addCleanup(faiss.omp_set_num_threads, threads)
        specs = with_ladder([Variant("cnn", "full", "fp32"), Variant("cnn", "pca_greedy", "int8", 12000),
                             Variant("cnn", "emeans_soft", "int8", 12000, pca_dim=0, expansion=2),
                             Variant("cnn", "emeans_soft", "int8", 12000)])
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            out = Path(directory) / "results"
            write_fixture(data, "external", "can")
            run_category(data, out, "external", "can", (13,), specs, "fixture",
                         PrototypeFeatureFixture(), {"device": "cpu"})
            want = {("can", 13, spec.name): spec for spec in specs}
            with patch("study.__main__.expected", return_value=want):
                rows = valid_records(out, "external", "prototype", "fixture", verify_files=True)
                candidate = rows["can", 13, specs[-1].name]
                raw = rows["can", 13, specs[-2].name]
                self.assertNotIn("pca_file", raw)
                self.assertEqual(raw["bank_bytes"], raw["artifact_bytes"])
                self.assertEqual(raw["coverage"]["effective_expansion"], 2)
                self.assertEqual(candidate["artifact_bytes"],
                                 candidate["bank_bytes"] + candidate["pca_bytes"])
                pca_full = rows["can", 13, "cnn__pca_full__fp32__pca64"]
                pool = rows["can", 13, "cnn__pool_full__fp32__pca64"]
                self.assertEqual(pca_full["n_vectors"], 6 * GRID * GRID)
                self.assertEqual(pool["n_vectors"], 6 * GRID * GRID)
                self.assertEqual(candidate["metrics"]["reference_threshold"], pca_full["threshold"])
                self.assertIn("small_pro_at_full_threshold", candidate["metrics"])
                destination = report(out, "external", records=rows)
                comparisons = (destination / "prototype_contrasts.csv").read_text(encoding="utf-8")
                self.assertIn("prototype_coreset_only", comparisons)
                self.assertIn("ladder_selection_quantization", comparisons)
                self.assertIn("ladder_pool", comparisons)
                with (out / candidate["pca_file"]).open("ab") as file:
                    file.write(b"bad")
                with self.assertRaisesRegex(ValueError, "PCA size or digest mismatch"):
                    valid_records(out, "external", "prototype", "fixture", verify_files=True)

    def test_prototype_search_decision_records_clustered_vs_matched_greedy(self):
        clustered = Variant("fusion", "emeans_soft", "int8", 65536, pca_dim=32).name
        matched = Variant("fusion", "pca_greedy", "int8", 65536, pca_dim=32).name
        records = {}
        for category in CATEGORIES["holdout"][:5]:
            for variant, backbone, selector, pro in (
                ("cnn__full__fp32", "cnn", "full", 0.50),
                ("fusion__full__fp32", "fusion", "full", 0.52),
                (clustered, "fusion", "emeans_soft", 0.53),
                (matched, "fusion", "pca_greedy", 0.50),
            ):
                records[category, 13, variant] = {
                    "category": category, "seed": 13, "variant": variant,
                    "backbone": backbone, "selector": selector,
                    "encoding": "fp32" if selector == "full" else "int8",
                    "budget": None if selector == "full" else 65536,
                    "pca_dim": None if selector == "full" else 32,
                    "projection_dim": None if selector == "full" else 32,
                    "expansion": 4, "bank_bytes": 10000, "artifact_bytes": 10000,
                    "n_vectors": 100, "normal_digest": "n", "dataset_digest": "d",
                    "components": [],
                    "metrics": {
                        "small_pro": pro, "normal_fpr": 0.01, "aupro_cutoff": 0.05,
                        "small_aupro": .5, "small_aupro_hist_lower": .49, "small_aupro_hist_upper": .51,
                        "n_small_components": 1, "n_medium_components": 0, "n_large_components": 0,
                    },
                }
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            lock = {
                "development_suite": PROTOTYPE_SEARCH,
                "budgets": list(PROTOTYPE_BUDGETS),
                "choices": {str(b): clustered if b == 65536 else None for b in PROTOTYPE_BUDGETS},
                "shortlist": {
                    "65536": {"winner": clustered, "greedy": matched, "clustered": clustered, "matched_greedy": matched}
                },
            }
            (out / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
            report_dir = report(out, "holdout", records=records)
            decision = json.loads((report_dir / "decision.json").read_text(encoding="utf-8"))
            for record in records.values():
                if record["variant"] == clustered:
                    record["metrics"].update(small_aupro=.2, small_aupro_hist_lower=.19, small_aupro_hist_upper=.21)
            report(out, "holdout", records=records)
            failing = json.loads((report_dir / "decision.json").read_text(encoding="utf-8"))
        self.assertEqual(failing["prototype_search_clustered_vs_matched_greedy"][0]["status"], "not_established")
        contrasts = decision["prototype_search_clustered_vs_matched_greedy"]
        self.assertEqual(len(contrasts), 1)
        self.assertEqual(contrasts[0]["candidate"], clustered)
        self.assertEqual(contrasts[0]["comparator"], matched)
        self.assertEqual(contrasts[0]["status"], "supported")

    def test_all_three_backbones_present_across_all_budgets(self):
        proto = variants("holdout", "prototype")
        trials = search_trials()
        for budget in PROTOTYPE_BUDGETS:
            proto_backbones = {v.backbone for v in proto if v.budget == budget and v.selector == "emeans_soft"}
            search_backbones = {v.backbone for v in trials if v.budget == budget and v.selector == "emeans_soft"}
            self.assertEqual(proto_backbones, {"cnn", "vit", "fusion"})
            self.assertEqual(search_backbones, {"cnn", "vit", "fusion"})
