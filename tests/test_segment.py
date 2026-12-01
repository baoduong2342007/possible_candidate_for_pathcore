"""Offline checks for confirmed-segment hybrid banks and the segment study suite."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from study.__main__ import create_lock, locked_choices, valid_records
from study.bank import quantize_int8
from study.protocol import GRID, PROTOTYPE_BUDGETS, SEEDS, SEGMENT_SUITE, Variant, variants
from study.report import report
from study.runner import run_category
from study.segment import (
    SEGMENT_BINS, SegmentBank, SegmentFit, _build_candidate_segments, _decode_segments,
    _estimate_epsilon, _knn_1, segment_bank_nbytes,
)
from test_study import write_fixture


class SegmentFeatureFixture:
    device = "cpu"

    def get(self, name, samples, source, split):
        rng = np.random.default_rng({"build": 11, "probe": 12, "calibration": 13, "test": 14}[split])
        return rng.normal(size=(len(samples), GRID, GRID, 384)).astype(np.float32)


def _bruteforce_segment_bank_distances(bank: SegmentBank, queries: np.ndarray) -> np.ndarray:
    c_hat, u_hat, t_hat, masks, p_hat = bank.decoded()
    steps = np.linspace(0.0, 1.0, SEGMENT_BINS + 1, dtype=np.float64)
    best = np.full(len(queries), np.inf, dtype=np.float64)
    for qi, q in enumerate(queries.astype(np.float64)):
        if len(p_hat):
            best[qi] = min(best[qi], float(np.linalg.norm(p_hat.astype(np.float64) - q[None, :], axis=1).min()))
        for s in range(len(c_hat)):
            t0, t1 = float(t_hat[s, 0]), float(t_hat[s, 1])
            edges = t0 + (t1 - t0) * steps
            for b in range(SEGMENT_BINS):
                if not (int(masks[s]) & (1 << b)):
                    continue
                p0 = c_hat[s].astype(np.float64) + edges[b] * u_hat[s].astype(np.float64)
                p1 = c_hat[s].astype(np.float64) + edges[b + 1] * u_hat[s].astype(np.float64)
                seg = p1 - p0
                denom = float(np.dot(seg, seg))
                alpha = 0.0 if denom <= 0.0 else float(np.clip(np.dot(q - p0, seg) / denom, 0.0, 1.0))
                dist = float(np.linalg.norm(q - (p0 + alpha * seg)))
                if dist < best[qi]:
                    best[qi] = dist
    return best.astype(np.float32)


class SegmentChecks(unittest.TestCase):
    def test_segment_bank_matches_bruteforce_geometry_and_reloads(self):
        rng = np.random.default_rng(19)
        dim = 32
        c_raw = rng.normal(scale=0.8, size=(6, dim)).astype(np.float32)
        u_raw = rng.normal(size=(6, dim)).astype(np.float32)
        u_raw /= np.linalg.norm(u_raw, axis=1, keepdims=True)
        t_f16 = np.column_stack((rng.uniform(-1.5, -0.2, 6), rng.uniform(0.2, 1.5, 6))).astype("<f2")
        masks = np.array([0x8001, 0x0FF0, 0x000F, 0xF000, 0xAAAA, 0x0003], dtype=np.uint16)
        p_raw = rng.normal(size=(10, dim)).astype(np.float32)

        sc_c, c_codes = quantize_int8(c_raw)
        sc_u, u_codes = quantize_int8(u_raw)
        sc_p, p_codes = quantize_int8(p_raw)
        bank = SegmentBank(
            n_segments=6, n_patches=10, dim=dim, scales_c=sc_c, scales_u=sc_u, scales_p=sc_p,
            c_codes=c_codes, u_codes=u_codes, t_bounds_f16=t_f16, masks=masks, patch_codes=p_codes,
        )
        queries = rng.normal(size=(40, dim)).astype(np.float32)
        expected = _bruteforce_segment_bank_distances(bank, queries)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "segment.bank"
            bank.save(path)
            self.assertEqual(path.stat().st_size, bank.nbytes)
            self.assertEqual(bank.nbytes, segment_bank_nbytes(6, 10, dim))
            reloaded = SegmentBank.load(path)
        np.testing.assert_allclose(reloaded.prepare("cpu")(queries), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(reloaded._prepare_cuda("cpu")(queries), expected, rtol=1e-4, atol=1e-4)

        unmasked = reloaded.with_all_masks_enabled()
        self.assertEqual(unmasked.nbytes, reloaded.nbytes)
        self.assertTrue((unmasked.masks == 0xFFFF).all())
        expected_unmasked = _bruteforce_segment_bank_distances(unmasked, queries)
        np.testing.assert_allclose(unmasked.prepare("cpu")(queries), expected_unmasked, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "optional FAISS dependency")
    def test_1d_bimodal_confirmation_keeps_gap_and_unmasked_fills_gap(self):
        rng = np.random.default_rng(7)
        pts, imgs = [], []
        for img in range(8):
            pts.append(rng.normal(-1.0, 0.12, size=(1, 1)).astype(np.float32))
            imgs.append(img)
            pts.append(rng.normal(1.0, 0.12, size=(1, 1)).astype(np.float32))
            imgs.append(img)
        core = np.vstack(pts)
        image_ids = np.asarray(imgs, dtype=np.int64)
        eps = _estimate_epsilon(core, image_ids, 13)
        self.assertGreater(eps, 0.05)
        self.assertLess(eps, 0.60)
        sc_c, sc_u, c_c, u_c, t_b, masks, _ = _build_candidate_segments(core, image_ids, eps, 13)
        self.assertEqual(len(c_c), 1)
        # Middle bits around t=0 must remain disabled while outer ends are enabled.
        self.assertEqual(int(masks[0]) & 0b0000111111110000, 0)
        self.assertGreater(int(masks[0]).bit_count(), 0)

        bank = SegmentBank(
            n_segments=1, n_patches=0, dim=1, scales_c=sc_c, scales_u=sc_u,
            scales_p=np.empty(0, dtype=np.float32), c_codes=c_c, u_codes=u_c,
            t_bounds_f16=t_b, masks=masks, patch_codes=np.empty((0, 1), dtype=np.int8),
        )
        probe = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
        masked_scores = bank.prepare("cpu")(probe)
        self.assertLess(masked_scores[0], 0.15)
        self.assertGreater(masked_scores[1], 0.65)
        self.assertLess(masked_scores[2], 0.15)
        unmasked_scores = bank.with_all_masks_enabled().prepare("cpu")(probe)
        self.assertAlmostEqual(float(unmasked_scores[1]), 0.0, places=5)

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "optional FAISS dependency")
    def test_epsilon_convex_ball_lower_bound_holds_in_32d(self):
        rng = np.random.default_rng(29)
        n_imgs = 24
        features = np.zeros((n_imgs, 10, 10, 384), dtype=np.float32)
        bases = rng.normal(scale=2.0, size=(6, 384)).astype(np.float32)
        axes = rng.normal(size=(6, 384)).astype(np.float32)
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        for img in range(n_imgs):
            for idx in range(100):
                mode = idx % 6
                t = rng.uniform(-2.5, 2.5)
                features[img, idx // 10, idx % 10] = (
                    bases[mode] + t * axes[mode] + rng.normal(scale=0.04, size=384)
                )
        fit = SegmentFit(features, seed=13, dimensions=32)
        bank, info = fit.fit(65536)
        self.assertGreater(info["confirmed_segments"], 0)
        self.assertGreater(bank.n_segments, 0)
        self.assertLessEqual(bank.nbytes + fit.projection.nbytes, 65536)

        # Verify segment-only distance never underestimates full core distance by more than epsilon.
        c_hat, u_hat, t_hat, masks, _ = bank.decoded()
        seg_only = SegmentBank(
            n_segments=bank.n_segments, n_patches=0, dim=bank.dim, scales_c=bank.scales_c,
            scales_u=bank.scales_u, scales_p=np.empty(0, dtype=np.float32), c_codes=bank.c_codes,
            u_codes=bank.u_codes, t_bounds_f16=bank.t_bounds_f16, masks=masks,
            patch_codes=np.empty((0, bank.dim), dtype=np.int8),
        )
        queries = fit.projection.transform(rng.normal(size=(64, 384)).astype(np.float32))
        seg_scores = seg_only.prepare("cpu")(queries)
        full_scores = _knn_1(queries, fit.core_proj)
        self.assertTrue(np.all(seg_scores >= full_scores - fit.epsilon - 1e-4))

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "optional FAISS dependency")
    def test_segment_suite_runs_locks_verifies_and_reports_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, out = root / "data", root / "results"
            write_fixture(raw, "dev", "bottle")
            write_fixture(raw, "holdout", "capsule")
            dev_specs = variants("dev", SEGMENT_SUITE)
            holdout_specs = variants("holdout", SEGMENT_SUITE, {str(b): "x" for b in PROTOTYPE_BUDGETS})
            run_category(raw, out, "dev", "bottle", (13,), dev_specs, "fixture-code",
                         SegmentFeatureFixture(), {"device": "cpu"})
            run_category(raw, out, "holdout", "capsule", (13,), holdout_specs, "fixture-code",
                         SegmentFeatureFixture(), {"device": "cpu"})

            dev_expected = {("bottle", 13, spec.name): spec for spec in dev_specs}
            holdout_expected = {("capsule", 13, spec.name): spec for spec in holdout_specs}

            def mock_expected(phase, suite, choices=None):
                del suite, choices
                return dev_expected if phase == "dev" else holdout_expected

            with (
                patch("study.__main__.SEEDS", (13,)),
                patch("study.__main__.CATEGORIES", {"dev": ("bottle",), "holdout": ("capsule",)}),
                patch("study.__main__.expected", side_effect=mock_expected),
            ):
                create_lock(out, "fixture-code", SEGMENT_SUITE)
                choices = locked_choices(out, "fixture-code", SEGMENT_SUITE)
                self.assertEqual(len(choices), 4)
                records = valid_records(out, "holdout", SEGMENT_SUITE, "fixture-code", choices, verify_files=True)
                hybrid = records["capsule", 13, "fusion__segment_hybrid__int8__262144__pca32"]
                unmasked = records["capsule", 13, "fusion__segment_unmasked__int8__262144__pca32"]
                self.assertEqual(hybrid["bank_bytes"], unmasked["bank_bytes"])
                self.assertEqual(hybrid["coverage"]["n_segments"], unmasked["coverage"]["n_segments"])
                self.assertEqual(hybrid["coverage"]["n_patches"], unmasked["coverage"]["n_patches"])
                self.assertTrue(unmasked["coverage"]["unmasked_ablation"])

                report_dir = report(out, "holdout", records=records)
                self.assertTrue((report_dir / "prototype_contrasts.csv").is_file())
                decision = json.loads((report_dir / "decision.json").read_text(encoding="utf-8"))
                self.assertIn("segment_contrasts_at_256_kib", decision)
                self.assertIn("vs_segment_unmasked", decision["segment_contrasts_at_256_kib"])
                dev_report = report(out, "dev")
                self.assertTrue((dev_report / "small_pro_by_budget.png").is_file())


if __name__ == "__main__":
    unittest.main()
