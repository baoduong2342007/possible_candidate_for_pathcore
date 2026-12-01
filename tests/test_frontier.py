"""Offline tests for staging and external baseline adapters."""

import importlib.util
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from frontier.native import robis_merge, run_patchcore
from frontier.patch_upstream import patch_model
from frontier.pq import author_quantizer, save_pq, scorer
from frontier.workspace import HOME, load_stage, prepare, save_score
from study.protocol import PROTOTYPE_SEARCH
from study.trace import write_json
from test_study import write_fixture


class FrontierChecks(unittest.TestCase):
    def test_both_datasets_stage_without_ground_truth_or_fit_leakage(self):
        for phase, category in (
            ("holdout", "capsule"), ("external", "can"), ("visa", "candle"), ("ksdd2", "surface")
        ):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                raw, study, target = [root / sub for sub in ("data", "study", "stage")]
                write_fixture(raw, phase, category)
                write_json(study / "lock.json", {"lock_sha256": "fixture"})
                with patch("frontier.workspace.locked_choices"):
                    prepare(raw, target, study, phase, PROTOTYPE_SEARCH, [category])
                    prepare(raw, target, study, phase, PROTOTYPE_SEARCH, [category])
                stage = load_stage(target)["entries"][category]
                self.assertTrue(stage["build"])
                self.assertFalse(list(target.rglob("*mask*")))
                self.assertFalse(list(target.rglob("*_GT*")))
                self.assertEqual(len(stage["calibration"]), 2)
                self.assertEqual(len(stage["test"]), 2)
                aliases = [row["alias"] for rows in stage.values() for row in rows]
                self.assertEqual(len(set(aliases)), len(aliases))
                self.assertTrue(all((target / name).is_file() for name in aliases))
                row = stage["test"][0]
                save_score(root / "scores", row, np.ones((3, 4), np.float32))
                path = (root / "scores" / row["id"]).with_suffix(".npy")
                self.assertEqual(tuple(row["shape"]), np.load(path).shape)

    def test_stage_rejects_source_changes_after_jpeg_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, study, target = [root / sub for sub in ("data", "study", "stage")]
            write_fixture(raw, "visa", "candle")
            csv_path = raw / "split_csv" / "1cls.csv"
            relative = "candle/Data/Images/Normal/0000"
            jpeg = raw / (relative + ".jpg")
            with Image.open(raw / (relative + ".png")) as original:
                original.convert("RGB").save(jpeg)
            csv_path.write_text(csv_path.read_text().replace(relative + ".png", relative + ".jpg"))
            write_json(study / "lock.json", {"lock_sha256": "fixture"})
            with patch("frontier.workspace.locked_choices"):
                prepare(raw, target, study, "visa", PROTOTYPE_SEARCH, ["candle"])
                Image.new("RGB", (50, 40), color="red").save(jpeg)
                with self.assertRaisesRegex(ValueError, "Stage source changed"):
                    prepare(raw, target, study, "visa", PROTOTYPE_SEARCH, ["candle"])

    def test_isvl_patch_removes_old_variable_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            file = repo / "isvl_train_and_test++.py"
            file.write_text(
                '            suffix=".tiff",\n        )\n\n'
                '        anomaly_map_gray = np.clip(anomaly_map * 255.0, 0, 255).astype(np.uint8)\n'
                '        cv2.imwrite(save_path, anomaly_map_gray)\n'
                '        del merged_record, anomaly_map, anomaly_map_gray\n',
                encoding="utf-8",
            )
            with patch("frontier.patch_upstream.upstream", return_value=repo):
                patch_model("isvlpp")
                patched = file.read_bytes()
                patch_model("isvlpp")
            self.assertNotIn(b"anomaly_map_gray", patched)
            self.assertEqual(patched, file.read_bytes())

    @unittest.skipUnless(importlib.util.find_spec("tifffile"), "optional author dependency")
    def test_robis_merge_keeps_native_geometry_and_float_range(self):
        import tifffile

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tile = root / "20000000_00.tiff"
            tifffile.imwrite(tile, np.full((16, 16), .4, np.float32))
            row = {"shape": [90, 123], "id": "fixture.png"}
            np.testing.assert_allclose(robis_merge(row, [tile]), .4)
            with self.assertRaisesRegex(ValueError, "do not cover"):
                robis_merge(row, [])

    @unittest.skipUnless(
        importlib.util.find_spec("faiss") and (HOME / "upstream/moviad/.git").exists(),
        "optional author checkout and FAISS",
    )
    def test_pq_uses_author_codec_and_serialized_budget(self):
        import faiss

        threads = faiss.omp_get_max_threads()
        self.addCleanup(faiss.omp_set_num_threads, threads)
        faiss.omp_set_num_threads(2)
        pool = np.random.default_rng(2).normal(size=(160, 32)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.faiss"
            self.assertEqual(save_pq(pool, path, 3000, 13), 4)
            self.assertLessEqual(path.stat().st_size, 3000)
            scores = scorer(author_quantizer(), path)(pool[:32])
            self.assertEqual(scores.shape, (32,))
            self.assertTrue(np.isfinite(scores).all())

    @unittest.skipUnless(
        importlib.util.find_spec("faiss") and (HOME / "upstream/moviad/.git").exists(),
        "optional author checkout and FAISS",
    )
    def test_pq_adc_works_above_1000_vectors(self):
        import faiss

        threads = faiss.omp_get_max_threads()
        self.addCleanup(faiss.omp_set_num_threads, threads)
        faiss.omp_set_num_threads(2)
        rng = np.random.default_rng(11)
        pool = rng.normal(size=(1200, 32)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.faiss"
            bits = save_pq(pool, path, 24000, 13)
            self.assertIn(bits, range(4, 9))
            self.assertLessEqual(path.stat().st_size, 24000)
            codec = author_quantizer()(subspaces=8)
            codec.load(str(path))
            self.assertGreater(codec.quantizer.ntotal, 1000)
            score_fn = scorer(author_quantizer(), path)
            in_dist = score_fn(pool[:16])
            far = score_fn(pool[:16] + 10.0)
            self.assertEqual(in_dist.shape, (16,))
            self.assertTrue(np.isfinite(in_dist).all())
            self.assertTrue((in_dist < far).all())

    @unittest.skipUnless(
        importlib.util.find_spec("faiss") and (HOME / "upstream/patchcore/.git").exists(),
        "optional author checkout and FAISS",
    )
    def test_patchcore_adapter_fits_exports_and_reloads_offline(self):
        import torch
        import torchvision.models

        class TinyWRN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer2 = torch.nn.Conv2d(3, 8, kernel_size=3, stride=4, padding=1)
                self.layer3 = torch.nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)

            def forward(self, x):
                return self.layer3(self.layer2(x))

        repo = patch_model("patchcore")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, study_dir, stage_dir, work_dir, out_dir = [
                root / sub for sub in ("data", "study", "stage", "work", "out")
            ]
            write_fixture(raw, "visa", "candle")
            write_json(study_dir / "lock.json", {"lock_sha256": "fixture"})
            with patch("frontier.workspace.locked_choices"):
                prepare(raw, stage_dir, study_dir, "visa", PROTOTYPE_SEARCH, ["candle"])
            stage = load_stage(stage_dir)
            args = SimpleNamespace(
                stage=stage_dir, work=work_dir, out=out_dir, checkpoints=None,
                seed=13, batch_size=2, gpu="cpu", patchcore_size=64, patchcore_pct=0.5,
            )
            tiny_backbone = TinyWRN()
            saved_sys_path = list(sys.path)
            try:
                with patch.object(torchvision.models, "wide_resnet50_2", return_value=tiny_backbone):
                    artifacts = run_patchcore(repo, args, stage, ["candle"])
            finally:
                sys.path[:] = saved_sys_path
            self.assertTrue(all(path.is_file() for path in artifacts["candle"]))
            first_test = stage["entries"]["candle"]["test"][0]
            exported = (out_dir / first_test["id"]).with_suffix(".npy")
            self.assertTrue(exported.is_file())
            score_map = np.load(exported)
            self.assertEqual(score_map.shape, tuple(first_test["shape"]))
            self.assertEqual(score_map.dtype, np.float32)
            self.assertTrue(np.isfinite(score_map).all())
            # Also verify saved PatchCore model reloads from checkpoints without refitting.
            reloaded_out = root / "out_reload"
            reload_args = SimpleNamespace(
                stage=stage_dir, work=root / "work_reload", out=reloaded_out,
                checkpoints=work_dir / "models", seed=None, batch_size=2,
                gpu="cpu", patchcore_size=64, patchcore_pct=0.5,
            )
            saved_sys_path = list(sys.path)
            try:
                with patch.object(torchvision.models, "wide_resnet50_2", return_value=tiny_backbone):
                    run_patchcore(repo, reload_args, stage, ["candle"])
            finally:
                sys.path[:] = saved_sys_path
            np.testing.assert_allclose(
                np.load((reloaded_out / first_test["id"]).with_suffix(".npy")), score_map
            )
