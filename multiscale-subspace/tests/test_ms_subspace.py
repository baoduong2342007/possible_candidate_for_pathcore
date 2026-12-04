"""Automated unit & equivalence tests for the standalone ms_subspace public package."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT_PKG = Path(__file__).resolve().parents[1]
if str(ROOT_PKG) not in sys.path:
    sys.path.insert(0, str(ROOT_PKG))

from ms_subspace import ARCH_SPECS, Detector, fit_bank, load_encoder, pack_bank, prepare_encoder
from ms_subspace.subspace import fit_global_head_v2, fit_patch_head, fit_shrinkage_calibration

PHA = ROOT_PKG.parent / "patchcore-hybrid-agreement"
SOTA_BENCH = ROOT_PKG.parent / "sota-competitors-benchmark"
ENC_DIR = PHA / "models" / "encoders-subspace"


class TestMultiscaleSubspaceV2(unittest.TestCase):
    def _sample_images(self) -> list[Path]:
        imgs = sorted((PHA / "data" / "magnetic-tile").rglob("*.jpg"))[:2]
        self.assertGreaterEqual(len(imgs), 2, "Expected magnetic-tile sample images")
        return imgs

    def test_pack_size_caps_and_tamper_detection(self):
        rng = np.random.default_rng(0)
        dev = torch.device("cpu")
        f392 = fit_patch_head(torch.randn(1024, 384), tail_cap=144, context_dims=36, n_centers=256)
        f784 = fit_patch_head(torch.randn(1024, 384), tail_cap=144, context_dims=36, n_centers=256)
        f392["cal"] = fit_shrinkage_calibration(torch.rand(8, 2, 28, 28), alpha=0.16)
        f784["cal"] = fit_shrinkage_calibration(torch.rand(8, 2, 56, 56), alpha=0.16)
        gh = fit_global_head_v2(
            torch.randn(16, 768), torch.randn(16, 768),
            torch.randn(8, 768), torch.randn(8, 768), torch.rand(8, 224, 224),
        )
        payload = pack_bank([f392, f784], "unit_test", "deadbeef", arch="s14", global_head=gh)
        self.assertLessEqual(len(payload), 500 * 1024)

        det = Detector(payload, dev)
        self.assertEqual(det.version, "v2")
        self.assertEqual(det.arch, "s14")
        self.assertFalse(det.dual)

        # Oversized bank must raise
        bad_mat = rng.integers(-127, 127, size=(768, 400), dtype=np.int8)
        f_big = dict(mu=np.zeros(768, np.float16), matrix=bad_mat, scales=np.ones(400, np.float16),
                     centers=np.zeros((320, 48), np.float16), context_dims=np.int32(48), cal=f392["cal"])
        with self.assertRaises(ValueError):
            pack_bank([f_big, f_big], "too_big", "deadbeef", arch="b14", global_head=gh)

    @unittest.skipUnless(torch.cuda.is_available() and (ENC_DIR / ARCH_SPECS["s14"]["encoder_file"]).exists(), "CUDA & local S14 encoder required")
    def test_v2_public_matches_research_bank_and_batch_equiv(self):
        bank_p = PHA / "outputs" / "multiscale-subspace-v2-s14-magnetic" / "seed0" / "magnetic_tile" / "bank.zip"
        self.assertTrue(bank_p.exists(), f"Missing bank: {bank_p}")
        imgs = self._sample_images()

        dev = torch.device("cuda:0")
        det = Detector.load(bank_p, dev, expected_sha256=sha256(bank_p.read_bytes()).hexdigest())
        enc = load_encoder(ENC_DIR / ARCH_SPECS["s14"]["encoder_file"], dev, det.meta["encoder_sha256"], arch="s14")
        sc_b, hm_b = det.predict(imgs, enc, batch_size=2)
        sc_1, hm_1 = det.predict([imgs[0]], enc, batch_size=1)
        self.assertTrue(torch.isfinite(sc_b).all() and torch.isfinite(hm_b).all())
        self.assertEqual(tuple(hm_b.shape), (2, 224, 224))
        self.assertLess(abs(float(sc_b[0] - sc_1[0])), 5e-3)
        self.assertLess(float((hm_b[0] - hm_1[0]).abs().max()), 5e-3)

        # Exact equivalence against research runtime (predict_file) on v1 and v2 banks
        for folder in ("multiscale-subspace-s14-magnetic", "multiscale-subspace-v2-s14-magnetic", "multiscale-subspace-v2-magnetic-dual"):
            bp = PHA / "outputs" / folder / "seed0" / "magnetic_tile" / "bank.zip"
            self.assertTrue(bp.exists(), f"Missing bank: {bp}")
            payload = bp.read_bytes()
            det_k = Detector(payload, dev)
            enc_k = load_encoder(ENC_DIR / ARCH_SPECS[det_k.arch]["encoder_file"], dev, det_k.meta["encoder_sha256"], arch=det_k.arch)
            v3_k = load_encoder(ENC_DIR / "dinov3-base-block12-fp16.safetensors", dev, det_k.meta["v3_sha256"], v3=True) if det_k.dual else None
            sc_pub, hm_pub = det_k.predict([imgs[0]], enc_k, v3_k, batch_size=1)

            for sub in ("src", "src/core", "src/comparison", "src/advanced"):
                if str(PHA / sub) not in sys.path:
                    sys.path.insert(0, str(PHA / sub))
            if str(PHA) not in sys.path:
                sys.path.insert(0, str(PHA))
            from multiscale_subspace import predict_file as research_predict_file
            sc_res, hm_res = research_predict_file(imgs[0], payload, det_k.meta, ENC_DIR, dev)
            self.assertLess(abs(float(sc_pub[0]) - float(sc_res[0])), 5e-3, folder)
            self.assertLess(float(np.abs(hm_pub[0].numpy() - hm_res[0]).max()), 5e-3, folder)

        # Tamper detection on SHA256
        with self.assertRaises(ValueError):
            Detector.load(bank_p, dev, expected_sha256="0" * 64)

    @unittest.skipUnless(torch.cuda.is_available() and (ENC_DIR / ARCH_SPECS["s14"]["encoder_file"]).exists(), "CUDA & local S14 encoder required")
    def test_cli_predict_end_to_end(self):
        bank_p = PHA / "outputs" / "multiscale-subspace-v2-s14-magnetic" / "seed0" / "magnetic_tile" / "bank.zip"
        imgs = self._sample_images()
        with tempfile.TemporaryDirectory() as td:
            out_npy = Path(td) / "map.npy"
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "ms_subspace.cli", "predict", "--bank", str(bank_p), "--image", str(imgs[0]), "--encoder-dir", str(ENC_DIR), "--output-npy", str(out_npy)],
                cwd=str(ROOT_PKG), capture_output=True, text=True, check=True,
            )
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(res["shape"], [224, 224])
            arr = np.load(out_npy)
            self.assertEqual(arr.shape, (224, 224))
            self.assertTrue(np.isfinite(arr).all())

    def test_prepare_encoder_offline_first_and_online_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dummy_enc = td_p / "dummy_source.safetensors"
            from safetensors.torch import save_file
            import timm

            # Export minimal valid state dict by stubbing timm.create_model + save_file
            fake_mod = torch.nn.Module()
            fake_mod.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(12)])
            save_file(fake_mod.state_dict(), str(dummy_enc))

            with patch("timm.create_model", return_value=fake_mod), patch(
                "huggingface_hub.hf_hub_download"
            ) as mock_dl:
                # 1. Default (local_files_only=False): tries local cache first, falls back to online on miss
                mock_dl.side_effect = [FileNotFoundError("cache miss"), str(dummy_enc)]
                out_path = prepare_encoder(td_p / "enc1", arch="s14")
                self.assertTrue(out_path.exists())
                self.assertEqual(mock_dl.call_count, 2)
                self.assertTrue(mock_dl.call_args_list[0].kwargs["local_files_only"])
                self.assertFalse(mock_dl.call_args_list[1].kwargs["local_files_only"])

                # 2. Explicit local_files_only=True: single offline call, propagates error without online retry
                mock_dl.reset_mock()
                mock_dl.side_effect = FileNotFoundError("offline miss")
                with self.assertRaises(FileNotFoundError):
                    prepare_encoder(td_p / "enc2", arch="s14", local_files_only=True)
                self.assertEqual(mock_dl.call_count, 1)
                self.assertTrue(mock_dl.call_args_list[0].kwargs["local_files_only"])

    @unittest.skipUnless((ENC_DIR / ARCH_SPECS["s14"]["encoder_file"]).exists(), "Local S14 encoder required")
    def test_cli_fit_and_cpu_predict_end_to_end(self):
        imgs = sorted((PHA / "data" / "magnetic-tile").rglob("*.jpg"))[:5]
        self.assertGreaterEqual(len(imgs), 5)
        fit_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            normal_dir = td_p / "normal"
            normal_dir.mkdir()
            for idx, src in enumerate(imgs[:4]):
                shutil.copy2(src, normal_dir / f"good_{idx}.jpg")
            bank_out = td_p / "custom_bank.zip"
            out_npy = td_p / "cpu_map.npy"

            fit_proc = subprocess.run(
                [
                    sys.executable, "-B", "-m", "ms_subspace.cli", "fit",
                    "--normal-dir", str(normal_dir),
                    "--category", "cli_test",
                    "--arch", "s14",
                    "--encoder-dir", str(ENC_DIR),
                    "--output", str(bank_out),
                    "--device", fit_device,
                    "--offline",
                ],
                cwd=str(ROOT_PKG), capture_output=True, text=True, check=True,
            )
            fit_res = json.loads(fit_proc.stdout.strip().splitlines()[-1])
            self.assertTrue(bank_out.exists())
            self.assertLessEqual(fit_res["bytes"], 500 * 1024)

            pred_proc = subprocess.run(
                [
                    sys.executable, "-B", "-m", "ms_subspace.cli", "predict",
                    "--bank", str(bank_out),
                    "--image", str(imgs[4]),
                    "--encoder-dir", str(ENC_DIR),
                    "--output-npy", str(out_npy),
                    "--device", "cpu",
                ],
                cwd=str(ROOT_PKG), capture_output=True, text=True, check=True,
            )
            pred_res = json.loads(pred_proc.stdout.strip().splitlines()[-1])
            self.assertEqual(pred_res["shape"], [224, 224])
            self.assertTrue(np.isfinite(pred_res["score"]))
            arr = np.load(out_npy)
            self.assertEqual(arr.shape, (224, 224))
            self.assertTrue(np.isfinite(arr).all())

    @unittest.skipUnless(
        torch.cuda.is_available()
        and (ENC_DIR / ARCH_SPECS["s14"]["encoder_file"]).exists()
        and (SOTA_BENCH / "data" / "btad" / "manifests" / "03.json").exists(),
        "CUDA, local S14 encoder, and BTAD/03 split required",
    )
    def test_fit_bank_matches_research_benchmark(self):
        if str(SOTA_BENCH) not in sys.path:
            sys.path.insert(0, str(SOTA_BENCH))
        from common import evaluate_predictions, load_btad_split

        dev = torch.device("cuda:0")
        sp03 = load_btad_split("03")
        enc_path = ENC_DIR / ARCH_SPECS["s14"]["encoder_file"]
        enc_sha = sha256(enc_path.read_bytes()).hexdigest()
        enc = load_encoder(enc_path, dev, enc_sha, arch="s14")

        payload = fit_bank(
            sp03["splits"]["build"]["paths"],
            sp03["splits"]["calibration"]["paths"],
            enc,
            enc_sha,
            dev,
            category="03",
            arch="s14",
            seed=0,
        )
        det = Detector(payload, dev)
        sc_pub, hm_pub = det.predict(sp03["splits"]["test"]["paths"], enc, batch_size=2)
        m_pub = evaluate_predictions(sp03["labels"], sp03["masks"], sc_pub, hm_pub, dev)

        ref_metrics = json.loads(
            (PHA / "outputs" / "multiscale-subspace-v2-s14-btad" / "seed0" / "03" / "metrics.json").read_text(encoding="utf-8")
        )
        for key in ("image_auroc", "small_aupro_05", "aupro_30", "pixel_ap"):
            self.assertLess(abs(m_pub[key] - ref_metrics[key]), 2e-3, f"Metric parity mismatch on {key}")


if __name__ == "__main__":
    unittest.main()
