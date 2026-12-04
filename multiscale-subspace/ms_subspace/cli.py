"""Command-line interface for fitting and running Multiscale-Subspace v2 banks."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .detector import fit_bank, predict_image
from .encoder import prepare_encoder, load_encoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Multiscale-Subspace v2 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Fit a <500 KiB bank.zip from normal images")
    p_fit.add_argument("--normal-dir", required=True, type=Path, help="Folder of normal training images")
    p_fit.add_argument("--category", default="custom")
    p_fit.add_argument("--arch", choices=("s14", "b14"), default="b14")
    p_fit.add_argument("--dual", action="store_true")
    p_fit.add_argument("--preprocessing", choices=("full-frame", "center-crop"), default="full-frame")
    p_fit.add_argument("--encoder-dir", required=True, type=Path)
    p_fit.add_argument("--output", required=True, type=Path)
    p_fit.add_argument("--seed", type=int, default=0)
    p_fit.add_argument("--device", default="auto", help="Torch device: auto, cuda:0, cpu, etc.")
    p_fit.add_argument(
        "--offline",
        action="store_true",
        help="Disable Hugging Face Hub downloads if encoder is not cached locally",
    )

    p_pred = sub.add_parser("predict", help="Run inference on one image with bank.zip")
    p_pred.add_argument("--bank", required=True, type=Path)
    p_pred.add_argument("--image", required=True, type=Path)
    p_pred.add_argument("--encoder-dir", required=True, type=Path)
    p_pred.add_argument("--output-npy", type=Path, default=None)
    p_pred.add_argument("--device", default="auto", help="Torch device: auto, cuda:0, cpu, etc.")

    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device '{args.device}', but CUDA is not available.")

    if args.command == "fit":
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        imgs = sorted(p for p in args.normal_dir.rglob("*") if p.suffix.lower() in exts)
        if len(imgs) < 4:
            raise ValueError(f"Need >= 4 normal images in {args.normal_dir}")
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(imgs))
        n_cal = max(2, round(0.2 * len(imgs)))
        cal_paths = [imgs[i] for i in perm[:n_cal]]
        build_paths = [imgs[i] for i in perm[n_cal:]]
        enc_path = prepare_encoder(args.encoder_dir, arch=args.arch, local_files_only=args.offline)
        enc_sha = sha256(enc_path.read_bytes()).hexdigest()
        enc = load_encoder(enc_path, device, enc_sha, arch=args.arch)
        v3_enc, v3_sha = None, None
        if args.dual:
            v3_path = prepare_encoder(args.encoder_dir, v3=True, local_files_only=args.offline)
            v3_sha = sha256(v3_path.read_bytes()).hexdigest()
            v3_enc = load_encoder(v3_path, device, v3_sha, v3=True)
        payload = fit_bank(
            build_paths, cal_paths, enc, enc_sha, device,
            category=args.category, arch=args.arch, preprocessing=args.preprocessing,
            v3_encoder=v3_enc, v3_sha256=v3_sha, seed=args.seed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
        print(json.dumps({"bank": str(args.output), "bytes": len(payload), "sha256": sha256(payload).hexdigest()}))
    else:
        score, heatmap = predict_image(args.image, args.bank, args.encoder_dir, device)
        if args.output_npy is not None:
            args.output_npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.output_npy, heatmap)
        print(json.dumps({"score": score, "shape": list(heatmap.shape)}))


if __name__ == "__main__":
    main()
