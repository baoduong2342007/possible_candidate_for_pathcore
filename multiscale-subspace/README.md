# Multiscale-Subspace v2 (`ms-subspace`)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Training-Free](https://img.shields.io/badge/training--free-%3C500%20KiB%20%2F%20class-teal.svg)](#architecture)

Sub-megabyte, training-free multi-resolution anomaly detection and small-defect localization across industrial vision benchmarks (**VisA**, **MVTec AD**, **KolektorSDD2**, **Magnetic Tile**, and **BTAD**).

![Pareto Frontier on VisA (Matched FP16)](assets/multiscale-pareto.png)

![Per-Class Small-Defect Localization (5 Seeds)](assets/multiscale-localization.png)

---

## Highlights

- **Training-Free & Sub-Megabyte Storage:** Fits in **~0.5–1.5 s/class** from normal images (`<= 128` build, `<= 64` calibration) with **zero gradient optimization**, producing verified `.zip` banks of **`128–174 KiB/class`** (`v2-S/14`), **`364–468 KiB/class`** (`v2-B/14`), and **`489–595 KiB/class`** (`v2-Dual`).
- **State-of-the-Art Small-Defect Localization (`Small-AUPRO@0.05`):**
  - **VisA (12 classes × 5 seeds):** `v2-B/14` reaches **`81.98 ± 0.26%`** (**12/12** classes over `Dinomaly-B/14`, `+7.52 pp`, Holm `p = 0.00293`; `+10.99 pp` over `RAD-DINOv3-B/16`, Holm `p = 0.00293`) with **`96.89 ± 0.18%`** Image AUROC and **`47.78%`** Pixel AP. Even on raw **`512×512`** physical VisA masks, `v2-B/14` leads at **`83.44%`** vs `Dinomaly-B/14` (`75.83%`) and `SubspaceAD-B/14` (`75.47%`).
  - **MVTec AD (15 classes × 5 seeds):** `v2-B/14` reaches **`85.06 ± 0.09%`** Small-AUPRO@0.05 (**13/15** vs `Dinomaly-B/14` `+10.23 pp`, Holm `p = 0.00092`; **14/15** vs `RAD-DINOv3` `+6.30 pp`, Holm `p = 0.00305`) and **`99.13 ± 0.10%`** Image AUROC.
  - **Blind Untouched Held-Out `BTAD` (3 classes × 5 seeds across 19 models):** `Multiscale-Subspace v2` sweeps **#1 on all 4 metrics** (`v2-S/14` **`97.73 ± 0.05%`** I-AUROC; `v2-B/14` **`53.16 ± 0.35%`** Small-AUPRO@0.05, **`86.23%`** PRO@30; `v2-Dual` **`73.11%`** Pixel AP), outperforming `Dinomaly-B/14` (`+9.11 pp` SP5) and `RAD-DINOv3-B/16` (`+3.12 pp` SP5 with `~14,000×` smaller banks).
  - **Blind `KolektorSDD2` & `Magnetic Tile` (5 seeds):** `v2-B/14` achieves **`93.35 ± 0.33%`** Small-AUPRO@0.05 (`98.98%` PRO@30) on KolektorSDD2 and **`54.79 ± 0.42%`** Small-AUPRO@0.05 on Magnetic Tile (`+1.52 pp` over `v1-B/14`).

---

## Architecture (`Multiscale-Subspace v2`)

`v2` locks the winning synergy discovered in our 4-option controlled tournament on the dev split (`VisA + MVTec`), adding **0 B extra encoder weights**:

1. **Dense 5-Block Mid-Deep ViT Representation (`V2_BLOCKS = (5, 6, 7, 8, 9)`):** Averages spatial patch tokens across blocks `5..9` on dual-scale **`392 + 784 px`** inputs (plus optional `DINOv3 ViT-B/16` at `768 px` for `v2-Dual`), preserving both PCB trace anomalies and fine surface textures.
2. **INT8 Subspace Residual + Whitened K-Means Context Head (`PatchHead`):** Projects normalized patches onto `INT8`-quantized `1%` minor variance eigenvectors (`weight 0.82`) and weakly whitened ($\lambda^{-0.25}$) top context axes (`weight 0.18`) with `256` (`S/14`) or `320` (`B/14`) K-Means centroids, executed via **lossless FP16 TensorCore GEMM** and expanded squared-norm distance (`||z||^2 + ||c||^2 - 2 z c^T`).
3. **Shrinkage Spatial-Pooled Calibration (`alpha = 0.16`) & Separable Blur (`0.25`):** Blends `0.16` `14×14` local quantile maps with `0.84` global pooled quantiles, followed by `0.75 * raw + 0.25 * GaussianBlur(k=3, σ=2.0)`.
4. **Dual Early+Deep Global Head (`GlobalHeadV2`):** Extracts free early ViT blocks `(1, 3)` (channel mean+std for photometric/contrast shift sensitivity) alongside deep `(5..9)` prefix+patch summary in the same single `392 px` pass, scoring upper-tail `INT8` PCA residuals with smooth `softplus` hinge fusion (`zm + 0.20*softplus(zd - 0.5) + 0.16*softplus(ze - 0.5)`).

---

## Cross-Benchmark Summary (5 Datasets × 5 Seeds, Matched FP16 Hardware Profile)

All hardware metrics measured in isolated **FP16** workers on an `NVIDIA GeForce RTX 5070 Laptop GPU` (`PyTorch 2.7.1+cu128`, `3 trials × 100 pure-forward steps`). **Input resolution transparency:** `Multiscale-Subspace` uses `392+784 px` (`3,920` tokens/image); competitors use their canonical `256`/`392`/`448 px` (`256–784` tokens/image).

| Model *(FP16)* | Input (px) | Encoder (MiB) | Bank / Class | VRAM Fwd (MiB) | `fwd` `bot / can` (ms) | **VisA** `5s` *(12c)* `I / SP5 / PxAP` | **MVTec** `5s` *(15c)* `I / SP5 / PxAP` | **BTAD** `5s` *(3c)* `I / SP5 / P30` | **Kolektor** *(1c)* `I / SP5 / PxAP` | **Magnetic** *(1c)* `I / SP5 / P30` |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2-S/14`** *(5s)* | `392+784` | **35.31** | **131–174 KiB** | **107.4** | 20.5 / 24.2 | 95.77 / 79.67 / 43.58 | 98.39 / 82.46 / 65.69 | **97.73** / 48.88 / 85.63 | 95.59 / 91.69 / 67.19 | **89.31** / 48.62 / 83.43 |
| **`v2-B/14`** *(5s)* | `392+784` | 138.11 | **365–468 KiB** | 248.3 | 37.9 / 38.4 | 96.89 / **81.98** / 47.78 | 99.13 / **85.06** / 66.81 | 97.53 / **53.16** / **86.23** | 96.84 / **93.35** / 71.85 | 89.21 / **54.79** / **84.66** |
| **`v2-Dual`** *(5s)* | `392+784+768` | 301.47 | 490–595 KiB | 423.6 | 66.0 / 66.5 | 97.24 / 80.83 / **56.66** | 99.21 / 80.90 / **72.82** | 97.38 / 51.94 / 82.47 | 96.27 / 84.90 / **73.83** | 89.20 / 50.77 / 82.69 |
| `Dinomaly-B/14` *(unified)* | `392` | 165.14 | 117.1 MiB *(all)* | 358.9 | 18.7 / 18.7 | **97.37** / 74.46 / 47.19 | 99.44 / 74.84 / 65.51 | 97.11 / 44.05 / 80.36 | **97.45** / 82.70 / 68.57 | — |
| `SubspaceAD-B/14-ev99` | `392` | 165.14 | ~1.5 MiB | 224.1 | **8.5 / 8.5** | 95.93 / 73.71 / 40.51 | 98.55 / 78.00 / 62.10 | 97.30 / 47.90 / 81.94 | 96.49 / 90.56 / 65.02 | — |
| `RAD-DINOv3-B/16` | `448` | 163.36 | 1.3–3.7 GiB | 1,328–3,873 | 22.4 / 22.3 | 96.19 / 70.98 / 47.68 | **99.45** / 78.76 / **73.36** | 96.32 / 50.04 / 82.95 | 96.56 / 87.17 / 72.88 | — |

See [docs/REPORT_VI.md](docs/REPORT_VI.md) for full details on the 4-option tournament, `SuperSimpleNet-WRN50` & `RD4AD-200ep` convergence audits, and honest limitations.

### Iso-Resolution & Known Limitations

- **Iso-resolution attribution (`392+784 px` vs `SubspaceAD-B/14-ev99`):** Multi-resolution `392+784 px` accounts for the majority of the small-defect jump (`+6.0` to `+8.6 pp` `Small-AUPRO@0.05` over single-scale `392 px`). At matched `392+784 px` resolution (`ablation_summary.csv`), `v2-B/14` still wins **7 / 8** metrics across VisA + MVTec (`+1.83 pp` VisA Pixel AP, `+1.26 pp` MVTec SmallPRO@5, `+0.66 pp` MVTec I-AUROC) while shrinking per-class storage **`6–8×`** (`<= 468 KiB` vs `~3 MiB`) and truncating the ViT at 10/12 blocks.
- **Known failure modes:**
  - *Logical / global structural anomalies:* `Dinomaly-B/14` leads `I-AUROC` on relational categories such as `mvtec/cable` (`100.00%` vs `95.72%`), `mvtec/screw` (`97.03%` vs `95.26%`), and VisA PCBs (`+1.6–2.8 pp`), and `RAD-DINOv3-B/16` leads localization on `mvtec/transistor` (`83.02%` vs `77.10%` `SmallPRO@5`).
  - *Wide-frame illumination variance:* On `Magnetic Tile` (`Uneven` lighting), `Hybrid-Agreement-Compact` reaches `95.24%` `I-AUROC` vs `89.31%` (`v2-S/14`) / `89.21%` (`v2-B/14`), although `v2-B/14` still achieves the highest `SmallPRO@5` (`54.79%`).

---

## Installation & Quickstart

```bash
pip install -e .
```

### Python API

```python
from hashlib import sha256
from pathlib import Path
import torch
from ms_subspace import Detector, fit_bank, load_encoder, prepare_encoder

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
enc_dir = Path("weights/encoders")
enc_path = prepare_encoder(enc_dir, arch="b14")  # checks local HF cache first, downloads online if missing
enc_sha = sha256(enc_path.read_bytes()).hexdigest()
encoder = load_encoder(enc_path, device, expected_sha256=enc_sha, arch="b14")

# 1. Fit a <500 KiB bank.zip from normal images (no training loop!)
normal_imgs = sorted(Path("data/my_part/train/good").glob("*.png"))
split = max(2, int(0.8 * len(normal_imgs)))
payload = fit_bank(normal_imgs[:split], normal_imgs[split:], encoder, enc_sha, device, category="my_part", arch="b14")
Path("banks/my_part.zip").write_bytes(payload)

# 2. Predict on test images
detector = Detector(payload, device)
scores, heatmaps = detector.predict(sorted(Path("data/my_part/test").rglob("*.png")), encoder, batch_size=2)
```

### CLI (`ms-subspace`)

```bash
# Fit a bank from normal images (--device auto|cuda:0|cpu; add --offline to forbid HF Hub downloads)
ms-subspace fit --normal-dir data/my_part/train/good --category my_part --arch b14 --encoder-dir weights/encoders --output banks/my_part.zip --device auto

# Score an image and save its 224x224 anomaly map (also runs on CPU with --device cpu)
ms-subspace predict --bank banks/my_part.zip --image data/my_part/test/defect/000.png --encoder-dir weights/encoders --output-npy out/map.npy --device auto
```

> **Note on `--dual`:** Enabling `--dual` downloads/exports `timm/vit_base_patch16_dinov3.lvd1689m` from Hugging Face Hub on first run (make sure you have network access and any required Hub permissions).

---

## Tests

```bash
python -B -m unittest discover -s tests -v
```

Licensed under the [MIT License](LICENSE).
