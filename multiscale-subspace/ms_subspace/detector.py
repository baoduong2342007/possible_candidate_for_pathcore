"""End-to-end training-free bank fitting, serialization (<500/<600 KiB), loading, and batch/single inference."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import torch
from torch.nn import functional as F

from .encoder import (
    ARCH_SPECS,
    EARLY_BLOCKS,
    SIZES,
    V1_BLOCKS,
    V2_BLOCKS,
    V3_BLOCKS,
    V3_SIZE,
    extract_spatial_blocks,
    extract_v1_392,
    extract_v2_392,
    global_descriptor,
    load_encoder,
    make_views,
)
from .subspace import (
    GlobalHeadV1,
    GlobalHeadV2,
    PatchHead,
    fit_global_head_v2,
    fit_patch_head,
    fit_shrinkage_calibration,
    gaussian_blur_separable,
)

V1_METHODS = ("multiscale-subspace-s14", "multiscale-subspace-b14", "multiscale-subspace-b14-b16")
V2_METHODS = ("multiscale-subspace-v2-s14", "multiscale-subspace-v2-b14", "multiscale-subspace-v2-dual")
ALL_METHODS = V1_METHODS + V2_METHODS


def pack_bank(
    heads: list[dict],
    category: str,
    encoder_sha256: str,
    v3_sha256: str | None = None,
    preprocessing: str = "full-frame",
    *,
    arch: str = "b14",
    global_head: dict | None = None,
) -> bytes:
    """Serialize multi-resolution heads and global scorer into a verified sub-megabyte zip archive."""
    spec = ARCH_SPECS[arch]
    sizes = (*SIZES, V3_SIZE) if v3_sha256 else SIZES
    method = "multiscale-subspace-v2-dual" if v3_sha256 else spec["method"]
    meta = dict(
        method=method,
        version="v2",
        arch=arch,
        category=category,
        encoder_sha256=encoder_sha256,
        sizes=sizes,
        blocks=V2_BLOCKS,
        early_blocks=EARLY_BLOCKS,
        blur_weight=0.25,
        preprocessing=preprocessing,
    )
    if v3_sha256:
        meta.update(v3_blocks=V3_BLOCKS, v3_sha256=v3_sha256)

    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr(ZipInfo("recipe.json"), json.dumps(meta), compress_type=ZIP_DEFLATED)
        for side, fields in zip(sizes, heads, strict=True):
            out = BytesIO()
            np.savez(out, **fields)
            zf.writestr(ZipInfo(f"{side}.npz"), out.getvalue(), compress_type=ZIP_DEFLATED)
        if global_head is not None:
            g_out = BytesIO()
            np.savez(g_out, **global_head)
            zf.writestr(ZipInfo("global-head.npz"), g_out.getvalue(), compress_type=ZIP_DEFLATED)

    cap = 600 * 1024 if v3_sha256 else 500 * 1024
    if buf.tell() > cap:
        raise ValueError(f"Bank archive exceeds {cap // 1024} KiB cap ({buf.tell()} bytes)")
    return buf.getvalue()


@torch.inference_mode()
def fit_bank(
    build_paths: list[str | Path],
    cal_paths: list[str | Path],
    encoder,
    encoder_sha256: str,
    device: torch.device,
    *,
    category: str = "custom",
    arch: str = "b14",
    preprocessing: str = "full-frame",
    v3_encoder=None,
    v3_sha256: str | None = None,
    max_build: int = 128,
    max_cal: int = 64,
    seed: int = 0,
) -> bytes:
    """Fit a complete Multiscale-Subspace v2 class bank from normal images only."""
    b_rng = np.random.default_rng(seed)
    c_rng = np.random.default_rng(seed)
    b_sel = [build_paths[i] for i in np.sort(b_rng.choice(len(build_paths), min(max_build, len(build_paths)), replace=False))]
    c_sel = [cal_paths[i] for i in np.sort(c_rng.choice(len(cal_paths), min(max_cal, len(cal_paths)), replace=False))]
    sizes = (*SIZES, V3_SIZE) if v3_encoder is not None else SIZES

    def extract_all(paths: list[str | Path]):
        toks = [[] for _ in sizes]
        gd_list, ed_list = [], []
        for s in range(0, len(paths), 4):
            batch = [torch.stack(ims) for ims in zip(*(make_views(p, sizes, preprocessing) for p in paths[s : s + 4]), strict=True)]
            t0, gd, ed = extract_v2_392(encoder, batch[0], device)
            toks[0].append(t0.half().cpu())
            gd_list.append(gd.half().cpu())
            ed_list.append(ed.half().cpu())
            toks[1].append(extract_spatial_blocks(encoder, batch[1], device, V2_BLOCKS).half().cpu())
            if v3_encoder is not None:
                toks[2].append(extract_spatial_blocks(v3_encoder, batch[2], device, V3_BLOCKS).half().cpu())
        return [torch.cat(x) for x in toks], torch.cat(gd_list), torch.cat(ed_list)

    b_toks, b_deep, b_early = extract_all(b_sel)
    c_toks, c_deep, c_early = extract_all(c_sel)

    spec = ARCH_SPECS[arch]
    patch_rng = np.random.default_rng(seed)
    base_pools = [[], []]
    for start in range(0, len(b_toks[0]), 2):
        for i in range(2):
            for row in b_toks[i][start : start + 2]:
                base_pools[i].append(row[patch_rng.choice(len(row), 384, replace=False)])
    pools = [torch.cat(parts).to(device) for parts in base_pools]
    if v3_encoder is not None:
        v3_rng = np.random.default_rng(seed)
        pools.append(torch.cat([row[v3_rng.choice(len(row), 384, replace=False)] for row in b_toks[2]]).to(device))

    fields = []
    cal_parts_b14 = []
    for i, pool in enumerate(pools):
        t_cap = 92 if (v3_encoder is not None and i == 2) else spec["tail_cap"]
        c_dim = 48 if (v3_encoder is not None and i == 2) else spec["context_dims"]
        n_cen = 320 if (v3_encoder is not None and i == 2) else spec["n_centers"]
        f_dict = fit_patch_head(pool, tail_cap=t_cap, context_dims=c_dim, n_centers=n_cen)
        hd = PatchHead(f_dict, device, fp16_gemm=True)
        parts = torch.cat([hd.components(c_toks[i][s : s + 8].to(device).float()) for s in range(0, len(c_toks[i]), 8)])
        f_dict["cal"] = fit_shrinkage_calibration(parts, alpha=0.16)
        fields.append(f_dict)
        if i < 2:
            hd_cal = PatchHead(f_dict, device, fp16_gemm=True)
            std_p = torch.cat([hd_cal.standardized(c_toks[i][s : s + 8].to(device).float()) for s in range(0, len(c_toks[i]), 8)])
            cal_parts_b14.append(0.82 * std_p[:, :1] + 0.18 * std_p[:, 1:])

    m224 = [F.interpolate(m, (224, 224), mode="bilinear", align_corners=False)[:, 0] for m in cal_parts_b14]
    cal_hm = 0.4 * m224[0] + 0.6 * m224[1]
    cal_hm = 0.75 * cal_hm + 0.25 * gaussian_blur_separable(cal_hm, k_size=3, sigma=2.0)
    g_head = fit_global_head_v2(b_deep.to(device), b_early.to(device), c_deep.to(device), c_early.to(device), cal_hm)
    return pack_bank(fields, category, encoder_sha256, v3_sha256, preprocessing, arch=arch, global_head=g_head)


class Detector:
    """Runtime detector supporting both Multiscale-Subspace v1 and v2 banks."""

    def __init__(self, payload: bytes, device: torch.device):
        self.device = device
        self.heads: list[PatchHead] = []
        with ZipFile(BytesIO(payload)) as archive:
            self.meta = json.loads(archive.read("recipe.json"))
            method = self.meta["method"]
            if method not in ALL_METHODS:
                raise ValueError(f"Unsupported recipe method: {method}")
            self.version = self.meta.get("version", "v2" if method in V2_METHODS else "v1")
            self.dual = method in ("multiscale-subspace-b14-b16", "multiscale-subspace-v2-dual")
            self.arch = self.meta.get("arch", "s14" if method in ("multiscale-subspace-s14", "multiscale-subspace-v2-s14") else "b14")
            self.blocks = tuple(self.meta["blocks"])
            self.blur_weight = float(self.meta.get("blur_weight", 0.0))
            self.sizes = tuple(self.meta["sizes"])
            self.preprocessing = self.meta.get("preprocessing", "full-frame")
            self.global_head = None
            if "global-head.npz" in archive.namelist():
                with np.load(BytesIO(archive.read("global-head.npz")), allow_pickle=False) as gf:
                    gd = dict(gf)
                    self.global_head = GlobalHeadV2(gd, device) if "mu_d" in gd else GlobalHeadV1(gd, device)
            for side in self.sizes:
                with np.load(BytesIO(archive.read(f"{side}.npz")), allow_pickle=False) as fields:
                    self.heads.append(PatchHead(dict(fields), device, fp16_gemm=(self.version == "v2")))

    @classmethod
    def load(cls, path: str | Path, device: torch.device, *, expected_sha256: str | None = None) -> "Detector":
        payload = Path(path).read_bytes()
        if expected_sha256 is not None and sha256(payload).hexdigest() != expected_sha256:
            raise ValueError(f"Bank SHA-256 mismatch: {path}")
        return cls(payload, device)

    @torch.inference_mode()
    def predict_batch(self, batch: list[torch.Tensor], encoder, v3_encoder=None, *, out_size: tuple[int, int] = (224, 224)):
        if self.version == "v2":
            t0, gd, ed = extract_v2_392(encoder, batch[0], self.device)
            tokens = [t0, extract_spatial_blocks(encoder, batch[1], self.device, self.blocks)]
        else:
            t0, pref = extract_v1_392(encoder, batch[0], self.device, self.blocks)
            tokens = [t0, extract_spatial_blocks(encoder, batch[1], self.device, self.blocks)]
            gd, ed = (global_descriptor(pref, t0) if self.global_head is not None else None), None
        if self.dual:
            if v3_encoder is None:
                raise ValueError("v3_encoder is required for Dual bank inference")
            tokens.append(extract_spatial_blocks(v3_encoder, batch[2], self.device, V3_BLOCKS))

        maps = [
            F.interpolate(0.82 * p[:, :1] + 0.18 * p[:, 1:], out_size, mode="bilinear", align_corners=False)[:, 0]
            for p in (h.standardized(tok) for h, tok in zip(self.heads, tokens, strict=True))
        ]
        heatmap = 0.4 * maps[0] + 0.6 * maps[1]
        if self.dual:
            heatmap = 0.60 * heatmap + 0.40 * maps[2]
        if self.blur_weight > 0.0:
            scale = max(1.0, out_size[0] / 224.0)
            k_size = 2 * max(1, round(scale)) + 1
            heatmap = (1.0 - self.blur_weight) * heatmap + self.blur_weight * gaussian_blur_separable(
                heatmap, k_size=k_size, sigma=2.0 * scale
            )

        topk_n = max(1, round(100 * (out_size[0] * out_size[1]) / (224 * 224)))
        score = heatmap.flatten(1).topk(topk_n, dim=1).values.mean(1)
        if isinstance(self.global_head, GlobalHeadV2) and gd is not None and ed is not None:
            score = self.global_head.fuse(heatmap, gd, ed)
        elif isinstance(self.global_head, GlobalHeadV1) and gd is not None:
            score = self.global_head.fuse(score, gd)
        return score, heatmap

    @torch.inference_mode()
    def predict(self, image_paths: list[str | Path], encoder, v3_encoder=None, *, batch_size: int = 2, out_size: tuple[int, int] = (224, 224)):
        scores, maps = [], []
        for s in range(0, len(image_paths), batch_size):
            batch = [
                torch.stack(ims).to(self.device, dtype=torch.float16)
                for ims in zip(*(make_views(p, self.sizes, self.preprocessing) for p in image_paths[s : s + batch_size]), strict=True)
            ]
            sc, hm = self.predict_batch(batch, encoder, v3_encoder, out_size=out_size)
            scores.append(sc.cpu())
            maps.append(hm.cpu())
        return torch.cat(scores, dim=0), torch.cat(maps, dim=0)


@torch.inference_mode()
def predict_image(image_path: str | Path, bank_path: str | Path, encoder_dir: str | Path, device: torch.device, *, verify_sha256: bool = True):
    """Run deterministic single-image inference from a saved bank.zip archive."""
    detector = Detector.load(bank_path, device)
    spec = ARCH_SPECS[detector.arch]
    enc_path = Path(encoder_dir) / spec["encoder_file"]
    enc_sha = detector.meta["encoder_sha256"] if verify_sha256 else None
    encoder = load_encoder(enc_path, device, enc_sha, arch=detector.arch)
    v3_encoder = None
    if detector.dual:
        from .encoder import ENCODER_V3_FILE

        v3_sha = detector.meta["v3_sha256"] if verify_sha256 else None
        v3_encoder = load_encoder(Path(encoder_dir) / ENCODER_V3_FILE, device, v3_sha, v3=True)
    score, heatmap = detector.predict([image_path], encoder, v3_encoder, batch_size=1)
    return float(score[0]), heatmap[0].numpy()
