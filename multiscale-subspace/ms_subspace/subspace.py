"""Core mathematical primitives: INT8 subspace residuals, K-Means context density, shrinkage calibration, and GlobalHeadV2."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def quantize_columns(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-column INT8 quantization with FP16 scales."""
    scale = (x.abs().amax(0) / 127.0).clamp_min(1e-7)
    q = (x / scale).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
    return q, scale.cpu().numpy().astype(np.float16)


def fit_patch_head(rows: torch.Tensor, *, tail_cap: int = 224, context_dims: int = 48, n_centers: int = 320) -> dict:
    """Fit 1% minor residual eigenvectors + weakly whitened context K-Means centroids on normal patches."""
    rows = rows.float()
    mu = rows.mean(0)
    x = rows - mu
    values, vectors = torch.linalg.eigh((x.T @ x / len(x)).double())
    values = values.float().clamp_min(1e-8)
    vectors = vectors.float()
    cutoff = int(torch.searchsorted(values.cumsum(0), 0.01 * values.sum())) + 1
    indices = torch.linspace(0, cutoff - 1, min(tail_cap, cutoff), device=x.device).round().long()
    residual_basis = vectors[:, indices]
    context_basis = vectors[:, -context_dims:] / values[-context_dims:].pow(0.25)
    matrix, scales = quantize_columns(torch.cat([residual_basis, context_basis], dim=1))
    approx = (
        torch.from_numpy(matrix[:, -context_dims:]).to(x.device).float()
        * torch.from_numpy(scales[-context_dims:]).to(x.device)
    )
    z = x @ approx
    rng = torch.Generator(device=x.device).manual_seed(0)
    centers = z[torch.randperm(len(z), generator=rng, device=x.device)[: min(n_centers, len(z))]].clone()
    for _ in range(10):
        sums = torch.zeros_like(centers)
        counts = centers.new_zeros((len(centers), 1))
        for block in z.split(4096):
            ids = torch.cdist(block, centers).argmin(1)
            weights = F.one_hot(ids, len(centers)).to(z.dtype)
            sums += weights.T @ block
            counts += weights.sum(0)[:, None]
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    return dict(
        mu=mu.cpu().numpy().astype(np.float16),
        matrix=matrix,
        scales=scales,
        centers=centers.cpu().numpy().astype(np.float16),
        context_dims=np.int32(context_dims),
    )


def fit_shrinkage_calibration(parts: torch.Tensor, alpha: float = 0.16) -> np.ndarray:
    """Blend 14x14 spatial quantiles with pooled normal quantiles (alpha=0.16 in v2)."""
    q = torch.quantile(parts, parts.new_tensor([0.50, 0.90]), dim=0)
    pooled = torch.quantile(parts.transpose(0, 1).flatten(1), parts.new_tensor([0.50, 0.90]), dim=1)
    location = F.adaptive_avg_pool2d(q, (14, 14))
    levels = alpha * location + (1.0 - alpha) * pooled[:, :, None, None]
    return torch.stack([levels[0], (levels[1] - levels[0]).clamp_min(1e-4)]).cpu().numpy().astype(np.float16)


def gaussian_blur_separable(maps: torch.Tensor, k_size: int = 3, sigma: float = 2.0) -> torch.Tensor:
    radius = k_size // 2
    coords = torch.arange(-radius, radius + 1, device=maps.device, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    x = maps if maps.ndim == 4 else maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k1.view(1, 1, -1, 1))
    return x if maps.ndim == 4 else x.squeeze(1)


def multi_quantile_map_score(heatmap: torch.Tensor) -> torch.Tensor:
    flat = heatmap.flatten(1)
    n_pix = flat.shape[1]
    k02 = max(1, round(n_pix * 0.002))
    k10 = max(1, round(n_pix * 0.010))
    k30 = max(1, round(n_pix * 0.030))
    return (
        0.55 * flat.topk(k02, dim=1).values.mean(1)
        + 0.30 * flat.topk(k10, dim=1).values.mean(1)
        + 0.15 * flat.topk(k30, dim=1).values.mean(1)
    )


class PatchHead:
    """Subspace residual + K-Means context scorer with FP16 GEMM acceleration."""

    def __init__(self, fields, device: torch.device, *, fp16_gemm: bool = True):
        self.fp16_gemm = fp16_gemm
        self.mu = torch.as_tensor(fields["mu"], device=device).float()
        self.basis = (
            torch.as_tensor(fields["matrix"], device=device).float()
            * torch.as_tensor(fields["scales"], device=device).float()
        )
        self.mu_h = self.mu.half()
        self.basis_h = self.basis.half()
        self.centers = torch.as_tensor(fields["centers"], device=device).float()
        self.centers_sq = self.centers.square().sum(1)
        self.context_dims = int(fields["context_dims"]) if "context_dims" in fields else 48
        if "cal" in fields:
            self.cal = torch.as_tensor(fields["cal"], device=device).float()

    def components(self, tokens: torch.Tensor) -> torch.Tensor:
        n, patches, _ = tokens.shape
        c = self.context_dims
        if self.fp16_gemm:
            projected = ((tokens.half() - self.mu_h) @ self.basis_h).float()
            residual = projected[..., :-c].square().mean(-1).sqrt()
            context = projected[..., -c:].reshape(-1, c)
            d2 = (
                context.square().sum(1, keepdim=True)
                + self.centers_sq[None, :]
                - 2.0 * (context @ self.centers.T)
            ).clamp_min(0)
            nearest = d2.amin(1).sqrt()
        else:
            projected = (tokens - self.mu) @ self.basis
            residual = projected[..., :-c].square().mean(-1).sqrt()
            context = projected[..., -c:].reshape(-1, c)
            nearest = torch.cat([torch.cdist(b.contiguous(), self.centers).amin(1) for b in context.split(2048)])
        side = int(round(patches ** 0.5))
        return torch.stack([residual, nearest.reshape(n, patches)], 1).reshape(n, 2, side, side)

    def standardized(self, tokens: torch.Tensor) -> torch.Tensor:
        rows = self.components(tokens)
        center, spread = F.interpolate(self.cal, rows.shape[-2:], mode="bilinear", align_corners=False)
        return (rows - center) / spread


def _fit_pca_res(desc: torch.Tensor, k_keep: int):
    desc = desc.float()
    mu = desc.mean(0)
    _, sv, vt = torch.linalg.svd(desc - mu, full_matrices=False)
    k = min(k_keep, len(sv) - 1, desc.shape[1] - 1)
    mat, sc = quantize_columns(vt[:k].T)
    proj = torch.from_numpy(mat).to(desc.device).float() * torch.from_numpy(sc).to(desc.device).float()

    def res_fn(x: torch.Tensor) -> torch.Tensor:
        d = x.float() - mu
        p = d @ proj
        return (d.square().sum(1) - p.square().sum(1)).clamp_min(0).sqrt()

    return mu, mat, sc, res_fn


def fit_global_head_v2(
    build_deep: torch.Tensor,
    build_early: torch.Tensor,
    cal_deep: torch.Tensor,
    cal_early: torch.Tensor,
    cal_hm: torch.Tensor,
    *,
    k_deep: int = 14,
    k_early: int = 10,
    w_deep: float = 0.20,
    w_early: float = 0.16,
    hinge: float = 0.50,
) -> dict:
    mu_d, mat_d, sc_d, fn_d = _fit_pca_res(build_deep, k_deep)
    mu_e, mat_e, sc_e, fn_e = _fit_pca_res(build_early, k_early)
    cd = fn_d(cal_deep)
    ce = fn_e(cal_early)
    cm = multi_quantile_map_score(cal_hm)
    m50, m90 = torch.quantile(cm, cm.new_tensor([0.50, 0.90]))
    d50, d90 = torch.quantile(cd, cd.new_tensor([0.50, 0.90]))
    e50, e90 = torch.quantile(ce, ce.new_tensor([0.50, 0.90]))
    stats = np.array([
        float(m50), float((m90 - m50).clamp_min(1e-3)),
        float(d50), float((d90 - d50).clamp_min(1e-4)),
        float(e50), float((e90 - e50).clamp_min(1e-4)),
        float(w_deep), float(w_early), float(hinge),
    ], dtype=np.float32)
    return dict(
        mu_d=mu_d.cpu().numpy().astype(np.float16), mat_d=mat_d, sc_d=sc_d,
        mu_e=mu_e.cpu().numpy().astype(np.float16), mat_e=mat_e, sc_e=sc_e,
        stats=stats,
    )


class GlobalHeadV1:
    def __init__(self, fields, device: torch.device):
        self.mu = torch.as_tensor(fields["mu"], device=device).float()
        self.proj = (
            torch.as_tensor(fields["matrix"], device=device).float()
            * torch.as_tensor(fields["scales"], device=device).float()
        )
        st = fields["stats"].astype(np.float32)
        self.m50, self.miqr, self.r50, self.riqr, self.weight = (float(v) for v in st)

    def fuse(self, map_score: torch.Tensor, desc: torch.Tensor) -> torch.Tensor:
        d = desc.float() - self.mu
        p = d @ self.proj
        res = (d.square().sum(1) - p.square().sum(1)).clamp_min(0).sqrt()
        return (map_score.float() - self.m50) / self.miqr + self.weight * ((res - self.r50) / self.riqr)


class GlobalHeadV2:
    def __init__(self, fields, device: torch.device):
        self.mu_d = torch.as_tensor(fields["mu_d"], device=device).float()
        self.proj_d = (
            torch.as_tensor(fields["mat_d"], device=device).float()
            * torch.as_tensor(fields["sc_d"], device=device).float()
        )
        self.mu_e = torch.as_tensor(fields["mu_e"], device=device).float()
        self.proj_e = (
            torch.as_tensor(fields["mat_e"], device=device).float()
            * torch.as_tensor(fields["sc_e"], device=device).float()
        )
        st = fields["stats"].astype(np.float32)
        self.m50, self.miqr, self.d50, self.diqr, self.e50, self.eiqr, self.wd, self.we, self.hinge = (float(v) for v in st)

    def fuse(self, heatmap: torch.Tensor, deep_desc: torch.Tensor, early_desc: torch.Tensor) -> torch.Tensor:
        def _res(x, mu, proj):
            d = x.float() - mu
            p = d @ proj
            return (d.square().sum(1) - p.square().sum(1)).clamp_min(0).sqrt()

        zm = (multi_quantile_map_score(heatmap) - self.m50) / self.miqr
        zd = (_res(deep_desc, self.mu_d, self.proj_d) - self.d50) / self.diqr
        ze = (_res(early_desc, self.mu_e, self.proj_e) - self.e50) / self.eiqr
        return zm + self.wd * F.softplus(zd - self.hinge) + self.we * F.softplus(ze - self.hinge)
