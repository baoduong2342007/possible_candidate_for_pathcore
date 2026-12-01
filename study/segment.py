"""Confirmed-segment and raw-patch hybrid memory bank under a strict byte cap."""

from __future__ import annotations

import heapq
import os
import struct
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .bank import greedy_order, quantize_int8
from .protocol import DEFAULT_PCA_DIM, SEGMENT_PCA_DIM
from .prototype import MAX_POOL, Projection

_SEG_MAGIC = b"PCSEGB01"
_SEG_HEADER = struct.Struct("<8sQQQ")
_BLOCK = 512
_SEG_BLOCK = 1024

SEGMENT_BINS = 16
EPSILON_QUANTILE = 0.90
MIN_CLUSTER_PATCHES = 16
MAX_SEGMENT_CLUSTERS = 1024
PROBE_PATCH_LIMIT = 2048
CANDIDATE_PATCH_LIMIT = 4096
MAX_EPSILON_PAIRS = 64
EPOCHS = 5


def segment_byte_layout(dim: int) -> tuple[int, int]:
    """Return payload byte sizes for one segment record and one INT8 patch."""
    return 2 * dim + 6, dim


def segment_bank_nbytes(n_segments: int, n_patches: int, dim: int) -> int:
    """Return exact serialized size including header and quantization scales."""
    seg_stride, patch_stride = segment_byte_layout(dim)
    scale_bytes = (8 * dim if n_segments > 0 else 0) + (4 * dim if n_patches > 0 else 0)
    return _SEG_HEADER.size + scale_bytes + n_segments * seg_stride + n_patches * patch_stride


def _unit_axes(vectors: np.ndarray, *, dtype=np.float32) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = arr / safe
    zero_rows = (norms[:, 0] <= 1e-12)
    if zero_rows.any():
        out[zero_rows, 0] = 1.0
    return out.astype(dtype, copy=False)


def _decode_segments(
    c_codes: np.ndarray,
    u_codes: np.ndarray,
    t_bounds_f16: np.ndarray,
    scales_c: np.ndarray,
    scales_u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not len(c_codes):
        dim = len(scales_c)
        return (
            np.empty((0, dim), dtype=np.float32),
            np.empty((0, dim), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
        )
    c_hat = (c_codes.astype(np.float32) * scales_c[None, :]).astype(np.float32)
    u_hat = _unit_axes(u_codes.astype(np.float32) * scales_u[None, :], dtype=np.float32)
    t_hat = t_bounds_f16.astype(np.float32)
    t_hat = np.stack((np.minimum(t_hat[:, 0], t_hat[:, 1]), np.maximum(t_hat[:, 0], t_hat[:, 1])), axis=1)
    return c_hat, u_hat, t_hat


def _segment_intervals(t_bounds: np.ndarray, masks: np.ndarray, dtype) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = np.linspace(0.0, 1.0, SEGMENT_BINS + 1, dtype=dtype)
    t0 = t_bounds[:, :1].astype(dtype)
    span = (t_bounds[:, 1:2] - t_bounds[:, :1]).astype(dtype)
    edges = t0 + span * steps[None, :]
    bits = np.arange(SEGMENT_BINS, dtype=np.uint16)[None, :]
    active = ((masks[:, None] >> bits) & 1).astype(bool)
    return edges[:, :-1], edges[:, 1:], active


def _knn_1(queries: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Return exact Euclidean 1-NN distances from queries to corpus."""
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    corpus = np.ascontiguousarray(corpus, dtype=np.float32)
    try:
        import faiss

        distances, _ = faiss.knn(queries, corpus, 1)
        return np.sqrt(np.maximum(0.0, distances[:, 0])).astype(np.float32)
    except ImportError:
        c_norms = np.einsum("ij,ij->i", corpus.astype(np.float64), corpus.astype(np.float64))
        out = np.empty(len(queries), dtype=np.float32)
        for start in range(0, len(queries), _BLOCK):
            stop = min(start + _BLOCK, len(queries))
            q = queries[start:stop].astype(np.float64)
            q_norms = np.einsum("ij,ij->i", q, q)
            sq = q_norms[:, None] + c_norms[None, :] - 2.0 * (q @ corpus.astype(np.float64).T)
            out[start:stop] = np.sqrt(np.maximum(0.0, sq.min(axis=1))).astype(np.float32)
        return out


@dataclass(frozen=True)
class SegmentBank:
    """Immutable INT8 hybrid bank of confirmed 1D cluster segments and raw patches."""

    n_segments: int
    n_patches: int
    dim: int
    scales_c: np.ndarray
    scales_u: np.ndarray
    scales_p: np.ndarray
    c_codes: np.ndarray
    u_codes: np.ndarray
    t_bounds_f16: np.ndarray
    masks: np.ndarray
    patch_codes: np.ndarray

    @property
    def count(self) -> int:
        return self.n_segments + self.n_patches

    @property
    def nbytes(self) -> int:
        return segment_bank_nbytes(self.n_segments, self.n_patches, self.dim)

    @property
    def decoded_fp32_bytes(self) -> int:
        return int((self.n_segments * (2 * self.dim + 2) + self.n_patches * self.dim) * 4)

    def with_all_masks_enabled(self) -> SegmentBank:
        """Return an identical-byte copy with all 16 segment mask bits turned on."""
        if not self.n_segments:
            return self
        return SegmentBank(
            n_segments=self.n_segments,
            n_patches=self.n_patches,
            dim=self.dim,
            scales_c=self.scales_c,
            scales_u=self.scales_u,
            scales_p=self.scales_p,
            c_codes=self.c_codes,
            u_codes=self.u_codes,
            t_bounds_f16=self.t_bounds_f16,
            masks=np.full(self.n_segments, 0xFFFF, dtype=np.uint16),
            patch_codes=self.patch_codes,
        )

    def save(self, path: str | os.PathLike) -> None:
        path = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(_SEG_HEADER.pack(_SEG_MAGIC, self.n_segments, self.n_patches, self.dim))
                if self.n_segments > 0:
                    stream.write(np.ascontiguousarray(self.scales_c, dtype="<f4").tobytes())
                    stream.write(np.ascontiguousarray(self.scales_u, dtype="<f4").tobytes())
                    seg_dtype = np.dtype([
                        ("c", "i1", (self.dim,)),
                        ("u", "i1", (self.dim,)),
                        ("t", "<f2", (2,)),
                        ("m", "<u2"),
                    ])
                    records = np.empty(self.n_segments, dtype=seg_dtype)
                    records["c"] = self.c_codes
                    records["u"] = self.u_codes
                    records["t"] = self.t_bounds_f16
                    records["m"] = self.masks
                    stream.write(records.tobytes())
                if self.n_patches > 0:
                    stream.write(np.ascontiguousarray(self.scales_p, dtype="<f4").tobytes())
                    stream.write(np.ascontiguousarray(self.patch_codes, dtype=np.int8).view(np.uint8).tobytes())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | os.PathLike) -> SegmentBank:
        with Path(path).open("rb") as stream:
            header = stream.read(_SEG_HEADER.size)
            if len(header) != _SEG_HEADER.size:
                raise ValueError("Incomplete segment bank header")
            magic, n_segments, n_patches, dim = _SEG_HEADER.unpack(header)
            if magic != _SEG_MAGIC or dim == 0 or (n_segments + n_patches) == 0:
                raise ValueError("Invalid segment bank header")
            expected = segment_bank_nbytes(n_segments, n_patches, dim)
            if os.fstat(stream.fileno()).st_size != expected:
                raise ValueError("Segment bank file size does not match its header")

            if n_segments > 0:
                scales_c = np.frombuffer(stream.read(4 * dim), dtype="<f4").copy()
                scales_u = np.frombuffer(stream.read(4 * dim), dtype="<f4").copy()
                seg_stride, _ = segment_byte_layout(dim)
                seg_dtype = np.dtype([
                    ("c", "i1", (dim,)),
                    ("u", "i1", (dim,)),
                    ("t", "<f2", (2,)),
                    ("m", "<u2"),
                ])
                raw_seg = stream.read(n_segments * seg_stride)
                records = np.frombuffer(raw_seg, dtype=seg_dtype)
                c_codes = records["c"].copy()
                u_codes = records["u"].copy()
                t_bounds_f16 = records["t"].copy()
                masks = records["m"].astype(np.uint16, copy=True)
                for sc in (scales_c, scales_u):
                    if not np.isfinite(sc).all() or (sc <= 0).any():
                        raise ValueError("Invalid segment quantization scales")
                if not np.isfinite(t_bounds_f16).all():
                    raise ValueError("Invalid segment endpoint bounds")
            else:
                scales_c = np.empty(0, dtype=np.float32)
                scales_u = np.empty(0, dtype=np.float32)
                c_codes = np.empty((0, dim), dtype=np.int8)
                u_codes = np.empty((0, dim), dtype=np.int8)
                t_bounds_f16 = np.empty((0, 2), dtype="<f2")
                masks = np.empty(0, dtype=np.uint16)

            if n_patches > 0:
                scales_p = np.frombuffer(stream.read(4 * dim), dtype="<f4").copy()
                if not np.isfinite(scales_p).all() or (scales_p <= 0).any():
                    raise ValueError("Invalid patch quantization scales")
                patch_codes = np.frombuffer(stream.read(n_patches * dim), dtype=np.int8).reshape(n_patches, dim).copy()
            else:
                scales_p = np.empty(0, dtype=np.float32)
                patch_codes = np.empty((0, dim), dtype=np.int8)

        return cls(
            n_segments=n_segments,
            n_patches=n_patches,
            dim=dim,
            scales_c=scales_c,
            scales_u=scales_u,
            scales_p=scales_p,
            c_codes=c_codes,
            u_codes=u_codes,
            t_bounds_f16=t_bounds_f16,
            masks=masks,
            patch_codes=patch_codes,
        )

    def decoded(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c_hat, u_hat, t_hat = _decode_segments(
            self.c_codes, self.u_codes, self.t_bounds_f16, self.scales_c, self.scales_u,
        )
        p_hat = (
            (self.patch_codes.astype(np.float32) * self.scales_p[None, :]).astype(np.float32)
            if self.n_patches > 0 else np.empty((0, self.dim), dtype=np.float32)
        )
        return c_hat, u_hat, t_hat, self.masks, p_hat

    def prepare(self, device: str) -> Callable[[np.ndarray], np.ndarray]:
        if str(device) == "cpu":
            return self._prepare_cpu()
        if str(device).split(":")[0] == "cuda":
            return self._prepare_cuda(device)
        raise ValueError(f"Unsupported scoring device {device!r}; use cpu or cuda")

    def _prepare_cpu(self) -> Callable[[np.ndarray], np.ndarray]:
        c_hat, u_hat, t_hat, masks, p_hat = self.decoded()
        has_seg = self.n_segments > 0
        has_patch = self.n_patches > 0
        if has_seg:
            c64 = c_hat.astype(np.float64)
            u64 = u_hat.astype(np.float64)
            c_norms = np.einsum("ij,ij->i", c64, c64)
            c_dot_u = np.einsum("ij,ij->i", c64, u64)
            lo, hi, active = _segment_intervals(t_hat, masks, np.float64)
        if has_patch:
            p64 = p_hat.astype(np.float64)
            p_norms = np.einsum("ij,ij->i", p64, p64)

        def score(queries: np.ndarray) -> np.ndarray:
            queries = np.asarray(queries, dtype=np.float64)
            if not np.isfinite(queries).all():
                raise ValueError("Queries must contain only finite values")
            if not len(queries):
                return np.empty(0, dtype=np.float32)
            best = np.full(len(queries), np.inf, dtype=np.float64)
            for start in range(0, len(queries), _BLOCK):
                stop = min(start + _BLOCK, len(queries))
                qb = queries[start:stop]
                q_norms = np.einsum("ij,ij->i", qb, qb)
                cur = np.full(len(qb), np.inf, dtype=np.float64)
                if has_patch:
                    for ps in range(0, len(p64), _SEG_BLOCK):
                        pe = min(ps + _SEG_BLOCK, len(p64))
                        sq = np.maximum(0.0, q_norms[:, None] + p_norms[None, ps:pe] - 2.0 * (qb @ p64[ps:pe].T))
                        np.minimum(cur, sq.min(axis=1), out=cur)
                if has_seg:
                    for ss in range(0, len(c64), _SEG_BLOCK):
                        se = min(ss + _SEG_BLOCK, len(c64))
                        qc_sq = np.maximum(0.0, q_norms[:, None] + c_norms[None, ss:se] - 2.0 * (qb @ c64[ss:se].T))
                        t_q = qb @ u64[ss:se].T - c_dot_u[None, ss:se]
                        r_perp_sq = np.maximum(0.0, qc_sq - t_q * t_q)
                        d1 = np.maximum(0.0, np.maximum(lo[None, ss:se, :] - t_q[:, :, None],
                                                        t_q[:, :, None] - hi[None, ss:se, :]))
                        d1_sq = np.where(active[None, ss:se, :], d1 * d1, np.inf)
                        seg_sq = r_perp_sq + d1_sq.min(axis=-1)
                        np.minimum(cur, seg_sq.min(axis=1), out=cur)
                best[start:stop] = cur
            return np.sqrt(np.maximum(0.0, best)).astype(np.float32)

        return score

    def _prepare_cuda(self, device: str) -> Callable[[np.ndarray], np.ndarray]:
        import torch

        c_hat, u_hat, t_hat, masks, p_hat = self.decoded()
        has_seg = self.n_segments > 0
        has_patch = self.n_patches > 0
        if has_seg:
            lo, hi, active = _segment_intervals(t_hat, masks, np.float32)
            c_t = torch.as_tensor(c_hat, device=device)
            u_t = torch.as_tensor(u_hat, device=device)
            c_dot_u = (c_t * u_t).sum(dim=1)
            lo_t = torch.as_tensor(lo, device=device)
            hi_t = torch.as_tensor(hi, device=device)
            active_t = torch.as_tensor(active, device=device)
        if has_patch:
            p_t = torch.as_tensor(p_hat, device=device)

        def score(queries: np.ndarray) -> np.ndarray:
            arr = np.asarray(queries, dtype=np.float32)
            if not np.isfinite(arr).all():
                raise ValueError("Queries must contain only finite values")
            if not len(arr):
                return np.empty(0, dtype=np.float32)
            with torch.inference_mode():
                q_t = torch.as_tensor(np.ascontiguousarray(arr), device=device)
                best = torch.full((len(q_t),), float("inf"), dtype=torch.float32, device=device)
                for start in range(0, len(q_t), _BLOCK):
                    stop = min(start + _BLOCK, len(q_t))
                    qb = q_t[start:stop]
                    cur = torch.full((len(qb),), float("inf"), dtype=torch.float32, device=device)
                    if has_patch:
                        for ps in range(0, len(p_t), _SEG_BLOCK):
                            pe = min(ps + _SEG_BLOCK, len(p_t))
                            dists = torch.cdist(qb, p_t[ps:pe], compute_mode="donot_use_mm_for_euclid_dist")
                            cur = torch.minimum(cur, (dists * dists).min(dim=1).values)
                    if has_seg:
                        for ss in range(0, len(c_t), _SEG_BLOCK):
                            se = min(ss + _SEG_BLOCK, len(c_t))
                            qc = torch.cdist(qb, c_t[ss:se], compute_mode="donot_use_mm_for_euclid_dist")
                            qc_sq = qc * qc
                            t_q = qb @ u_t[ss:se].T - c_dot_u[None, ss:se]
                            r_perp_sq = torch.clamp(qc_sq - t_q * t_q, min=0.0)
                            d1 = torch.clamp(
                                torch.maximum(lo_t[None, ss:se, :] - t_q[:, :, None],
                                              t_q[:, :, None] - hi_t[None, ss:se, :]),
                                min=0.0,
                            )
                            d1_sq = torch.where(active_t[None, ss:se, :], d1 * d1, float("inf"))
                            seg_sq = r_perp_sq + d1_sq.min(dim=-1).values
                            cur = torch.minimum(cur, seg_sq.min(dim=1).values)
                    best[start:stop] = cur
                return best.clamp_(min=0.0).sqrt_().cpu().numpy()

        return score


def _estimate_epsilon(core_proj: np.ndarray, image_ids: np.ndarray, seed: int) -> float:
    unique_imgs = np.unique(image_ids)
    if len(unique_imgs) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    order = rng.permutation(unique_imgs)
    n_pairs = min(len(order), MAX_EPSILON_PAIRS)
    pair_dists = []
    for idx in range(n_pairs):
        img_a = order[idx]
        img_b = order[(idx + 1) % len(order)]
        pts_a = core_proj[image_ids == img_a]
        pts_b = core_proj[image_ids == img_b]
        if len(pts_a) and len(pts_b):
            pair_dists.append(_knn_1(pts_a, pts_b))
    if not pair_dists:
        return 0.0
    return float(np.quantile(np.concatenate(pair_dists), EPSILON_QUANTILE))


def _fit_emeans_labels(rows: np.ndarray, count: int, seed: int) -> np.ndarray:
    import faiss
    from faiss.contrib.e_means import NumpyEmeans

    model = NumpyEmeans(rows.shape[1], count, nepochs=EPOCHS, seed=seed)
    centers, _ = model.train(rows)
    centers = np.ascontiguousarray(centers, dtype=np.float32)
    _, indices = faiss.knn(rows, centers, 1)
    return indices[:, 0]


def _build_candidate_segments(
    core_proj: np.ndarray,
    image_ids: np.ndarray,
    epsilon: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    dim = core_proj.shape[1]
    n_clusters = min(MAX_SEGMENT_CLUSTERS, max(1, len(core_proj) // MIN_CLUSTER_PATCHES))
    labels = _fit_emeans_labels(core_proj, n_clusters, seed)

    raw_c, raw_u, raw_t, cluster_members = [], [], [], []
    for k in range(n_clusters):
        members = np.flatnonzero(labels == k)
        if len(members) < 2 or len(np.unique(image_ids[members])) < 2:
            continue
        pts = core_proj[members]
        c = pts.mean(axis=0, dtype=np.float64)
        centered = pts.astype(np.float64) - c
        _, singulars, vt = np.linalg.svd(centered, full_matrices=False)
        if singulars[0] <= 1e-10:
            continue
        u = vt[0]
        if u[np.abs(u).argmax()] < 0:
            u = -u
        t = centered @ u
        t0, t1 = float(t.min()), float(t.max())
        if t1 <= t0 + 1e-8:
            continue
        raw_c.append(c.astype(np.float32))
        raw_u.append(u.astype(np.float32))
        raw_t.append((t0, t1))
        cluster_members.append(members)

    if not raw_c:
        empty_f32 = np.empty(0, dtype=np.float32)
        empty_i8 = np.empty((0, dim), dtype=np.int8)
        return (
            empty_f32, empty_f32, empty_i8, empty_i8,
            np.empty((0, 2), dtype="<f2"), np.empty(0, dtype=np.uint16),
            {"candidate_clusters": n_clusters, "candidate_segments": 0, "confirmed_segments": 0,
             "mean_active_bits": 0.0},
        )

    c_arr = np.stack(raw_c)
    u_arr = np.stack(raw_u)
    t_arr = np.asarray(raw_t, dtype="<f2")
    scales_c, c_codes = quantize_int8(c_arr)
    scales_u, u_codes = quantize_int8(u_arr)

    # Verify multi-image epsilon confirmation on the exact decoded inference coordinates.
    c_hat, u_hat, t_hat = _decode_segments(c_codes, u_codes, t_arr, scales_c, scales_u)
    steps = np.linspace(0.0, 1.0, SEGMENT_BINS + 1, dtype=np.float32)

    kept_idx, kept_masks, bit_counts = [], [], []
    for s, members in enumerate(cluster_members):
        t0, t1 = float(t_hat[s, 0]), float(t_hat[s, 1])
        if t1 <= t0:
            continue
        edges = t0 + (t1 - t0) * steps
        ends = c_hat[s][None, :] + edges[:, None] * u_hat[s][None, :]
        pts = core_proj[members]
        imgs = image_ids[members]
        dists = np.linalg.norm(pts[:, None, :] - ends[None, :, :], axis=-1)
        ok_bin = (dists[:, :-1] <= epsilon) & (dists[:, 1:] <= epsilon)
        mask = 0
        active_bits = 0
        for b in range(SEGMENT_BINS):
            if len(np.unique(imgs[ok_bin[:, b]])) >= 2:
                mask |= 1 << b
                active_bits += 1
        bit_counts.append(active_bits)
        if mask != 0:
            kept_idx.append(s)
            kept_masks.append(mask)

    stats = {
        "candidate_clusters": int(n_clusters),
        "candidate_segments": int(len(cluster_members)),
        "confirmed_segments": int(len(kept_idx)),
        "mean_active_bits": float(np.mean(bit_counts)) if bit_counts else 0.0,
    }
    if not kept_idx:
        empty_f32 = np.empty(0, dtype=np.float32)
        empty_i8 = np.empty((0, dim), dtype=np.int8)
        return (
            empty_f32, empty_f32, empty_i8, empty_i8,
            np.empty((0, 2), dtype="<f2"), np.empty(0, dtype=np.uint16), stats,
        )
    idx = np.asarray(kept_idx, dtype=np.intp)
    return (
        scales_c, scales_u, c_codes[idx], u_codes[idx], t_arr[idx],
        np.asarray(kept_masks, dtype=np.uint16), stats,
    )


def _segment_probe_distances(
    probe: np.ndarray,
    c_hat: np.ndarray,
    u_hat: np.ndarray,
    t_hat: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:
    if not len(c_hat):
        return np.empty((len(probe), 0), dtype=np.float32)
    p64 = probe.astype(np.float64)
    c64 = c_hat.astype(np.float64)
    u64 = u_hat.astype(np.float64)
    p_norms = np.einsum("ij,ij->i", p64, p64)
    c_norms = np.einsum("ij,ij->i", c64, c64)
    c_dot_u = np.einsum("ij,ij->i", c64, u64)
    lo, hi, active = _segment_intervals(t_hat, masks, np.float64)
    out = np.empty((len(probe), len(c64)), dtype=np.float32)
    for start in range(0, len(probe), _BLOCK):
        stop = min(start + _BLOCK, len(probe))
        pb = p64[start:stop]
        qc_sq = np.maximum(0.0, p_norms[start:stop, None] + c_norms[None, :] - 2.0 * (pb @ c64.T))
        t_q = pb @ u64.T - c_dot_u[None, :]
        r_perp_sq = np.maximum(0.0, qc_sq - t_q * t_q)
        d1 = np.maximum(0.0, np.maximum(lo[None, :, :] - t_q[:, :, None], t_q[:, :, None] - hi[None, :, :]))
        d1_sq = np.where(active[None, :, :], d1 * d1, np.inf)
        seg_sq = r_perp_sq + d1_sq.min(axis=-1)
        out[start:stop] = np.sqrt(np.maximum(0.0, seg_sq)).astype(np.float32)
    return out


def _patch_probe_distances(probe: np.ndarray, patches_hat: np.ndarray) -> np.ndarray:
    if not len(patches_hat):
        return np.empty((len(probe), 0), dtype=np.float32)
    p64 = probe.astype(np.float64)
    q64 = patches_hat.astype(np.float64)
    p_norms = np.einsum("ij,ij->i", p64, p64)
    q_norms = np.einsum("ij,ij->i", q64, q64)
    sq = np.maximum(0.0, p_norms[:, None] + q_norms[None, :] - 2.0 * (p64 @ q64.T))
    return np.sqrt(sq).astype(np.float32)


class SegmentFit:
    """Fit PCA32 and select a byte-budgeted confirmed-segment + patch bank."""

    def __init__(self, features: np.ndarray, seed: int, dimensions: int = SEGMENT_PCA_DIM):
        started = perf_counter()
        if features.ndim != 4 or min(features.shape) == 0:
            raise ValueError("SegmentFit needs [image, row, col, feature] normal caches")
        n_images, grid_h, grid_w, feat_dim = features.shape
        patches_per_img = grid_h * grid_w
        rng = np.random.default_rng(seed)

        if n_images >= 3:
            n_probe = max(1, min(n_images - 2, round(n_images * 0.125)))
            perm = rng.permutation(n_images)
            probe_imgs, core_imgs = perm[:n_probe], perm[n_probe:]
        else:
            core_imgs = np.arange(n_images)
            probe_imgs = np.arange(n_images)

        core_flat = features[core_imgs].reshape(-1, feat_dim)
        core_order = rng.permutation(len(core_flat))[:MAX_POOL]
        core_raw = np.ascontiguousarray(core_flat[core_order], dtype=np.float32)
        core_image_ids = core_imgs[core_order // patches_per_img]

        probe_flat = features[probe_imgs].reshape(-1, feat_dim)
        probe_order = rng.permutation(len(probe_flat))[:PROBE_PATCH_LIMIT]
        probe_raw = np.ascontiguousarray(probe_flat[probe_order], dtype=np.float32)

        self.seed = seed
        self.projection = Projection.fit(core_raw, dimensions) if dimensions else None
        self.core_proj = np.ascontiguousarray(
            self.projection.transform(core_raw) if self.projection else core_raw, dtype=np.float32,
        )
        self.probe_proj = np.ascontiguousarray(
            self.projection.transform(probe_raw) if self.projection else probe_raw, dtype=np.float32,
        )
        self.dim = self.core_proj.shape[1]
        self.target_scores = _knn_1(self.probe_proj, self.core_proj)
        self.epsilon = _estimate_epsilon(self.core_proj, core_image_ids, seed)

        # Quantize the full core patch pool once so Phase 1 and budget backfill share identical scales.
        self.scales_p, self.core_patch_codes = quantize_int8(self.core_proj)
        self.core_patches_hat = (
            self.core_patch_codes.astype(np.float32) * self.scales_p[None, :]
        ).astype(np.float32)
        patch_cap = min(len(self.core_proj), CANDIDATE_PATCH_LIMIT)
        self.cand_patch_indices = greedy_order(self.core_proj, patch_cap, seed)
        self.cand_patch_codes = self.core_patch_codes[self.cand_patch_indices]
        self.patches_hat = self.core_patches_hat[self.cand_patch_indices]

        # Build INT8-quantized confirmed segments.
        (
            self.scales_c, self.scales_u, self.cand_c_codes, self.cand_u_codes,
            self.cand_t_bounds, self.cand_masks, seg_stats,
        ) = _build_candidate_segments(self.core_proj, core_image_ids, self.epsilon, seed)

        c_hat, u_hat, t_hat = _decode_segments(
            self.cand_c_codes, self.cand_u_codes, self.cand_t_bounds, self.scales_c, self.scales_u,
        )
        self.seg_dists = _segment_probe_distances(self.probe_proj, c_hat, u_hat, t_hat, self.cand_masks)
        self.patch_dists = _patch_probe_distances(self.probe_proj, self.patches_hat)
        self.setup_s = perf_counter() - started
        self.base_stats = {
            "core_images": int(len(core_imgs)),
            "probe_images": int(len(probe_imgs)),
            "core_patch_pool": int(len(self.core_proj)),
            "probe_patches": int(len(self.probe_proj)),
            "candidate_patches": int(len(self.cand_patch_codes)),
            "epsilon": float(self.epsilon),
            **seg_stats,
        }
        self._fitted: dict[int, tuple[SegmentBank, dict]] = {}

    def fit(self, budget: int, *, unmasked: bool = False) -> tuple[SegmentBank, dict]:
        if budget in self._fitted:
            bank, info = self._fitted[budget]
            if unmasked:
                return bank.with_all_masks_enabled(), {**info, "unmasked_ablation": True}
            return bank, info

        started = perf_counter()
        pca_bytes = self.projection.nbytes if self.projection else 0
        bank_budget = budget - pca_bytes
        seg_stride, patch_stride = segment_byte_layout(self.dim)
        min_patch_bytes = segment_bank_nbytes(0, 1, self.dim)
        min_seg_bytes = segment_bank_nbytes(1, 0, self.dim)
        if bank_budget < min(min_patch_bytes, min_seg_bytes):
            raise ValueError(f"{budget} bytes cannot store PCA and a single segment or patch")

        n_seg_cand = len(self.cand_c_codes)
        n_patch_cand = len(self.cand_patch_codes)
        all_dists = np.concatenate([self.seg_dists, self.patch_dists], axis=1)
        cand_T = np.ascontiguousarray(all_dists.T, dtype=np.float32)

        cap = float(max(
            float(self.target_scores.max()),
            float(all_dists.max()) if all_dists.size else 1.0,
        ))
        cur = np.full(len(self.probe_proj), cap, dtype=np.float32)
        target = self.target_scores
        cur_err_sum = float(np.square(cur - target).sum(dtype=np.float64))

        def marginal_cost(idx: int, has_seg: bool, has_patch: bool) -> int:
            if idx < n_seg_cand:
                return seg_stride + (0 if has_seg else 8 * self.dim)
            return patch_stride + (0 if has_patch else 4 * self.dim)

        chosen_seg: list[int] = []
        chosen_patch: list[int] = []
        used_bytes = _SEG_HEADER.size

        if len(cand_T) > 0:
            def rebuild_heap(cur_vec, err_sum, has_seg, has_patch, cur_step):
                c_vec = np.array(
                    [marginal_cost(i, has_seg, has_patch) for i in range(len(cand_T))], dtype=np.float64,
                )
                nxt_all = np.minimum(cand_T, cur_vec[None, :])
                g_all = (err_sum - np.square(nxt_all - target[None, :]).sum(axis=1, dtype=np.float64)) / c_vec
                new_heap = [
                    (-float(g), i, cur_step) for i, g in enumerate(g_all) if g > 0 and not picked[i]
                ]
                heapq.heapify(new_heap)
                return new_heap

            picked = np.zeros(len(cand_T), dtype=bool)
            step = 0
            heap = rebuild_heap(cur, cur_err_sum, False, False, step)

            while heap:
                remaining = bank_budget - used_bytes
                _, idx, last_step = heapq.heappop(heap)
                if picked[idx]:
                    continue
                had_seg, had_patch = bool(chosen_seg), bool(chosen_patch)
                cost = marginal_cost(idx, had_seg, had_patch)
                if cost > remaining:
                    continue
                if last_step != step:
                    nxt = np.minimum(cand_T[idx], cur)
                    g = float((cur_err_sum - np.square(nxt - target).sum(dtype=np.float64)) / cost)
                    if g > 0:
                        heapq.heappush(heap, (-g, idx, step))
                    continue

                picked[idx] = True
                used_bytes += cost
                if idx < n_seg_cand:
                    chosen_seg.append(idx)
                else:
                    chosen_patch.append(idx - n_seg_cand)
                cur = np.minimum(cur, cand_T[idx])
                cur_err_sum = float(np.square(cur - target).sum(dtype=np.float64))
                step += 1
                if (bool(chosen_seg) != had_seg) or (bool(chosen_patch) != had_patch):
                    heap = rebuild_heap(cur, cur_err_sum, bool(chosen_seg), bool(chosen_patch), step)

        # Fill any leftover budget (after probe saturation) from unused pool patches.
        chosen_core_patches = self.cand_patch_indices[chosen_patch].tolist() if chosen_patch else []
        remaining = bank_budget - used_bytes
        extra_overhead = 0 if chosen_core_patches else 4 * self.dim
        extra_slots = max(0, (remaining - extra_overhead) // patch_stride)
        if extra_slots > 0 and len(self.core_patch_codes) > len(chosen_core_patches):
            available_patches = np.setdiff1d(
                np.arange(len(self.core_patch_codes), dtype=np.intp),
                np.asarray(chosen_core_patches, dtype=np.intp),
                assume_unique=True,
            )
            take = min(int(extra_slots), len(available_patches))
            if take > 0:
                if take == len(available_patches):
                    chosen_core_patches.extend(available_patches.tolist())
                elif len(chosen_core_patches) == 0 and len(chosen_seg) == 0:
                    order = greedy_order(self.core_patches_hat[available_patches], take, self.seed)
                    chosen_core_patches.extend(available_patches[order].tolist())
                else:
                    refs = [self.core_patches_hat[chosen_core_patches]] if chosen_core_patches else []
                    if chosen_seg:
                        c_sel = self.cand_c_codes[chosen_seg].astype(np.float32) * self.scales_c[None, :]
                        refs.append(c_sel.astype(np.float32))
                    ref_pts = np.vstack(refs)
                    min_d = _knn_1(self.core_patches_hat[available_patches], ref_pts)
                    if take >= 4096:
                        top_idx = np.argsort(-min_d, kind="stable")[:take]
                        chosen_core_patches.extend(available_patches[top_idx].tolist())
                    else:
                        pool_keep = min(len(available_patches), max(take, min(4096, take * 2)))
                        top_pool = available_patches[np.argsort(-min_d, kind="stable")[:pool_keep]]
                        order = greedy_order(self.core_patches_hat[top_pool], take, self.seed)
                        chosen_core_patches.extend(top_pool[order].tolist())

        if not chosen_seg and not chosen_core_patches:
            chosen_core_patches.append(int(self.cand_patch_indices[0]))

        seg_idx = np.asarray(chosen_seg, dtype=np.intp)
        patch_idx = np.asarray(chosen_core_patches, dtype=np.intp)
        bank = SegmentBank(
            n_segments=len(seg_idx),
            n_patches=len(patch_idx),
            dim=self.dim,
            scales_c=self.scales_c if len(seg_idx) else np.empty(0, dtype=np.float32),
            scales_u=self.scales_u if len(seg_idx) else np.empty(0, dtype=np.float32),
            scales_p=self.scales_p if len(patch_idx) else np.empty(0, dtype=np.float32),
            c_codes=self.cand_c_codes[seg_idx] if len(seg_idx) else np.empty((0, self.dim), dtype=np.int8),
            u_codes=self.cand_u_codes[seg_idx] if len(seg_idx) else np.empty((0, self.dim), dtype=np.int8),
            t_bounds_f16=self.cand_t_bounds[seg_idx] if len(seg_idx) else np.empty((0, 2), dtype="<f2"),
            masks=self.cand_masks[seg_idx] if len(seg_idx) else np.empty(0, dtype=np.uint16),
            patch_codes=self.core_patch_codes[patch_idx] if len(patch_idx) else np.empty((0, self.dim), dtype=np.int8),
        )
        if bank.nbytes > bank_budget:
            raise ValueError(f"Segment bank exceeded budget: {bank.nbytes} > {bank_budget}")

        seg_bytes = len(seg_idx) * seg_stride + (8 * self.dim if len(seg_idx) else 0)
        patch_bytes = len(patch_idx) * patch_stride + (4 * self.dim if len(patch_idx) else 0)
        selected_bits = [int(self.cand_masks[i]).bit_count() for i in seg_idx]
        diagnostics = {
            **self.base_stats,
            "n_segments": int(len(seg_idx)),
            "n_patches": int(len(patch_idx)),
            "segment_bytes": int(seg_bytes),
            "patch_bytes": int(patch_bytes),
            "selected_mean_active_bits": float(np.mean(selected_bits)) if selected_bits else 0.0,
            "probe_rmse": float(np.sqrt(np.mean(np.square(cur - target)))),
            "segment_fit_s": self.setup_s + (perf_counter() - started),
            "unmasked_ablation": False,
        }
        self._fitted[budget] = (bank, diagnostics)
        if unmasked:
            return bank.with_all_masks_enabled(), {**diagnostics, "unmasked_ablation": True}
        return bank, diagnostics
