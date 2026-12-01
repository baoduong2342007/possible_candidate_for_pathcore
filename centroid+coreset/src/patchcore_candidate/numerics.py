"""Validated, blockwise numerical building blocks; no full query-by-bank matrix."""

import numpy as np


def matrix(value, name="features"):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite 2D array")
    return np.ascontiguousarray(x)


def nearest(query, bank, query_block=256, bank_block=1024):
    """Return squared Euclidean distance and index, with deterministic tie breaking."""
    return _nearest(matrix(query, "query"), matrix(bank, "bank"), query_block, bank_block)


def squared_l2(a, b):
    """Pairwise squared Euclidean distances for two float64 blocks."""
    distances = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.maximum(distances, 0, out=distances)


def unit_rows(features):
    # Keep zero descriptors at zero. Use the same transform at fit and inference.
    norms = np.linalg.norm(features.astype(np.float64), axis=1, keepdims=True)
    return (features / np.where(norms > 0, norms, 1)).astype(np.float32)


def supported_nearest(query, bank, offsets, query_block=256, bank_block=256):
    """Score Euclidean distance plus a per-row offset, before taking the minimum.

    The validated model keeps its bank in storage precision. Only the block
    currently being scored is decoded to the distance accumulator's precision.
    """
    return _nearest(query, bank, query_block, bank_block, offsets)[0]


def _nearest(q, b, query_block, bank_block, offsets=None):
    if q.shape[1] != b.shape[1] or query_block < 1 or bank_block < 1:
        raise ValueError("Incompatible dimensions or nonpositive block size")
    distances = np.empty(len(q), dtype=np.float64)
    indices = np.empty(len(q), dtype=np.int64)
    for start in range(0, len(q), query_block):
        # Float64 avoids cancellation for nearby, high-magnitude descriptors.
        a = q[start : start + query_block].astype(np.float64)
        best = np.full(len(a), np.inf)
        ix = np.zeros(len(a), dtype=np.int64)
        for offset in range(0, len(b), bank_block):
            z = b[offset : offset + bank_block].astype(np.float64)
            d = squared_l2(a, z)
            if offsets is not None:
                np.sqrt(d, out=d)
                d += offsets[offset : offset + len(z)]
            local = d.argmin(axis=1)
            val = d[np.arange(len(a)), local]
            update = val < best
            best[update], ix[update] = val[update], local[update] + offset
        distances[start : start + len(a)] = best
        indices[start : start + len(a)] = ix
    return distances, indices


def sample_rows(x, limit, seed):
    if limit < 1:
        raise ValueError("Sampling limit must be positive")
    if len(x) <= limit:
        return x
    ids = np.sort(np.random.default_rng(seed).choice(len(x), limit, replace=False))
    return x[ids]


def bank_order(x, count, seed=0, method="coreset"):
    """Seeded farthest-first traversal, or seeded random sampling, without duplicates."""
    x = matrix(x)
    if not 1 <= count <= len(x):
        raise ValueError("Bank count must be in [1, number of available patches]")
    rng = np.random.default_rng(seed)
    if method == "random":
        return rng.permutation(len(x))[:count]
    if method != "coreset":
        raise ValueError("Sampler must be 'coreset' or 'random'")
    result = np.empty(count, dtype=np.int64)
    available = np.ones(len(x), dtype=bool)
    best = np.full(len(x), np.inf)
    chosen = int(rng.integers(len(x)))
    for i in range(count):
        result[i] = chosen
        available[chosen] = False
        # One point at a time, bounded temporary memory even for a large patch pool.
        for start in range(0, len(x), 4096):
            delta = x[start : start + 4096].astype(np.float64) - x[chosen]
            dist = np.einsum("ij,ij->i", delta, delta)
            best[start : start + len(delta)] = np.minimum(best[start : start + len(delta)], dist)
        best[~available] = -np.inf
        chosen = int(best.argmax())
    return result
