"""Byte-budgeted banks with exhaustive nearest-neighbor scoring.

Files have a 32-byte little-endian header, optional per-feature float32
quantization scales, and a row-major payload. INT4 packs two signed values
per byte, with a zero padding nibble at the end of every odd-width row.
"""

from __future__ import annotations

import heapq
import math
import operator
import os
import struct
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

_MAGIC = b"PCBANK01"
_HEADER = struct.Struct("<8sB7xQQ")
_ENCODINGS = ("fp32", "fp16", "int8", "int4")
_SELECTORS = ("full", "random", "greedy", "centroid")
_FLOAT_DTYPES = {"fp32": np.dtype("<f4"), "fp16": np.dtype("<f2")}
_QUANT_LEVELS = {"int8": 127, "int4": 7}
_CANDIDATE_LIMIT = 32_768
_PROJECTION_DIM = 16
_BANK_BLOCK = 4_096
_QUERY_BLOCK = 512
_CUDA_CACHE_LIMIT = 512 * 1024**2


def _byte_layout(encoding: str, dim: int) -> tuple[int, int]:
    """Return fixed overhead and the cost of one additional row."""
    if encoding in _FLOAT_DTYPES:
        return _HEADER.size, dim * _FLOAT_DTYPES[encoding].itemsize
    return _HEADER.size + 4 * dim, dim if encoding == "int8" else (dim + 1) // 2


def row_capacity(encoding: str, dim: int, budget: int) -> int:
    """Rows that fit after accounting for the format header and all scales."""
    overhead, row_bytes = _byte_layout(encoding, dim)
    return max(0, (operator.index(budget) - overhead) // row_bytes)


@dataclass(frozen=True)
class Bank:
    """An immutable encoded bank. Decoded rows are temporary scoring inputs."""

    encoding: str
    count: int
    dim: int
    _scales: bytes
    _payload: bytes

    @property
    def nbytes(self) -> int:
        """Size of the serialized artifact, including metadata and padding."""
        return _HEADER.size + len(self._scales) + len(self._payload)

    def save(self, path: str | os.PathLike) -> None:
        """Atomically write a self-contained artifact to an existing directory."""
        path = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(
                    _HEADER.pack(_MAGIC, _ENCODINGS.index(self.encoding), self.count, self.dim)
                )
                stream.write(self._scales)
                stream.write(self._payload)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | os.PathLike) -> Bank:
        """Load the same representations and scales used by an in-memory bank."""
        with Path(path).open("rb") as stream:
            header = stream.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise ValueError("Incomplete memory bank header")
            magic, encoding_id, count, dim = _HEADER.unpack(header)
            if magic != _MAGIC or encoding_id >= len(_ENCODINGS) or not count or not dim:
                raise ValueError("Invalid memory bank header")
            encoding = _ENCODINGS[encoding_id]
            overhead, row_bytes = _byte_layout(encoding, dim)
            payload_bytes = count * row_bytes
            if os.fstat(stream.fileno()).st_size != overhead + payload_bytes:
                raise ValueError("Memory bank file size does not match its header")
            scales = stream.read(overhead - _HEADER.size)
            payload = stream.read(payload_bytes)
            if len(scales) != overhead - _HEADER.size or len(payload) != payload_bytes:
                raise ValueError("Incomplete memory bank data")
            scale_values = np.frombuffer(scales, dtype="<f4")
            if not np.isfinite(scale_values).all() or (scale_values <= 0).any():
                raise ValueError("Invalid memory bank quantization scales")
        return cls(encoding, count, dim, scales, payload)

    def _decode(self, start: int, stop: int) -> np.ndarray:
        rows = stop - start
        if self.encoding in _FLOAT_DTYPES:
            dtype = _FLOAT_DTYPES[self.encoding]
            return np.frombuffer(
                self._payload, dtype=dtype, count=rows * self.dim,
                offset=start * self.dim * dtype.itemsize,
            ).reshape(rows, self.dim).astype(np.float32, copy=False)

        scales = np.frombuffer(self._scales, dtype="<f4")
        if self.encoding == "int8":
            codes = np.frombuffer(
                self._payload, dtype=np.int8, count=rows * self.dim, offset=start * self.dim,
            ).reshape(rows, self.dim)
            return codes * scales

        stride = (self.dim + 1) // 2
        packed = np.frombuffer(
            self._payload, dtype=np.uint8, count=rows * stride, offset=start * stride,
        ).reshape(rows, stride)
        codes = np.empty((rows, self.dim), dtype=np.int8)
        codes[:, ::2] = packed & 0x0F
        codes[:, 1::2] = packed[:, :self.dim // 2] >> 4
        # Sign-extend four-bit two's-complement values.
        return ((codes ^ 8) - 8) * scales

    def vectors(self) -> np.ndarray:
        """Materialize an independent float32 matrix for diagnostics."""
        return self._decode(0, self.count).copy()

    def score(self, query: np.ndarray, device: str = "cpu") -> np.ndarray:
        """Return one exact nearest-row Euclidean distance per query.

        Every stored row is searched. The CPU uses float64 matrix products.
        CUDA uses float32 matrix products over the same decoded rows. Both
        bound temporary matrices by splitting the input along both row axes.
        """
        return self._score(query, device)

    def prepare(self, device: str = "cpu") -> Callable[[np.ndarray], np.ndarray]:
        """Return a scorer for repeated query batches on the requested device.

        CUDA caches decoded tiles when they fit in 512 MiB and one quarter
        of currently free device memory. Larger banks and CPU scoring
        stream one decoded tile at a time. Resident memory is separate
        from the serialized storage counted by nbytes.
        """
        if str(device) == "cpu":
            return self.score
        if str(device).split(":")[0] != "cuda":
            raise ValueError(f"Unsupported scoring device {device!r}; use cpu or cuda")

        import torch

        free, _ = torch.cuda.mem_get_info(device)
        tile_count = (self.count + _BANK_BLOCK - 1) // _BANK_BLOCK
        needed = 4 * (self.count * (2 * self.dim + 1) + tile_count * (self.dim + 1))
        direct = partial(self.score, device=device)
        if needed > min(_CUDA_CACHE_LIMIT, free // 4):
            return direct
        try:
            with torch.inference_mode():
                blocks = tuple(
                    self._cuda_block(start, device)
                    for start in range(0, self.count, _BANK_BLOCK)
                )
        except torch.cuda.OutOfMemoryError:
            return direct
        torch.cuda.synchronize(device)
        return partial(self._score, device=device, cuda_blocks=blocks)

    def _score(self, query: np.ndarray, device: str, cuda_blocks=None) -> np.ndarray:
        queries = np.asarray(query)
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"Queries must be a two-dimensional array with {self.dim} features")
        if not np.isfinite(queries).all():
            raise ValueError("Queries must contain only finite values")
        if not len(queries):
            return np.empty(0, dtype=np.float32)
        if str(device) == "cpu":
            return self._score_cpu(queries)
        if str(device).split(":")[0] == "cuda":
            return self._score_cuda(queries, device, cuda_blocks)
        raise ValueError(f"Unsupported scoring device {device!r}; use cpu or cuda")

    def _score_cpu(self, queries: np.ndarray) -> np.ndarray:
        queries = np.asarray(queries, dtype=np.float64)
        best = np.full(len(queries), np.inf)
        roundoff = 8 * (self.dim + 2) * np.finfo(np.float64).eps
        for bank_start in range(0, self.count, _BANK_BLOCK):
            bank = self._decode(bank_start, min(bank_start + _BANK_BLOCK, self.count))
            bank = bank.astype(np.float64)
            origin = bank.mean(axis=0)
            centered_bank = bank - origin
            bank_norms = np.einsum("ij,ij->i", centered_bank, centered_bank)
            max_bank_norm = bank_norms.max()
            for start in range(0, len(queries), _QUERY_BLOCK):
                end = start + _QUERY_BLOCK
                query_block = queries[start:end]
                centered_query = query_block - origin
                query_norms = np.einsum("ij,ij->i", centered_query, centered_query)
                squared = centered_query @ centered_bank.T
                squared *= -2
                squared += bank_norms[None, :]
                squared += query_norms[:, None]
                nearest_indices = squared.argmin(axis=1)
                nearest = bank[nearest_indices]
                delta = query_block - nearest
                direct = np.einsum("ij,ij->i", delta, delta)
                if len(bank) > 1:
                    # Resolve numerically ambiguous matrix-product rankings directly.
                    indices = np.arange(len(query_block))
                    threshold = squared[indices, nearest_indices]
                    threshold += roundoff * (query_norms + max_bank_norm)
                    squared[indices, nearest_indices] = np.inf
                    fuzzy = np.flatnonzero((direct > 0) & (squared.min(axis=1) <= threshold))
                    for row in fuzzy:
                        alternatives = bank[squared[row] <= threshold[row]]
                        delta = query_block[row] - alternatives
                        direct[row] = min(direct[row], np.einsum("ij,ij->i", delta, delta).min())
                np.minimum(best[start:end], direct, out=best[start:end])
        return np.sqrt(best).astype(np.float32)

    def _cuda_block(self, start, device):
        import torch

        decoded = self._decode(start, min(start + _BANK_BLOCK, self.count))
        # FP32 decoding can return a read-only view of the serialized bytes.
        bank = torch.from_numpy(np.require(decoded, requirements="W")).to(device)
        origin = bank.mean(dim=0)
        centered = bank - origin
        norms = (centered * centered).sum(dim=1)
        return bank, origin, centered, norms, norms.max()

    def _score_cuda(self, queries: np.ndarray, device: str, blocks) -> np.ndarray:
        import torch

        with torch.inference_mode():
            queries = torch.as_tensor(
                np.ascontiguousarray(queries, dtype=np.float32), device=device,
            )
            best = torch.full((len(queries),), math.inf, dtype=queries.dtype, device=device)
            roundoff = 8 * (self.dim + 2) * torch.finfo(queries.dtype).eps
            if blocks is None:
                blocks = (
                    self._cuda_block(start, device)
                    for start in range(0, self.count, _BANK_BLOCK)
                )
            for bank, origin, centered_bank, bank_norms, max_bank_norm in blocks:
                for start in range(0, len(queries), _QUERY_BLOCK):
                    end = start + _QUERY_BLOCK
                    query_block = queries[start:end]
                    centered_query = query_block - origin
                    query_norms = (centered_query * centered_query).sum(dim=1)
                    squared = (centered_query @ centered_bank.T).mul_(-2)
                    squared.add_(bank_norms[None, :]).add_(query_norms[:, None])
                    distances, indices = torch.topk(squared, k=min(2, len(bank)), largest=False)
                    nearest = bank[indices[:, 0]]
                    delta = query_block - nearest
                    direct = (delta * delta).sum(dim=1)
                    if len(bank) > 1:
                        tolerance = roundoff * (query_norms + max_bank_norm)
                        fuzzy = (direct > 0) & (distances[:, 1] <= distances[:, 0] + tolerance)
                        uncertain_queries = query_block[fuzzy]
                        if len(uncertain_queries):
                            # Direct differences avoid cancellation near a tie.
                            accurate = torch.cdist(
                                uncertain_queries, bank, compute_mode="donot_use_mm_for_euclid_dist"
                            )
                            direct[fuzzy] = accurate.min(dim=1).values.square()
                    best[start:end] = torch.minimum(best[start:end], direct)
            return best.sqrt_().cpu().numpy()


def _candidate_projection(candidates: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if candidates.shape[1] <= _PROJECTION_DIM:
        return candidates
    # Use one seeded projection per pool, independent of precision and requested count.
    shape = (candidates.shape[1], _PROJECTION_DIM)
    projection = rng.choice((-1.0, 1.0), size=shape).astype(np.float32)
    projection /= math.sqrt(_PROJECTION_DIM)
    return candidates @ projection


def _greedy_indices(projected: np.ndarray, count: int, weights=None) -> np.ndarray:
    """Farthest-first traversal starting from the pool point farthest from its mean."""
    chosen = np.empty(count, dtype=np.intp)
    distances = np.full(len(projected), np.inf, dtype=projected.dtype)
    residual = np.empty_like(projected)
    np.subtract(projected, projected.mean(axis=0), out=residual)
    start = np.einsum("ij,ij->i", residual, residual)
    if weights is not None:
        weights = np.square(weights)
        start *= weights
    chosen[0] = start.argmax()
    distances[chosen[0]] = -np.inf
    for index in range(1, count):
        np.subtract(projected, projected[chosen[index - 1]], out=residual)
        squared = np.einsum("ij,ij->i", residual, residual)
        np.minimum(distances, squared, out=distances)
        choice = (distances if weights is None else distances * weights).argmax()
        chosen[index] = choice
        distances[choice] = -np.inf
    return chosen


def greedy_order(vectors, count, seed, weights=None):
    """Select indices on the supplied pool using the standard seeded projection."""
    if not 1 <= count <= len(vectors):
        raise ValueError("Coreset size must lie between one and the candidate pool size")
    return _greedy_indices(_candidate_projection(vectors, np.random.default_rng(seed)), count, weights)


def _centroid_vectors(candidates: np.ndarray, projected: np.ndarray, count: int) -> np.ndarray:
    """Split the leaf with largest SSE along its highest-variance projected axis."""
    groups = [np.arange(len(candidates))]
    queue = []

    def add_split(group_id: int) -> None:
        group = groups[group_id]
        if len(group) > 1:
            variance = projected[group].var(axis=0, dtype=np.float64)
            heapq.heappush(queue, (-variance.sum() * len(group), group_id, variance.argmax()))

    add_split(0)
    while len(groups) < count:
        _, group_id, axis = heapq.heappop(queue)
        group = groups[group_id]
        ordered = group[np.argsort(projected[group, axis], kind="stable")]
        midpoint = len(ordered) // 2
        groups[group_id] = ordered[:midpoint]
        groups.append(ordered[midpoint:])
        add_split(group_id)
        add_split(len(groups) - 1)

    return np.stack([candidates[group].mean(axis=0, dtype=np.float64) for group in groups]).astype(
        np.float32
    )


def _select(vectors: np.ndarray, selector: str, count: int, seed: int) -> np.ndarray:
    if selector == "full":
        return vectors
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(vectors))
    if selector == "random":
        return vectors[order[:count]]

    candidates = vectors[order[:_CANDIDATE_LIMIT]]
    pool_count = min(count, len(candidates))
    if selector == "centroid" and pool_count == len(candidates):
        return vectors[order[:count]]

    # Projection and traversal are invariant to rescaling of the entire pool.
    # Scale very large or very small data before the float32 squared distances.
    magnitude = max(abs(float(candidates.min())), abs(float(candidates.max())))
    projected_input = candidates
    if magnitude and not 1e-12 <= magnitude <= 1e12:
        projected_input = (candidates.astype(np.float64) / magnitude).astype(np.float32)
    projected = _candidate_projection(projected_input, rng)
    if selector == "greedy":
        rows = candidates[_greedy_indices(projected, pool_count)]
    else:
        rows = _centroid_vectors(candidates, projected, pool_count)
    if count > pool_count:
        rows = np.concatenate((rows, vectors[order[pool_count:count]]))
    return rows


def _symmetric_scales(rows: np.ndarray, levels: int) -> np.ndarray:
    low, high = rows.min(axis=0), rows.max(axis=0)
    magnitude = np.maximum(np.abs(low), np.abs(high))
    float32_limit = np.finfo(np.float32).max
    largest_scale = np.float32(float(float32_limit) / levels)
    if float(largest_scale) * levels > float(float32_limit):
        largest_scale = np.nextafter(largest_scale, np.float32(0))
    smallest_scale = np.nextafter(np.float32(0), np.float32(1))
    scales = np.asarray(magnitude / levels, dtype="<f4")
    np.clip(scales, smallest_scale, largest_scale, out=scales)
    scales[magnitude == 0] = 1
    return scales


def quantize_int8(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel symmetric float32 scales and signed INT8 codes."""
    rows = np.asarray(rows, dtype=np.float32)
    levels = _QUANT_LEVELS["int8"]
    scales = _symmetric_scales(rows, levels)
    codes = np.empty(rows.shape, dtype=np.int8)
    for start in range(0, len(rows), _BANK_BLOCK):
        stop = min(start + _BANK_BLOCK, len(rows))
        values = rows[start:stop] / scales
        np.rint(values, out=values)
        np.clip(values, -levels, levels, out=values)
        codes[start:stop] = values.astype(np.int8)
    return scales, codes


def _encode(rows: np.ndarray, encoding: str) -> tuple[bytes, bytes]:
    if encoding in _FLOAT_DTYPES:
        with np.errstate(over="ignore"):
            encoded = rows.astype(_FLOAT_DTYPES[encoding], copy=False)
        if encoding == "fp16" and not np.isfinite(encoded).all():
            raise ValueError("Some selected features exceed the finite fp16 range")
        return b"", encoded.tobytes()

    if encoding == "int8":
        scales, codes = quantize_int8(rows)
        return scales.tobytes(), codes.view(np.uint8).tobytes()

    levels = _QUANT_LEVELS[encoding]
    scales = _symmetric_scales(rows, levels)
    count, dim = rows.shape
    stride = _byte_layout(encoding, dim)[1]
    payload = np.empty((count, stride), dtype=np.uint8)
    for start in range(0, count, _BANK_BLOCK):
        stop = min(start + _BANK_BLOCK, count)
        values = rows[start:stop] / scales
        np.rint(values, out=values)
        np.clip(values, -levels, levels, out=values)
        codes = values.astype(np.int8).view(np.uint8) & 0x0F
        payload[start:stop] = codes[:, ::2]
        payload[start:stop, :dim // 2] |= codes[:, 1::2] << 4
    return scales.tobytes(), payload.tobytes()


def fit_bank(
    vectors: np.ndarray,
    selector: str,
    encoding: str,
    budget: int | None,
    seed: int,
    *,
    row_limit: int | None = None,
) -> Bank:
    """Fit a bank using training rows and an optional actual serialized byte limit.

    Count is the largest feasible number of rows up to the source size and
    optional row limit. The full selector always requires room for every row.
    Selection depends on count and seed, never on encoding. Random and greedy
    orders are nested across counts. Greedy and centroid use the same seeded
    candidate pool of at most 32,768 rows and a signed random projection to
    16 dimensions when input dimension exceeds 16. Above the candidate cap,
    both append distinct random rows outside that pool. Centroid rows are
    means in the original embedding space, with singleton leaves yielding
    original points.
    """
    if selector not in _SELECTORS:
        raise ValueError(f"Unknown selector {selector!r}; use one of {_SELECTORS}")
    if encoding not in _ENCODINGS:
        raise ValueError(f"Unknown encoding {encoding!r}; use one of {_ENCODINGS}")
    rows = np.asarray(vectors, dtype=np.float32)
    if rows.ndim != 2 or min(rows.shape) == 0 or not np.isfinite(rows).all():
        raise ValueError("Training vectors must be a nonempty, finite two-dimensional array")
    count, dim = rows.shape
    if row_limit is not None:
        if operator.index(row_limit) <= 0:
            raise ValueError("row_limit must be positive")
        count = min(count, operator.index(row_limit))
    if budget is not None:
        count = min(count, row_capacity(encoding, dim, budget))
    if count < 1:
        raise ValueError("Byte budget cannot hold even one row with the required metadata")
    if selector == "full" and count != len(rows):
        raise ValueError("The full selector requires room for every training row")
    selected = _select(rows, selector, count, operator.index(seed))
    scales, payload = _encode(selected, encoding)
    return Bank(encoding, count, dim, scales, payload)
