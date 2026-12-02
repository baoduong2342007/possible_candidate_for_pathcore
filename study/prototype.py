"""PCA and e-means candidate built from image-disjoint normal reference data."""

import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .bank import fit_bank, greedy_order, row_capacity
from .protocol import DEFAULT_EXPANSION, DEFAULT_PCA_DIM, LADDER_SELECTORS, POOL_FULL

_PCA_HEADER = struct.Struct("<8sII")
_PCA_MAGIC = b"PCPCA001"
MAX_POOL = 32768
EPOCHS = 5
SMALL_CLUSTER_QUANTILE = .10
ISOLATION_QUANTILE = .90
PENALTY = .50
HARD_FRACTION = .01
PROJECT_CHUNK = 65536


def projection_bytes(input_dim, dimensions):
    return _PCA_HEADER.size + 4 * input_dim + 2 * input_dim * dimensions if dimensions else 0


@dataclass(frozen=True)
class Projection:
    mean: np.ndarray
    basis: np.ndarray

    @classmethod
    def fit(cls, rows, dimensions):
        if not 0 < dimensions <= min(rows.shape):
            raise ValueError(f"PCA needs at least {dimensions} source rows and channels")
        mean = rows.mean(axis=0, dtype=np.float64).astype("<f4")
        centered = rows.astype(np.float64) - mean
        _, directions = np.linalg.eigh(centered.T @ centered)
        basis = directions[:, -dimensions:][:, ::-1].copy()
        # Resolve the arbitrary sign so saved axes are more stable across retries.
        sign_rows = np.abs(basis).argmax(axis=0)
        signs = np.where(basis[sign_rows, np.arange(dimensions)] < 0, -1.0, 1.0)
        basis *= signs
        return cls(mean, basis.astype("<f2"))

    @property
    def nbytes(self):
        return projection_bytes(*self.basis.shape)

    def transform(self, rows):
        return (rows - self.mean) @ self.basis.astype(np.float32)

    def prepare(self, bank, device):
        search = bank.prepare(device)
        basis = self.basis.astype(np.float32)

        def score(rows):
            return search((rows - self.mean) @ basis)

        return score

    def save(self, path):
        src, dst = self.basis.shape
        Path(path).write_bytes(_PCA_HEADER.pack(_PCA_MAGIC, src, dst)
                               + self.mean.tobytes() + self.basis.tobytes())

    @classmethod
    def load(cls, path):
        data = Path(path).read_bytes()
        if len(data) < _PCA_HEADER.size:
            raise ValueError("Incomplete PCA header")
        marker, src, dst = _PCA_HEADER.unpack_from(data)
        size = projection_bytes(src, dst)
        if marker != _PCA_MAGIC or not 0 < dst <= src or len(data) != size:
            raise ValueError("Invalid PCA artifact")
        mean = np.frombuffer(data, "<f4", src, _PCA_HEADER.size)
        basis = np.frombuffer(data, "<f2", src * dst, _PCA_HEADER.size + 4 * src).reshape(src, dst)
        if not np.isfinite(mean).all() or not np.isfinite(basis).all():
            raise ValueError("Nonfinite PCA coefficients")
        return cls(mean, basis)


def centre_support(labels, image_ids, count):
    """Return patch counts and distinct normal-image counts per center."""
    counts = np.bincount(labels, minlength=count)
    pairs = np.unique(labels.astype(np.int64) * (int(image_ids.max()) + 1) + image_ids)
    images = np.bincount(pairs // (int(image_ids.max()) + 1), minlength=count)
    return counts, images


def fit_centers(rows, count, seed, algorithm):
    try:
        import faiss
        from faiss.contrib.e_means import NumpyEmeans
    except ImportError as exc:
        raise RuntimeError("Install the prototype dependency: pip install faiss-cpu==1.16.0") from exc

    if algorithm == "lloyd":
        model = faiss.Kmeans(rows.shape[1], count, niter=25, nredo=1, seed=seed,
                             min_points_per_centroid=1, max_points_per_centroid=len(rows))
        model.train(rows)
        centers = model.centroids
    else:
        model = NumpyEmeans(rows.shape[1], count, nepochs=EPOCHS, seed=seed)
        centers, _ = model.train(rows)
    centers = np.ascontiguousarray(centers, dtype=np.float32)
    # Reassign after finalization rather than using the training pass labels.
    _, indices = faiss.knn(rows, centers, 1)
    return centers, indices[:, 0]


def suspicious_centers(patch_counts, image_counts, distances):
    low_mass = patch_counts <= np.quantile(patch_counts, SMALL_CLUSTER_QUANTILE)
    isolated = distances > np.quantile(distances, ISOLATION_QUANTILE)
    return low_mass & isolated, low_mass & isolated & (image_counts <= 1)


class PrototypeFit:
    def __init__(self, features, seed, dimensions=DEFAULT_PCA_DIM):
        start = perf_counter()
        size = int(np.prod(features.shape[:-1]))
        self.features = features
        indexes = np.random.default_rng(seed).permutation(size)[:MAX_POOL]
        self.raw = np.ascontiguousarray(features.reshape(size, -1)[indexes], dtype=np.float32)
        self.image_ids = indexes // int(np.prod(features.shape[1:-1]))
        self.seed = seed
        self.projection = Projection.fit(self.raw, dimensions) if dimensions else None
        self.projected = (
            np.ascontiguousarray(self.projection.transform(self.raw)) if self.projection else self.raw
        )
        self.pca_fit_project_s = perf_counter() - start if self.projection else 0.0
        self._clusters = OrderedDict()

    def _cluster(self, count, algorithm, late):
        import faiss

        start = perf_counter()
        rows = self.raw if late else self.projected
        centers, labels = fit_centers(rows, count, self.seed, algorithm)
        patch_counts, image_counts = centre_support(labels, self.image_ids, count)
        fit_time = perf_counter() - start
        distances = faiss.knn(centers, centers, 2)[0][:, 1] if count > 1 else np.zeros(count)
        flags, single_image = suspicious_centers(patch_counts, image_counts, distances)
        return centers, patch_counts, distances, flags, single_image, fit_time

    def _all_rows(self):
        """Every build patch in the fitted space, projected in bounded chunks."""
        rows = self.features.reshape(-1, self.features.shape[-1])
        if self.projection is None:
            return np.ascontiguousarray(rows, dtype=np.float32)
        out = np.empty((len(rows), self.projection.basis.shape[1]), dtype=np.float32)
        for start in range(0, len(rows), PROJECT_CHUNK):
            chunk = np.asarray(rows[start:start + PROJECT_CHUNK], dtype=np.float32)
            out[start:start + len(chunk)] = self.projection.transform(chunk)
        return out

    def fit_reference(self, selector):
        """Unbudgeted FP32 ladder reference: the projected pool or every projected build patch."""
        if selector not in LADDER_SELECTORS:
            raise ValueError(f"Unknown ladder reference {selector!r}")
        rows = self.projected if selector == POOL_FULL else self._all_rows()
        bank = fit_bank(rows, "full", "fp32", None, self.seed)
        return bank, {"build_patch_pool": len(self.projected), "reference_rows": len(rows),
                      "pca_fit_project_s": self.pca_fit_project_s}

    def fit(self, selector, encoding, budget, expansion=DEFAULT_EXPANSION):
        bank_budget = budget - (self.projection.nbytes if self.projection else 0)
        maximum = row_capacity(encoding, self.projected.shape[1], bank_budget)
        if maximum < 1:
            raise ValueError(f"{budget} bytes cannot store PCA and a {encoding} bank row")
        limit = min(maximum, len(self.projected))
        diagnostics = {"build_patch_pool": len(self.projected), "byte_row_capacity": maximum,
                       "pca_fit_project_s": self.pca_fit_project_s}
        if selector == "pca_greedy":
            rows = self.projected[greedy_order(self.projected, limit, self.seed)]
        else:
            rows, detail = self._select_centers(selector, limit, expansion)
            diagnostics.update(detail)
        bank = fit_bank(rows, "full", encoding, bank_budget, self.seed)
        return bank, diagnostics

    def _select_centers(self, selector, limit, expansion):
        late = selector == "emeans_late"
        direct = selector == "emeans_only"
        algorithm = "lloyd" if selector == "lloyd_greedy" else "emeans"
        count = limit if direct else min(expansion * limit, max(limit, len(self.projected) // 2))
        key = (count, algorithm, late)
        if key not in self._clusters:
            self._clusters[key] = self._cluster(*key)
            if len(self._clusters) > 4:
                self._clusters.popitem(last=False)
        self._clusters.move_to_end(key)
        centers, patch_counts, distances, flags, recurrent_flags, fit_seconds = self._clusters[key]
        weights = np.ones(len(centers), dtype=np.float32)
        keep = np.arange(len(centers))
        if selector == "emeans_hard":
            suspects = np.flatnonzero(flags)
            rank = np.lexsort((suspects, -distances[suspects], patch_counts[suspects]))
            cap = min(len(centers) - limit, int(len(centers) * HARD_FRACTION))
            keep = np.setdiff1d(keep, suspects[rank[:cap]], assume_unique=True)
        elif selector in ("emeans_soft", "emeans_soft_count"):
            suspect = recurrent_flags if selector == "emeans_soft" else flags
            weights[suspect] = PENALTY
        if direct or len(keep) <= limit:
            selected = keep
        else:
            selected = keep[greedy_order(centers[keep], limit, self.seed, weights[keep])]
        selected_centers = centers[selected]
        return (self.projection.transform(selected_centers) if late else selected_centers), {
            "requested_centers": count,
            "effective_expansion": count / limit,
            "cluster_fit_assign_s": fit_seconds,
            "witnessed_centers": int((patch_counts > 0).sum()),
            "candidate_centers": len(keep),
            "small_isolated_centers": int(flags.sum()),
            "single_image_suspects": int(recurrent_flags.sum()),
            "recurring_small_isolated_centers": int((flags & ~recurrent_flags).sum()),
            "small_isolated_centers_selected": int(flags[selected].sum()),
            "single_image_suspects_selected": int(recurrent_flags[selected].sum()),
            "zero_support_centers_selected": int((patch_counts[selected] == 0).sum()),
            "recurring_small_isolated_centers_selected": int((flags & ~recurrent_flags)[selected].sum()),
        }
