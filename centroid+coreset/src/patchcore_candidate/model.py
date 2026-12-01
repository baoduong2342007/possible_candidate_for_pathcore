"""Portable detector with a strict budget on the entire serialized model.npz."""

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .numerics import matrix, nearest, supported_nearest, unit_rows


@dataclass
class BudgetMemory:
    bank: np.ndarray
    mean: np.ndarray
    projection: np.ndarray
    support_offsets: np.ndarray | None = None
    normalize: bool = False

    def __post_init__(self):
        if self.support_offsets is None:
            self.bank = matrix(self.bank, "bank")
            if self.normalize:
                raise ValueError("Normalization requires the version 2 bank format")
        else:
            self.bank = np.ascontiguousarray(self.bank)
            if (
                self.bank.dtype != np.float16
                or self.bank.ndim != 2
                or min(self.bank.shape) == 0
                or not np.isfinite(self.bank).all()
            ):
                raise ValueError("Version 2 bank must contain finite FP16 rows")
            self.support_offsets = np.asarray(self.support_offsets)
            if (
                self.support_offsets.dtype != np.float16
                or self.support_offsets.shape != (len(self.bank),)
                or not np.isfinite(self.support_offsets).all()
                or (self.support_offsets < 0).any()
                or type(self.normalize) is not bool
            ):
                raise ValueError(
                    "Version 2 needs nonnegative FP16 offsets and a normalization flag"
                )
        self.mean = np.asarray(self.mean, dtype=np.float32)
        self.projection = np.asarray(self.projection, dtype=np.float32)
        if self.mean.ndim != 1 or self.projection.ndim != 2:
            raise ValueError("Invalid transform shapes")
        if self.projection.size:
            if self.projection.shape != (len(self.mean), self.bank.shape[1]):
                raise ValueError("Projection and bank shapes disagree")
        elif self.mean.size or self.projection.shape != (0, 0):
            raise ValueError("Identity model must have empty mean and projection")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.projection).all():
            raise ValueError("Transform contains nonfinite values")

    @property
    def dimension(self):
        return self.bank.shape[1]

    @property
    def input_dimension(self):
        return len(self.mean) if self.projection.size else self.dimension

    def transform(self, query):
        query = matrix(query, "query")
        if query.shape[1] != self.input_dimension:
            raise ValueError("Query feature dimension does not match the model")
        if self.projection.size:
            query = (query - self.mean) @ self.projection
        return unit_rows(query) if self.normalize else query

    def score(self, query):
        """Patch scores are Euclidean 1-NN distances; higher means more anomalous."""
        features = self.transform(query)
        if self.support_offsets is not None:
            return supported_nearest(features, self.bank, self.support_offsets)
        return np.sqrt(nearest(features, self.bank)[0])

    def to_bytes(self):
        stream = io.BytesIO()
        fields = dict(bank=self.bank, mean=self.mean, projection=self.projection)
        version = 1
        if self.support_offsets is not None:
            version = 2
            fields.update(support_offsets=self.support_offsets, normalize=np.array(self.normalize))
        np.savez(stream, **fields, format_version=np.array([version], dtype=np.int64))
        return stream.getvalue()

    def storage(self):
        parts = {
            "bank_bytes": self.bank.nbytes,
            "mean_bytes": self.mean.nbytes,
            "projection_bytes": self.projection.nbytes,
        }
        if self.support_offsets is not None:
            parts["support_offset_bytes"] = self.support_offsets.nbytes
        # The version array and NPZ headers are included in container_bytes.
        payload_bytes = sum(parts.values())
        parts["artifact_bytes"] = len(self.to_bytes())
        parts["container_bytes"] = parts["artifact_bytes"] - payload_bytes
        return parts

    def save(self, path, budget_bytes=None):
        payload = self.to_bytes()
        if budget_bytes is not None and len(payload) > budget_bytes:
            raise ValueError("Serialized model exceeds its storage budget")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return len(payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            base = {"bank", "mean", "projection", "format_version"}
            version = saved["format_version"].tolist() if "format_version" in saved else None
            if version == [1] and set(saved.files) == base:
                return cls(saved["bank"], saved["mean"], saved["projection"])
            if version == [2] and set(saved.files) == base | {"support_offsets", "normalize"}:
                flag = saved["normalize"]
                if flag.shape != () or flag.dtype != np.bool_:
                    raise ValueError("Invalid normalization flag")
                return cls(
                    saved["bank"],
                    saved["mean"],
                    saved["projection"],
                    saved["support_offsets"],
                    flag.item(),
                )
            raise ValueError("Unexpected model format or archive fields")
