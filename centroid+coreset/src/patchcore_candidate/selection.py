"""Configuration and normal-only entry point for centroid coreset fitting."""

from dataclasses import asdict, dataclass, field

import numpy as np

from .centroid import CENTROID_METHODS, fit_centroid_models


@dataclass
class ExperimentConfig:
    budgets_bytes: list[int] = field(default_factory=lambda: [192 * 1024, 512 * 1024])
    methods: list[str] = field(default_factory=lambda: list(CENTROID_METHODS))
    max_bank_pool: int = 8192
    centroid_count: int = 32
    centroid_candidates: int = 1536
    centroid_probe_images: int = 16
    centroid_patches_per_image: int = 32
    centroid_tail_fraction: float = 0.05
    centroid_tail_weight: float = 0.5
    centroid_normalize: bool = True
    map_smoothing_sigma: float = 0.0
    seed: int = 0

    def validate(self):
        if not self.budgets_bytes or any(type(x) is not int or x < 1 for x in self.budgets_bytes):
            raise ValueError("budgets_bytes must contain positive integers")
        if len(set(self.budgets_bytes)) != len(self.budgets_bytes):
            raise ValueError("budgets_bytes must be unique")
        if not self.methods or len(set(self.methods)) != len(self.methods):
            raise ValueError("methods must be nonempty and unique")
        if set(self.methods) - set(CENTROID_METHODS):
            raise ValueError(f"Unknown methods; choose from {CENTROID_METHODS}")
        for name in (
            "max_bank_pool",
            "centroid_count",
            "centroid_candidates",
            "centroid_probe_images",
            "centroid_patches_per_image",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not np.isfinite(self.map_smoothing_sigma) or self.map_smoothing_sigma < 0:
            raise ValueError("map_smoothing_sigma must be finite and nonnegative")
        if not 0 < self.centroid_tail_fraction <= 1 or not 0 <= self.centroid_tail_weight <= 1:
            raise ValueError("Centroid tail fraction must be in (0, 1] and weight in [0, 1]")
        if type(self.centroid_normalize) is not bool:
            raise ValueError("centroid_normalize must be a boolean")
        return self

    @classmethod
    def from_dict(cls, value):
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        return cls(**value).validate()

    def to_dict(self):
        return asdict(self)


@dataclass
class SelectionResult:
    models: dict
    selections: list[dict]
    timing: dict


def select_models(build, calibration, config):
    """Fit from disjoint normal image grids shaped [images, rows, columns, features]."""
    config.validate()
    models, rows, timing = fit_centroid_models(
        np.asarray(build, np.float32), np.asarray(calibration, np.float32), config
    )
    return SelectionResult(models, rows, timing)
