"""Multiscale-Subspace v2: Sub-megabyte training-free visual anomaly detection and localization."""

from .detector import Detector, fit_bank, pack_bank, predict_image
from .encoder import ARCH_SPECS, EARLY_BLOCKS, SIZES, V2_BLOCKS, V3_BLOCKS, V3_SIZE, load_encoder, prepare_encoder

__all__ = [
    "ARCH_SPECS",
    "Detector",
    "EARLY_BLOCKS",
    "SIZES",
    "V2_BLOCKS",
    "V3_BLOCKS",
    "V3_SIZE",
    "fit_bank",
    "load_encoder",
    "pack_bank",
    "predict_image",
    "prepare_encoder",
]
__version__ = "2.0.0"
