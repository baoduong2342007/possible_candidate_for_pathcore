"""Use official MVTec layouts and keep all masks at native resolution."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Sample:
    path: Path
    image_id: str
    mask: Path | None = None


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def samples_in(root, directory):
    files = sorted(path for path in directory.iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise ValueError(f"No images found in {directory}")
    return [Sample(path, path.relative_to(root).as_posix()) for path in files]


def normal_splits(root, category, phase):
    folder = root / category
    train = samples_in(root, folder / "train" / "good")
    ordered = sorted(train, key=lambda s: sha256(("normal-v1/" + s.image_id).encode()).digest())
    n_probe = max(2, round(len(ordered) * 0.10))
    if phase == "external":
        calibration = samples_in(root, folder / "validation" / "good")
        reserve = 0
    else:
        # A predetermined hash orders images without using file contents or defect data.
        reserve = max(2, round(len(ordered) * 0.20))
        calibration = ordered[:reserve]
    probe, build = ordered[reserve:reserve + n_probe], ordered[reserve + n_probe:]
    if not build:
        raise ValueError(f"{category}: insufficient normal training images for disjoint splits")
    groups = {"build": build, "probe": probe, "calibration": calibration}
    signatures = {}
    for split, samples in groups.items():
        for sample in samples:
            checksum = digest(sample.path)
            previous = signatures.setdefault(checksum, split)
            if previous != split:
                raise ValueError(f"Duplicate across two normal roles: {sample.image_id}")
    return groups, signatures


def test_split(root, category, phase):
    folder = root / category
    external = phase == "external"
    test = folder / ("test_public" if external else "test")
    mask_root = test / "ground_truth" if external else folder / "ground_truth"
    test_samples = []
    for label in sorted(test.iterdir()):
        if not label.is_dir() or label.name.startswith(".") or label.name == "ground_truth":
            continue
        for sample in samples_in(root, label):
            if label.name == "good":
                test_samples.append(sample)
                continue
            mask = mask_root / label.name / f"{sample.path.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(f"Missing native mask for {sample.image_id}: {mask}")
            test_samples.append(Sample(sample.path, sample.image_id, mask))
    if not any(s.mask is None for s in test_samples) or not any(s.mask for s in test_samples):
        raise ValueError(f"{category}: need both normal and defective test images")
    return test_samples


def image_shape(sample):
    with Image.open(sample.path) as image:
        return image.height, image.width


def native_mask(sample, shape):
    if sample.mask is None:
        return np.zeros(shape, dtype=bool)
    with Image.open(sample.mask) as mask:
        binary = np.asarray(mask)
        # Preserve palette indices and the official white foreground convention.
        if binary.ndim == 3:
            binary = binary[..., :3].max(axis=-1)
        binary = binary > 0
    if binary.shape != shape or not binary.any():
        raise ValueError(f"Invalid or empty mask {sample.mask}: {binary.shape}, expected {shape}")
    return binary
