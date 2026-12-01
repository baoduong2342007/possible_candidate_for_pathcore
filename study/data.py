"""Use official MVTec, VisA, and KolektorSDD2 layouts with native-resolution masks."""

import csv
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


def _visa_split_csv(root):
    for candidate in (root / "split_csv" / "1cls.csv", root / "1cls.csv"):
        if candidate.is_file():
            return candidate
    return None


def _visa_csv_rows(root, category, split_name):
    csv_path = _visa_split_csv(root)
    if csv_path is None:
        return None
    samples = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            obj = (row.get("object") or row.get("object_name") or "").strip()
            split = (row.get("split") or row.get("set_type") or "").strip().lower()
            if obj != category or split != split_name:
                continue
            label = (row.get("label") or "").strip().lower()
            rel_image = (row.get("image") or row.get("image_path") or "").strip()
            rel_mask = (row.get("mask") or row.get("mask_path") or "").strip()
            image_path = root / rel_image
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing VisA image: {image_path}")
            if label in ("normal", "good"):
                samples.append(Sample(image_path, Path(rel_image).as_posix()))
            elif split_name == "train":
                raise ValueError(f"VisA train split contains anomalous image: {rel_image}")
            else:
                if not rel_mask or not (root / rel_mask).is_file():
                    raise FileNotFoundError(f"Missing VisA mask for {rel_image}: {rel_mask}")
                samples.append(Sample(image_path, Path(rel_image).as_posix(), root / rel_mask))
    if not samples:
        raise ValueError(f"No VisA {split_name} rows found for {category} in {csv_path}")
    return sorted(samples, key=lambda s: s.image_id)


def _ksdd2_root(root, category):
    nested = root / category
    return nested if (nested / "train").is_dir() else root


def _ksdd2_gt_path(image_path):
    for ext in (".png", image_path.suffix, ".bmp", ".tif", ".tiff"):
        candidate = image_path.with_name(f"{image_path.stem}_GT{ext}")
        if candidate.is_file():
            return candidate
    return None


def _binary_mask(path):
    with Image.open(path) as mask:
        binary = np.asarray(mask)
        # Preserve palette indices and the official white foreground convention.
        if binary.ndim == 3:
            binary = binary[..., :3].max(axis=-1)
        return binary > 0


def _ksdd2_samples(root, directory):
    files = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and path.stem.isascii() and path.stem.isdecimal()
    )
    if not files:
        raise ValueError(f"No images found in {directory}")
    samples = []
    for path in files:
        gt_path = _ksdd2_gt_path(path)
        if gt_path is None:
            raise FileNotFoundError(f"Missing KolektorSDD2 annotation for {path}")
        pixels = _binary_mask(gt_path)
        sample = Sample(path, path.relative_to(root).as_posix(), gt_path if pixels.any() else None)
        if pixels.shape != image_shape(sample):
            raise ValueError(f"KolektorSDD2 annotation has incorrect shape: {gt_path}")
        samples.append(sample)
    return samples


def _reserve_calibration(ordered):
    # A predetermined hash orders images without using file contents or defect data.
    reserve = max(2, round(len(ordered) * 0.20))
    return ordered[reserve:], ordered[:reserve]


def normal_splits(root, category, phase):
    folder = root / category
    if phase == "ksdd2":
        ksdd2_dir = _ksdd2_root(root, category)
        # Keep strictly defect-free training samples; KSDD2 train also contains positives.
        train = [s for s in _ksdd2_samples(root, ksdd2_dir / "train") if s.mask is None]
    elif phase == "visa":
        train = _visa_csv_rows(root, category, "train")
        if train is None:
            train = samples_in(root, folder / "train" / "good")
    else:
        train = samples_in(root, folder / "train" / "good")

    if not train:
        raise ValueError(f"{category}: no normal training images found")
    ordered = sorted(train, key=lambda s: sha256(("normal-v1/" + s.image_id).encode()).digest())
    if phase == "external":
        calibration = samples_in(root, folder / "validation" / "good")
        build = ordered
    else:
        build, calibration = _reserve_calibration(ordered)
    if not build:
        raise ValueError(f"{category}: insufficient normal training images for disjoint splits")
    groups = {"build": build, "calibration": calibration}
    signatures = {}
    for split, samples in groups.items():
        for sample in samples:
            checksum = digest(sample.path)
            previous = signatures.setdefault(checksum, split)
            if previous != split:
                raise ValueError(f"Duplicate across two normal roles: {sample.image_id}")
    return groups, signatures


def test_split(root, category, phase):
    if phase == "ksdd2":
        test_samples = _ksdd2_samples(root, _ksdd2_root(root, category) / "test")
    elif phase == "visa" and _visa_split_csv(root) is not None:
        test_samples = _visa_csv_rows(root, category, "test")
    else:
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
                candidates = [mask_root / label.name / f"{sample.path.stem}_mask.png"]
                if phase == "visa":
                    candidates.append(mask_root / label.name / f"{sample.path.stem}.png")
                mask = next((path for path in candidates if path.is_file()), None)
                if mask is None:
                    raise FileNotFoundError(f"Missing native mask for {sample.image_id}: {candidates[0]}")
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
    binary = _binary_mask(sample.mask)
    if binary.shape != shape or not binary.any():
        raise ValueError(f"Invalid or empty mask {sample.mask}: {binary.shape}, expected {shape}")
    return binary
