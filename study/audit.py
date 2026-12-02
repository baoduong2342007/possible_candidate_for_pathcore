"""Count images and mask components per category without touching model scores."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage

from .data import image_shape, native_mask, normal_splits, test_split
from .metrics import STRATA
from .protocol import CATEGORIES, GRID, SMALL_AREA

MEDIUM_AREA = 0.01
CELL_FRACTION = 1 / (GRID * GRID)


def category_counts(root, category, phase):
    """Return image counts by role and 8-connected defect components by size stratum."""
    normal, _ = normal_splits(root, category, phase)
    test = test_split(root, category, phase)
    row = {
        "phase": phase, "category": category,
        "build_images": len(normal["build"]), "calibration_images": len(normal["calibration"]),
        "test_normal_images": sum(sample.mask is None for sample in test),
        "test_defect_images": sum(sample.mask is not None for sample in test),
        **{f"{stratum}_components": 0 for stratum in STRATA},
        "subcell_components": 0,
    }
    fractions = []
    for sample in test:
        if sample.mask is None:
            continue
        mask = native_mask(sample, image_shape(sample))
        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        areas = np.bincount(labels.ravel(), minlength=count + 1)[1:] / mask.size
        for fraction in areas:
            stratum = "small" if fraction <= SMALL_AREA else "medium" if fraction <= MEDIUM_AREA else "large"
            row[f"{stratum}_components"] += 1
            row["subcell_components"] += int(fraction < CELL_FRACTION)
            fractions.append(fraction)
    row["median_component_area_fraction"] = float(np.median(fractions)) if fractions else None
    return row


def audit(root, phase, out, categories=None):
    rows = [category_counts(Path(root), category, phase) for category in categories or CATEGORIES[phase]]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{phase}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=CATEGORIES, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/audit"))
    parser.add_argument("--category", action="append")
    args = parser.parse_args()
    if args.category and set(args.category) - set(CATEGORIES[args.phase]):
        parser.error(f"Use {args.phase} categories from {CATEGORIES[args.phase]}")
    print(audit(args.data, args.phase, args.out, args.category))


if __name__ == "__main__":
    main()
