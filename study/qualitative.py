"""Generate blinded-by-rule qualitative panels from completed study artifacts."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .data import Sample, native_mask
from .trace import read_json


def panel_examples(out, data, phase, category, seed, variant_a, variant_b):
    folder = out / phase / category / str(seed)
    names = ("cnn__full__fp32", variant_a, variant_b)
    records = [read_json(folder / f"{name}.json") for name in names]
    if not all(records):
        raise ValueError("Run the baseline and both requested variants first.")
    if records[1]["budget"] is None or records[1]["budget"] != records[2]["budget"]:
        raise ValueError("Choose two variants at the same prespecified byte budget.")
    if len({row["dataset_digest"] for row in records}) != 1:
        raise ValueError("The records did not evaluate the same source files.")

    component_maps = [
        {(row["image_id"], row["component_id"]): row for row in record["components"]}
        for record in records
    ]
    rankings = []
    for key, a in component_maps[1].items():
        if not a["is_small"]:
            continue
        b = component_maps[2][key]
        rankings.append((a["recall"] - b["recall"], key))
    nominations = []
    for label, ordered in (
        ("a_better", sorted(rankings, key=lambda item: (-item[0], item[1]))),
        ("b_better", sorted(rankings)),
    ):
        if ordered and ((label == "a_better" and ordered[0][0] > 0)
                        or (label == "b_better" and ordered[0][0] < 0)):
            nominations.append((label, ordered[0][1][0], ordered[0][1]))
    agreement = sorted(
        key for delta, key in rankings
        if delta == 0 and all(rows[key]["recall"] >= .5 for rows in component_maps)
    )
    if agreement:
        nominations.append(("both_detect", agreement[0][0], agreement[0]))
    normal = [row[0] for row in records[0]["test_sources"] if row[2] is None]
    if normal:
        nominations.append(("normal_control", min(normal), None))

    source_masks = {row[0]: row[2] is not None for row in records[0]["test_sources"]}
    score_grids = []
    for name in names:
        with np.load(folder / f"{name}.maps.npz", allow_pickle=False) as archive:
            score_grids.append(dict(zip(archive["image_ids"], archive["grids"], strict=True)))
    target = out / phase / "report" / f"examples-{category}-{seed}"
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, image_id, key in nominations:
        image = data / image_id
        with Image.open(image) as opened:
            rgb = opened.convert("RGB")
        relative = Path(image_id)
        if phase == "external":
            mask_folder = data / relative.parts[0] / "test_public" / "ground_truth"
        else:
            mask_folder = data / relative.parts[0] / "ground_truth"
        mask_path = mask_folder / relative.parent.name / f"{relative.stem}_mask.png"
        mask = native_mask(Sample(image, image_id, mask_path if source_masks[image_id] else None),
                           (rgb.height, rgb.width))
        figure, axes = plt.subplots(1, 5, figsize=(15, 3.5), layout="constrained")
        axes[0].imshow(rgb)
        axes[0].set_title(kind.replace("_", " "))
        axes[1].imshow(mask, cmap="gray", interpolation="nearest")
        axes[1].set_title("Native annotation")
        row = {"case": kind, "image_id": image_id, "component": key[1] if key else None}
        for axis, name, grids, record, component in zip(
            axes[2:], names, score_grids, records, component_maps, strict=True
        ):
            resized = Image.fromarray(grids[image_id]).resize(rgb.size, Image.Resampling.BILINEAR)
            score = np.asarray(resized, dtype=np.float32)
            threshold = record["threshold"]
            relative_score = (score - threshold) / max(abs(threshold), 1e-6)
            axis.imshow(rgb)
            axis.imshow(relative_score, vmin=-.5, vmax=.5, cmap="coolwarm", alpha=.55)
            if (score > threshold).any() and (score <= threshold).any():
                axis.contour(score > threshold, levels=[.5], colors=["#ffd54f"], linewidths=.65)
            recall = None if key is None else component[key]["recall"]
            row[name] = recall
            name_short = name.split("__")
            axis.set_title(" ".join(name_short[:3]) +
                           (f"\nRecall {recall:.0%}" if recall is not None else ""), fontsize=9)
        for axis in axes:
            axis.set_axis_off()
        figure.savefig(target / f"{kind}.png", dpi=160)
        plt.close(figure)
        rows.append(row)
    with (target / "cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case", "image_id", "component", *names])
        writer.writeheader()
        writer.writerows(rows)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("dev", "holdout", "external"))
    parser.add_argument("--category", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--variant-a", required=True)
    parser.add_argument("--variant-b", required=True)
    args = parser.parse_args()
    print(panel_examples(args.out, args.data, args.phase, args.category, args.seed,
                         args.variant_a, args.variant_b))


if __name__ == "__main__":
    main()
