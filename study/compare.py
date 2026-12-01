"""Score exported continuous maps against a locked study under the same protocol."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .__main__ import locked_choices, valid_records
from .data import digest, image_shape, native_mask, normal_splits, test_split
from .features import capture_samples
from .metrics import calibration, evaluate
from .protocol import (
    AUPRO_CUTOFF, CATEGORIES, EVALUATION_PHASES, PROTOTYPE_BUDGETS, PROTOTYPE_SEARCH,
    SEEDS, SEGMENT_SUITE, SMALL_AREA, TARGET_FPR,
)
from .report import _pair_metrics, _transitions, _write_csv
from .trace import canonical_hash, implementation_digest, read_json, write_json


def _score_map_path(root, image_id):
    stem = (root / image_id).with_suffix("")
    files = [stem.parent / (stem.name + ext) for ext in (".npy", ".tif", ".tiff")]
    present = [file for file in files if file.is_file()]
    if len(present) != 1:
        raise ValueError(f"Expected one continuous score map for {root / image_id}")
    return present[0]


def score_map(root, image_id, shape):
    file = _score_map_path(root, image_id)
    if file.suffix == ".npy":
        values = np.load(file, allow_pickle=False)
    else:
        with Image.open(file) as image:
            values = np.asarray(image)
    if not isinstance(values, np.ndarray) or values.shape != shape or values.dtype.kind != "f":
        raise ValueError(f"{file}: expected a floating-point score map of native shape {shape}")
    return values.astype(np.float32, copy=False)


def reference_provenance(root, category, inputs, comparison, expected_settings, budget):
    info = read_json(root / "provenance.json") or {}
    declared = info.get("categories", {}).get(category, {})
    build_ids = [image_id for image_id, _ in inputs["build"]]
    held_back = {image_id for role in ("calibration", "test") for image_id, _ in inputs[role]}
    fit_ids = declared.get("fit_ids")
    if fit_ids is not None and set(fit_ids).intersection(held_back):
        raise ValueError(f"{category}: reference declares calibration or test images among fitting inputs")

    if info.get("version") != 2 or not declared:
        if comparison == "matched-bytes" or expected_settings["seed"] is not None:
            raise ValueError(f"{category}: comparison requires a version 2 export receipt")
        return {"reference_provenance": "unverified_import", "declared_same_build_ids": None,
                "reference_artifact_bytes": None, "reference_source_revision": None}

    if any(info.get("settings", {}).get(key) != value for key, value in expected_settings.items()):
        raise ValueError(f"{category}: reference receipt does not match phase, suite, lock, seed or budget")
    if declared.get("inputs_sha256") != canonical_hash(inputs):
        raise ValueError(f"{category}: reference was exported from different source images or roles")
    map_digests = declared.get("map_sha256", {})
    if set(map_digests) != held_back:
        raise ValueError(f"{category}: reference receipt has incomplete map coverage")
    for image_id, checksum in map_digests.items():
        if digest(_score_map_path(root, image_id)) != checksum:
            raise ValueError(f"{category}: reference map changed: {image_id}")

    files = declared.get("artifact_files", {})
    resolved_root = root.resolve()
    paths = {(root / file).resolve(): checksum for file, checksum in files.items()}
    if len(paths) != len(files) or any(not path.is_relative_to(resolved_root) or not path.is_file() for path in paths):
        raise ValueError(f"{category}: artifact files must be distinct and exist within {root}")
    for path, checksum in paths.items():
        if digest(path) != checksum:
            raise ValueError(f"{category}: reference artifact changed: {path}")
    bytes_used = sum(path.stat().st_size for path in paths) if paths else None
    match = None if fit_ids is None else fit_ids == build_ids
    if comparison == "matched-bytes" and (match is not True or bytes_used is None or bytes_used > budget):
        raise ValueError(f"{category}: matched-bytes needs the same ordered build IDs and artifacts within {budget} bytes")
    return {
        "reference_provenance": "verified_export",
        "declared_same_build_ids": match,
        "reference_artifact_bytes": bytes_used,
        "reference_source_revision": info.get("source_revision"),
    }


def score_reference(root, data, phase, category, own, comparison, budget, expected_settings):
    normal, _ = normal_splits(data, category, phase)
    normal_sources = {split: capture_samples(samples) for split, samples in normal.items()}
    if canonical_hash(normal_sources) != own["normal_digest"]:
        raise ValueError(f"{category}: normal split differs from the study run")
    samples = test_split(data, category, phase)
    sources = [(s.image_id, digest(s.path), digest(s.mask) if s.mask else None) for s in samples]
    if canonical_hash(sources) != own["dataset_digest"]:
        raise ValueError(f"{category}: test images or masks differ from the study run")
    provenance = reference_provenance(
        root, category, {**normal_sources, "test": [(image_id, checksum) for image_id, checksum, _ in sources]},
        comparison, expected_settings, budget,
    )
    calibration_samples = [(s.image_id, image_shape(s)) for s in normal["calibration"]]
    threshold, calibration_fpr = calibration(
        lambda: (score_map(root, image_id, shape) for image_id, shape in calibration_samples), TARGET_FPR,
    )
    shapes = [image_shape(s) for s in samples]
    metrics, components = evaluate(
        (score_map(root, s.image_id, hw) for s, hw in zip(samples, shapes, strict=True)),
        (native_mask(s, hw) for s, hw in zip(samples, shapes, strict=True)),
        (s.image_id for s in samples),
        threshold, small_max_fraction=SMALL_AREA, cutoff=AUPRO_CUTOFF,
    )
    metrics["calibration_fpr"] = calibration_fpr
    return {"metrics": metrics, "components": components, **provenance}


def compare(study_out, data, maps, out, phase, suite, budget, reference, reference_mode, comparison):
    implementation = implementation_digest()
    choices = locked_choices(study_out, implementation, suite)
    lock = read_json(study_out / "lock.json")
    variant = lock["choices"].get(str(budget))
    if variant is None:
        raise ValueError(f"No configuration was locked at {budget // 1024} KiB")

    records = valid_records(study_out, phase, suite, implementation, choices, verify_files=True)
    settings = {"phase": phase, "suite": suite, "lock_sha256": lock["lock_sha256"]}
    if comparison == "matched-bytes":
        settings.update(budget=budget, candidate=variant)
    pairs, audit = [], []
    for category in CATEGORIES[phase]:
        correct = [records[category, seed, variant] for seed in SEEDS]
        for seed, candidate in zip(SEEDS, correct, strict=True):
            if reference_mode == "seeded" or seed == SEEDS[0]:
                root = maps / str(seed) if reference_mode == "seeded" else maps
                expected = {**settings, "seed": seed if reference_mode == "seeded" else None}
                baseline = score_reference(root, data, phase, category, candidate, comparison, budget, expected)
            pairs.append((candidate, baseline))
            audit.append({
                "category": category, "seed": seed,
                "reference_seed": seed if reference_mode == "seeded" else None,
                "candidate_artifact_bytes": candidate["artifact_bytes"],
                **{k: v for k, v in baseline.items() if k not in ("metrics", "components")},
                **{f"reference_{k}": v for k, v in baseline["metrics"].items()},
            })

    summaries, categories = _pair_metrics(pairs, variant, reference)
    for row in summaries:
        row["reference_mode"] = reference_mode
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "paired_metrics.csv", summaries)
    _write_csv(out / "paired_categories.csv", categories)
    _write_csv(out / "reference_runs.csv", audit)
    _write_csv(out / "component_transitions.csv", _transitions(pairs, variant, reference))
    write_json(out / "comparison.json", {
        "reference": reference, "reference_mode": reference_mode, "comparison": comparison,
        "phase": phase, "budget_bytes": budget, "candidate": variant,
        "study_lock_sha256": lock["lock_sha256"], "target_calibration_fpr": TARGET_FPR,
    })
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study-out", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--maps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--phase", choices=("holdout", *EVALUATION_PHASES), required=True)
    cli.add_argument("--suite", choices=("prototype", PROTOTYPE_SEARCH, SEGMENT_SUITE), default=PROTOTYPE_SEARCH)
    cli.add_argument("--budget-kib", type=int, choices=[b // 1024 for b in PROTOTYPE_BUDGETS],
                     required=True)
    cli.add_argument("--reference", required=True)
    cli.add_argument("--reference-mode", choices=("fixed", "seeded"), required=True)
    cli.add_argument("--comparison", choices=("native", "matched-bytes"), default="native")
    args = cli.parse_args()
    print(compare(args.study_out, args.data, args.maps, args.out, args.phase, args.suite,
                  args.budget_kib * 1024, args.reference, args.reference_mode, args.comparison))


if __name__ == "__main__":
    main()
