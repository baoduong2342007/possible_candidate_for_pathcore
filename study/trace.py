"""Small deterministic provenance helpers."""

import hashlib
import json
import math
import os
from pathlib import Path

from .data import digest
from .protocol import TARGET_FPR


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return Path(path).is_file() and json.loads(Path(path).read_text(encoding="utf-8"))


def verify_run_files(out, folder, name, row, artifact_cache=None):
    """Verify the artifact bundle before reporting a result or skipping a rerun."""
    verified = {} if artifact_cache is None else artifact_cache

    def checksummed(path):
        if path not in verified:
            if not path.is_file():
                raise ValueError(f"Missing artifact: {path}")
            verified[path] = (path.stat().st_size, digest(path))
        return verified[path]

    normal_path = folder / f"{name}.normal.json"
    normal = read_json(normal_path)
    fields = ("run_id", "variant", "seed", "threshold", "bank_sha256", "bank_bytes", "normal_digest",
              "calibration_fpr", "artifact_bytes")
    if not normal or any(normal.get(field) != row.get(field) for field in fields):
        raise ValueError(f"Calibration record missing or mismatched: {normal_path}")
    if canonical_hash(normal["normal_sources"]) != row["normal_digest"]:
        raise ValueError(f"Calibration source list changed: {normal_path}")
    if canonical_hash(row["test_sources"]) != row["dataset_digest"]:
        raise ValueError(f"Test source list changed: {folder / name}")
    bank = out / row["bank_file"]
    if checksummed(bank) != (row["bank_bytes"], row["bank_sha256"]):
        raise ValueError(f"Bank size or digest mismatch: {bank}")
    if row["pca_bytes"]:
        pca = out / row["pca_file"]
        if checksummed(pca) != (row["pca_bytes"], row["pca_sha256"]):
            raise ValueError(f"PCA size or digest mismatch: {pca}")
        if any(normal.get(field) != row[field] for field in ("pca_file", "pca_bytes", "pca_sha256")):
            raise ValueError(f"PCA calibration record mismatch: {normal_path}")
    maps = folder / f"{name}.maps.npz"
    if checksummed(maps)[1] != row["maps_sha256"]:
        raise ValueError(f"Score grid archive changed: {maps}")
    metrics = row["metrics"]
    threshold = row["threshold"]
    fpr = row["calibration_fpr"]
    if (not math.isfinite(threshold) or metrics.get("threshold") != threshold
            or metrics.get("calibration_fpr") != fpr or not 0 <= fpr <= TARGET_FPR):
        raise ValueError(f"Invalid threshold or calibration FPR: {folder / name}")
    for key, value in metrics.items():
        if value is None or key.startswith("n_") or key in ("threshold", "reference_threshold", "pixel_score_bins"):
            continue
        if not -1e-12 <= value <= 1 + 1e-12:
            raise ValueError(f"Metric {key!r} is outside its valid range: {folder / name}")
    if canonical_hash([metrics, row["components"]]) != row["evaluation_sha256"]:
        raise ValueError(f"Evaluation metrics or components changed: {folder / name}")


def implementation_digest():
    # Include the study, reused candidate and adapters that produce report inputs.
    project = Path(__file__).resolve().parent.parent
    files = sorted((project / "study").glob("*.py"))
    files += [project / "study" / "requirements.txt"]
    files += sorted((project / "frontier").glob("*.py"))
    files += [project / "frontier" / "sources.json"]
    files += sorted((project / "centroid+coreset" / "src" / "patchcore_candidate").glob("*.py"))
    return canonical_hash({
        path.relative_to(project).as_posix():
            hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
        for path in files
    })
