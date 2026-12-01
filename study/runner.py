"""Fit on normal data, then evaluate aligned native-resolution test masks."""

import platform
import shutil
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .bank import Bank, fit_bank
from .data import digest, image_shape, native_mask, normal_splits, test_split
from .features import FeatureStore, capture_samples, fuse
from .metrics import calibrate, evaluate
from .protocol import (
    AUPRO_CUTOFF, BUDGETS, GRID, SMALL_AREA, TARGET_FPR,
)
from .trace import canonical_hash, read_json, write_json

LEGACY = {
    "anchor_greedy": "centroid_farthest",
    "supported": "centroid_supported",
    "supported_tail": "centroid_supported_tail",
    "supported_tail_raw": "centroid_supported_tail_raw",
}


def runtime(device):
    import importlib.metadata
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install matching CUDA builds of torch/torchvision.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    os_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda": torch.version.cuda,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "pillow", "torch", "torchvision", "transformers")
        },
    }
    return device, os_info


def fit_existing(build, probe, seed):
    from patchcore_candidate.selection import ExperimentConfig, select_models

    config = ExperimentConfig(
        budgets_bytes=list(BUDGETS), methods=list(LEGACY.values()),
        centroid_normalize=False, centroid_candidates=4096, seed=seed,
    )
    return select_models(build, probe, config)


class NativeMaps(Sequence):
    def __init__(self, grids, shapes):
        self.grids = grids
        self.shapes = shapes

    def __len__(self):
        return len(self.grids)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        h, w = self.shapes[i]
        return np.asarray(Image.fromarray(self.grids[i]).resize((w, h), Image.Resampling.BILINEAR))


class NativeMasks(Sequence):
    def __init__(self, samples, shapes):
        self.samples = samples
        self.shapes = shapes

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        return native_mask(self.samples[i], self.shapes[i])


def score_grids(scorer, features):
    flat = features.reshape(len(features), GRID * GRID, -1)
    scorer(flat[0])
    grids, elapsed = [], []
    for query in flat:
        started = perf_counter()
        scores = scorer(query)
        elapsed.append((perf_counter() - started) * 1000)
        grids.append(np.asarray(scores, np.float32).reshape(GRID, GRID))
    return np.array(grids), {
        "search_median_ms": float(np.median(elapsed)),
        "search_p95_ms": float(np.percentile(elapsed, 95)),
        "search_timed_images": len(elapsed),
        "search_warmup_images": 1,
    }


def mechanism(grids, full_grids):
    difference = np.abs(grids.astype(np.float64) - full_grids)
    return {
        "normal_score_mae": float(difference.mean()),
        "normal_score_error_p95": float(np.quantile(difference, .95)),
        "normal_score_signed_shift": float(np.mean(grids - full_grids, dtype=np.float64)),
    }


def run_category(root, out, phase, category, seeds, variants, run_id, store, environment):
    samples, signatures = normal_splits(root, category, phase)
    normal_sources = {s: capture_samples(group) for s, group in samples.items()}
    sources = dict(normal_sources)
    shapes = {"calibration": [image_shape(s) for s in samples["calibration"]]}
    test_source = []

    def prepare_test():
        if "test" in samples:
            return
        test = test_split(root, category, phase)
        source = capture_samples(test)
        duplicates = [sample_id for sample_id, checksum in source if checksum in signatures]
        if duplicates:
            raise ValueError(f"Normal-fit/test content overlap: {duplicates[:4]}")
        samples["test"] = test
        sources["test"] = source
        shapes["test"] = [image_shape(s) for s in test]
        test_source.extend(
            (sample.image_id, sha, digest(sample.mask) if sample.mask else None)
            for sample, (_, sha) in zip(test, source, strict=True)
        )

    @lru_cache(maxsize=9)
    def features(backbone, split):
        if backbone == "fusion":
            return fuse(features("cnn", split), features("vit", split))
        return store.get(backbone, samples[split], sources[split], split)

    full_cache = {}
    full_records = {}
    normal_digest = canonical_hash(normal_sources)
    bank_key = canonical_hash([run_id, normal_digest, environment])[:16]
    for seed in seeds:
        destination = out / phase / category / str(seed)
        legacy_fit = None
        for variant in variants:
            name = variant.name
            result_path = destination / f"{name}.json"
            bank_path = destination / f"{name}.bank"
            if variant.selector == "full":
                bank_path = destination.parent / "_full" / f"{name}-{bank_key}.bank"
            normal_path = destination / f"{name}.normal.json"
            map_path = destination / f"{name}.maps.npz"
            print(f"{phase}/{category}/{seed}/{name}", flush=True)
            if result_path.exists():
                existing = read_json(result_path)
                prepare_test()
                if (existing["run_id"] != run_id
                        or existing["dataset_digest"] != canonical_hash(test_source)
                        or existing["environment"] != environment
                        or existing["normal_digest"] != normal_digest):
                    raise ValueError(f"Existing result has different inputs or runtime: {result_path}")
                if (variant.selector != "full" or name in full_records
                        or variant.encoding != "fp32"):
                    continue
                # Full calibration grids are needed for paired mechanism diagnostics.
            if variant.selector == "full" and name in full_records:
                row, stored_normal, stored_maps = full_records[name]
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(stored_maps, map_path)
                write_json(normal_path, {**stored_normal, "seed": seed})
                write_json(result_path, {**row, "seed": seed, "full_result_reused": True})
                continue
            train = features(variant.backbone, "build")
            cal_features = features(variant.backbone, "calibration")
            started = perf_counter()
            destination.mkdir(parents=True, exist_ok=True)
            if variant.selector in LEGACY:
                from patchcore_candidate.model import BudgetMemory

                if legacy_fit is None:
                    legacy_fit = fit_existing(train, features(variant.backbone, "probe"), seed)
                key = f"{LEGACY[variant.selector]}__b{variant.budget}"
                if key not in legacy_fit.models:
                    raise ValueError(f"Repository candidate infeasible at {variant.budget} bytes")
                expected_bytes = legacy_fit.models[key].save(bank_path, variant.budget)
                model = BudgetMemory.load(bank_path)
                n_vectors = len(model.bank)
                scorer = model.score
                search_device = "cpu"
                fit_seconds = perf_counter() - started
            else:
                fit_seed = seed if variant.selector != "full" else 0
                if variant.selector != "full" or not bank_path.is_file():
                    model = fit_bank(
                        train.reshape(-1, train.shape[-1]), variant.selector, variant.encoding,
                        variant.budget, fit_seed, row_limit=variant.rows,
                    )
                    bank_path.parent.mkdir(parents=True, exist_ok=True)
                    model.save(bank_path)
                model = Bank.load(bank_path)
                expected_bytes = model.nbytes
                n_vectors = model.count
                search_device = store.device
                fit_seconds = perf_counter() - started
                scorer = model.prepare(search_device)
            actual_bytes = bank_path.stat().st_size
            if expected_bytes != actual_bytes or (variant.budget and actual_bytes > variant.budget):
                raise ValueError(f"Invalid serialized byte accounting: {bank_path}")
            if variant.selector == "full" and variant.encoding == "fp32":
                active_full = variant.backbone
            else:
                active_full = None
            cal_grids, _ = score_grids(scorer, cal_features)
            threshold = calibrate(NativeMaps(cal_grids, shapes["calibration"]), TARGET_FPR)
            if active_full:
                full_cache[f"{active_full}.grids"] = cal_grids
                full_cache[f"{active_full}.threshold"] = threshold
            full_threshold = full_cache[f"{variant.backbone}.threshold"]
            bank_sha = digest(bank_path)
            normal_record = {
                "run_id": run_id, "variant": name, "seed": seed, "threshold": threshold,
                "bank_sha256": bank_sha, "bank_bytes": actual_bytes, "normal_digest": normal_digest,
                "normal_sources": normal_sources,
            }
            if result_path.exists():
                if existing["bank_sha256"] != bank_sha or existing["threshold"] != threshold:
                    raise ValueError(f"Full reference changed on resume: {result_path}")
                full_records[name] = (existing, normal_record, map_path)
                continue
            write_json(normal_path, normal_record)
            prepare_test()
            test_grids, timing = score_grids(scorer, features(variant.backbone, "test"))
            timing.update({
                "bank_fit_persist_reload_s": fit_seconds,
                "search_device": search_device,
                "latency_scope": "exact batch-1 cached feature search; excludes encoder, "
                                 "native map resize and disk I/O",
            })
            ids = [s.image_id for s in samples["test"]]
            metrics, components = evaluate(
                NativeMaps(test_grids, shapes["test"]), NativeMasks(samples["test"], shapes["test"]),
                ids, threshold, small_max_fraction=SMALL_AREA, cutoff=AUPRO_CUTOFF,
                reference_threshold=full_threshold,
            )
            np.savez_compressed(map_path, grids=test_grids, image_ids=np.array(ids))
            record = {
                "run_id": run_id, "phase": phase, "category": category, "seed": seed,
                "variant": name, "backbone": variant.backbone, "selector": variant.selector,
                "encoding": variant.encoding, "budget": variant.budget, "row_limit": variant.rows,
                "bank_bytes": actual_bytes, "bank_sha256": bank_sha, "n_vectors": n_vectors,
                "bank_file": bank_path.relative_to(out).as_posix(), "maps_sha256": digest(map_path),
                "normal_digest": normal_digest, "dataset_digest": canonical_hash(test_source),
                "test_sources": test_source, "threshold": threshold, "environment": environment,
                "metrics": metrics, "components": components, "timing": timing,
                "coverage": mechanism(cal_grids, full_cache[f"{variant.backbone}.grids"]),
            }
            write_json(result_path, record)
            if variant.selector == "full":
                full_records[name] = (record, normal_record, map_path)
