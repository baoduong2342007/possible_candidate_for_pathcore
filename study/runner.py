"""Fit on normal data, then evaluate aligned native-resolution test masks."""

import platform
import shutil
import sys
from collections import OrderedDict
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .bank import Bank, fit_bank
from .data import digest, image_shape, native_mask, normal_splits, test_split
from .features import FeatureStore, capture_samples, fuse
from .metrics import calibration, evaluate
from .protocol import (
    AUPRO_CUTOFF, BUDGETS, GRID, LADDER_SELECTORS, PCA_FULL, SEGMENT_SELECTORS, SEGMENT_UNMASKED,
    SMALL_AREA, TARGET_FPR,
)
from .trace import canonical_hash, read_json, verify_run_files, write_json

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


def fit_existing(train, seed, budgets=BUDGETS):
    from patchcore_candidate.selection import ExperimentConfig, select_models

    if len(train) < 2:
        raise ValueError("Legacy centroid candidate needs at least 2 build images for an internal disjoint probe")
    # Partition the same build images so legacy methods do not receive extra training images.
    n_probe = min(len(train) - 1, max(1, round(len(train) * 0.125)))
    probe_split, build_split = train[:n_probe], train[n_probe:]
    config = ExperimentConfig(
        budgets_bytes=list(budgets), methods=list(LEGACY.values()),
        max_bank_pool=32768, centroid_normalize=False, centroid_candidates=4096, seed=seed,
    )
    return select_models(build_split, probe_split, config)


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


def _process_memory_bytes():
    """Return current working set (when available) and lifetime process peak RSS in bytes."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize", "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
        return None, None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return None, int(peak if sys.platform == "darwin" else peak * 1024)
    except (ImportError, OSError):
        return None, None


def _cuda_memory_bytes(device, *, reset=False):
    if not str(device).startswith("cuda"):
        return None, None
    import torch

    torch.cuda.synchronize(device)
    if reset:
        torch.cuda.reset_peak_memory_stats(device)
    return int(torch.cuda.memory_allocated(device)), int(torch.cuda.max_memory_allocated(device))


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


def _pca_reference_key(backbone, dim, seed):
    return f"{backbone}.pca{dim}.seed{seed}.threshold"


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
    legacy_budgets = sorted(set(BUDGETS) | {v.budget for v in variants if v.selector in LEGACY})
    for seed in seeds:
        destination = out / phase / category / str(seed)
        legacy_fit = None
        prototype_fits = OrderedDict()
        for variant in variants:
            name = variant.name
            result_path = destination / f"{name}.json"
            bank_path = destination / f"{name}.bank"
            if variant.selector == "full":
                bank_path = destination.parent / "_full" / f"{name}-{bank_key}.bank"
            normal_path = destination / f"{name}.normal.json"
            map_path = destination / f"{name}.maps.npz"
            print(f"{phase}/{category}/{seed}/{name}", flush=True)
            existing = read_json(result_path)
            rebuild = False
            if existing:
                prepare_test()
                if (existing["run_id"] != run_id
                        or existing["dataset_digest"] != canonical_hash(test_source)
                        or existing["environment"] != environment
                        or existing["normal_digest"] != normal_digest):
                    raise ValueError(f"Existing result has different inputs or runtime: {result_path}")
                try:
                    verify_run_files(out, destination, name, existing)
                except (ValueError, OSError, KeyError) as exc:
                    print(f"Rebuilding incomplete result {name}: {exc}", flush=True)
                    existing = None
                    rebuild = True
                if existing and variant.selector == PCA_FULL:
                    full_cache[_pca_reference_key(variant.backbone, variant.projection_dim, seed)] = (
                        existing["threshold"]
                    )
                if existing and (variant.selector != "full" or name in full_records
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
            projection_dim = variant.projection_dim
            prototype = projection_dim is not None
            auxiliary = {}
            diagnostics = {}
            if variant.selector in LEGACY:
                from patchcore_candidate.model import BudgetMemory

                if legacy_fit is None:
                    legacy_fit = fit_existing(train, seed, legacy_budgets)
                key = f"{LEGACY[variant.selector]}__b{variant.budget}"
                if key not in legacy_fit.models:
                    raise ValueError(f"Repository candidate infeasible at {variant.budget} bytes")
                expected_bytes = legacy_fit.models[key].save(bank_path, variant.budget)
                model = BudgetMemory.load(bank_path)
                n_vectors = len(model.bank)
                bank_dim = model.dimension
                scorer = model.score
                search_device = "cpu"
                fit_seconds = perf_counter() - started
            elif prototype:
                from .prototype import Projection, PrototypeFit

                is_segment = variant.selector in SEGMENT_SELECTORS
                key = (variant.backbone, projection_dim, is_segment)
                if key not in prototype_fits:
                    if is_segment:
                        from .segment import SegmentFit

                        prototype_fits[key] = SegmentFit(train, seed, projection_dim)
                    else:
                        prototype_fits[key] = PrototypeFit(train, seed, projection_dim)
                    if len(prototype_fits) > 3:
                        prototype_fits.popitem(last=False)
                prototype_fits.move_to_end(key)
                fit = prototype_fits[key]
                if variant.selector in LADDER_SELECTORS:
                    bank, diagnostics = fit.fit_reference(variant.selector)
                    bank.save(bank_path)
                    model = Bank.load(bank_path)
                elif is_segment:
                    from .segment import SegmentBank

                    bank, diagnostics = fit.fit(
                        variant.budget, unmasked=(variant.selector == SEGMENT_UNMASKED),
                    )
                    bank.save(bank_path)
                    model = SegmentBank.load(bank_path)
                else:
                    bank, diagnostics = fit.fit(variant.selector, variant.encoding, variant.budget,
                                                variant.expansion)
                    bank.save(bank_path)
                    model = Bank.load(bank_path)
                expected_bytes = model.nbytes
                n_vectors = model.count
                bank_dim = model.dim
                search_device = store.device
                if fit.projection is not None:
                    pca_path = destination / f"{name}.pca"
                    fit.projection.save(pca_path)
                    projection = Projection.load(pca_path)
                    auxiliary = {
                        "pca_file": pca_path.relative_to(out).as_posix(),
                        "pca_bytes": pca_path.stat().st_size,
                        "pca_sha256": digest(pca_path),
                    }
                    scorer = projection.prepare(model, search_device)
                else:
                    scorer = model.prepare(search_device)
                fit_seconds = perf_counter() - started
            else:
                fit_seed = seed if variant.selector != "full" else 0
                if variant.selector != "full" or rebuild or not bank_path.is_file():
                    model = fit_bank(
                        train.reshape(-1, train.shape[-1]), variant.selector, variant.encoding,
                        variant.budget, fit_seed, row_limit=variant.rows,
                    )
                    bank_path.parent.mkdir(parents=True, exist_ok=True)
                    model.save(bank_path)
                model = Bank.load(bank_path)
                expected_bytes = model.nbytes
                n_vectors = model.count
                bank_dim = model.dim
                search_device = store.device
                fit_seconds = perf_counter() - started
                scorer = model.prepare(search_device)
            cuda_resident_bytes, _ = _cuda_memory_bytes(search_device, reset=True)
            actual_bytes = bank_path.stat().st_size
            artifact_bytes = actual_bytes + auxiliary.get("pca_bytes", 0)
            if expected_bytes != actual_bytes or (variant.budget and artifact_bytes > variant.budget):
                raise ValueError(f"Invalid serialized byte accounting: {bank_path}")
            if variant.selector == "full" and variant.encoding == "fp32":
                active_full = variant.backbone
            else:
                active_full = None
            cal_grids, _ = score_grids(scorer, cal_features)
            threshold, calibration_fpr = calibration(NativeMaps(cal_grids, shapes["calibration"]), TARGET_FPR)
            if active_full:
                full_cache[f"{active_full}.grids"] = cal_grids
                full_cache[f"{active_full}.threshold"] = threshold
            if variant.selector == PCA_FULL:
                full_cache[_pca_reference_key(variant.backbone, projection_dim, seed)] = threshold
            if not projection_dim:
                full_threshold = full_cache[f"{variant.backbone}.threshold"]
            elif variant.selector in SEGMENT_SELECTORS or variant.selector == PCA_FULL:
                # Segment banks fit their own PCA on a probe-held-out core, so no shared scale exists.
                full_threshold = None
            else:
                full_threshold = full_cache.get(_pca_reference_key(variant.backbone, projection_dim, seed))
            bank_sha = digest(bank_path)
            normal_record = {
                "run_id": run_id, "variant": name, "seed": seed, "threshold": threshold,
                "calibration_fpr": calibration_fpr,
                "bank_sha256": bank_sha, "bank_bytes": actual_bytes, "normal_digest": normal_digest,
                "normal_sources": normal_sources,
                "artifact_bytes": artifact_bytes, **auxiliary,
            }
            if existing:
                if (existing["bank_sha256"] != bank_sha or existing["threshold"] != threshold
                        or existing["calibration_fpr"] != calibration_fpr):
                    raise ValueError(f"Full reference changed on resume: {result_path}")
                full_records[name] = (existing, normal_record, map_path)
                continue
            write_json(normal_path, normal_record)
            prepare_test()
            test_features = features(variant.backbone, "test")
            _cuda_memory_bytes(search_device, reset=True)
            test_grids, timing = score_grids(scorer, test_features)
            _, cuda_peak_bytes = _cuda_memory_bytes(search_device, reset=False)
            rss_bytes, peak_rss_bytes = _process_memory_bytes()
            encoder_stats = (
                store.backbone_stats(variant.backbone)
                if hasattr(store, "backbone_stats") else {}
            )
            timing.update({
                "bank_fit_persist_reload_s": fit_seconds,
                "search_device": search_device,
                "latency_scope": "exact batch-1 cached feature search (includes PCA when used); excludes encoder, "
                                 "native map resize and disk I/O",
            })
            if "encoder_ms_per_image" in encoder_stats:
                timing["encoder_ms_per_image"] = encoder_stats["encoder_ms_per_image"]
                timing["estimated_e2e_ms_per_image"] = (
                    encoder_stats["encoder_ms_per_image"] + timing["search_median_ms"]
                )
            runtime_memory = {
                "bank_decoded_fp32_bytes": getattr(model, "decoded_fp32_bytes", int(n_vectors * bank_dim * 4)),
                "cuda_resident_bytes": cuda_resident_bytes,
                "cuda_peak_allocated_bytes": cuda_peak_bytes,
                "process_rss_bytes": rss_bytes,
                "process_peak_rss_bytes": peak_rss_bytes,
                "encoder_param_count": encoder_stats.get("encoder_param_count"),
                "encoder_param_bytes": encoder_stats.get("encoder_param_bytes"),
                "memory_scope": "Serialized bank+PCA measured by artifact_bytes; process RSS is lifetime peak; "
                                "CUDA peak covers prepared bank + batch-1 search on cached features.",
            }
            ids = [s.image_id for s in samples["test"]]
            metrics, components = evaluate(
                NativeMaps(test_grids, shapes["test"]), NativeMasks(samples["test"], shapes["test"]),
                ids, threshold, small_max_fraction=SMALL_AREA, cutoff=AUPRO_CUTOFF,
                reference_threshold=full_threshold,
            )
            metrics["calibration_fpr"] = calibration_fpr
            temporary_maps = map_path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary_maps, grids=test_grids, image_ids=np.array(ids))
            temporary_maps.replace(map_path)
            record = {
                "run_id": run_id, "phase": phase, "category": category, "seed": seed,
                "variant": name, "backbone": variant.backbone, "selector": variant.selector,
                "encoding": variant.encoding, "budget": variant.budget, "row_limit": variant.rows,
                "pca_dim": variant.pca_dim, "projection_dim": projection_dim,
                "expansion": variant.expansion,
                "bank_bytes": actual_bytes, "bank_sha256": bank_sha, "n_vectors": n_vectors,
                "artifact_bytes": artifact_bytes, "pca_bytes": 0, **auxiliary,
                "bank_file": bank_path.relative_to(out).as_posix(), "maps_sha256": digest(map_path),
                "normal_digest": normal_digest, "dataset_digest": canonical_hash(test_source),
                "test_sources": test_source, "threshold": threshold, "environment": environment,
                "calibration_fpr": calibration_fpr,
                "metrics": metrics, "components": components, "timing": timing,
                "evaluation_sha256": canonical_hash([metrics, components]),
                "runtime_memory": runtime_memory,
                "coverage": diagnostics if prototype else mechanism(
                    cal_grids, full_cache[f"{variant.backbone}.grids"]),
            }
            write_json(result_path, record)
            if variant.selector == "full":
                full_records[name] = (record, normal_record, map_path)
