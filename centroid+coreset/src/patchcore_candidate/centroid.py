"""FP16 centroid-seeded coresets fitted against normal-only reference scores."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from .model import BudgetMemory
from .numerics import bank_order, nearest, sample_rows, squared_l2, supported_nearest, unit_rows

CENTROID_METHODS = (
    "fp16_coreset",
    "centroid_synthetic_top_r",
    "centroid_synthetic_farthest",
    "centroid_synthetic_supported_tail",
    "centroid_farthest",
    "centroid_score",
    "centroid_supported",
    "centroid_supported_tail",
    "centroid_supported_tail_raw",
)


def _model(codes, offsets, normalize):
    return BudgetMemory(
        codes, np.empty(0, np.float32), np.empty((0, 0), np.float32), offsets, normalize
    )


def _row_capacity(codes, budget, normalize):
    row_bytes = (codes.shape[1] + 1) * np.dtype(np.float16).itemsize
    overhead = len(_model(codes[:1], np.zeros(1, np.float16), normalize).to_bytes()) - row_bytes
    count = max(0, min(len(codes), (budget - overhead) // row_bytes))
    # Check archive headers at the actual shape as well as the row payload.
    while (
        count
        and len(_model(codes[:count], np.zeros(count, np.float16), normalize).to_bytes()) > budget
    ):
        count -= 1
    return count


def _fp16(rows):
    if np.max(np.abs(rows)) > np.finfo(np.float16).max:
        raise ValueError("Features exceed FP16 range; normalize or rescale features first")
    return rows.astype(np.float16)


def _round_offsets_up(distances):
    stored = _fp16(distances)
    lower = stored.astype(np.float64) < distances
    stored[lower] = np.nextafter(stored[lower], np.float16(np.inf))
    if not np.isfinite(stored).all():
        raise ValueError("Support offsets exceed FP16 range")
    return stored


def _kmeans(pool, count, seed):
    initial_pool = sample_rows(pool, max(1024, count), seed)
    centers = initial_pool[bank_order(initial_pool, count, seed)].copy()
    for _ in range(8):
        _, assignment = nearest(pool, centers)
        totals = np.zeros(centers.shape, dtype=np.float64)
        np.add.at(totals, assignment, pool)
        counts = np.bincount(assignment, minlength=count)
        active = counts > 0
        updated = centers.copy()
        updated[active] = totals[active] / counts[active, None]
        if np.array_equal(updated, centers):
            break
        centers = updated
    return centers


def _anchor_ids(centers, codes):
    """Snap each center to a distinct stored version of an actual source patch."""
    distances = squared_l2(centers.astype(np.float64), codes.astype(np.float64))
    chosen = []
    for row in distances:
        row[chosen] = np.inf
        chosen.append(int(row.argmin()))
    return np.array(chosen, dtype=np.int64)


def _farthest_additions(codes, anchors, count, excluded):
    best = nearest(codes, anchors)[0]
    best[excluded] = -np.inf
    rows = codes.astype(np.float64)
    additions = np.empty(count, dtype=np.int64)
    for i in range(count):
        chosen = int(best.argmax())
        additions[i] = chosen
        delta = rows - rows[chosen]
        np.minimum(best, np.einsum("ij,ij->i", delta, delta), out=best)
        best[chosen] = -np.inf
    return additions


def _score_additions(errors, current, excluded, count, weights):
    """Greedily minimize weighted squared error in the actual deployed score."""
    available = np.ones(errors.shape[1], dtype=bool)
    available[excluded] = False
    work = np.empty_like(errors)
    additions = np.empty(count, dtype=np.int64)
    loss_changes = np.empty(count, dtype=np.float64)
    for i in range(count):
        np.minimum(errors, current[:, None], out=work)
        np.square(work, out=work)
        costs = np.einsum("i,ij->j", weights, work)
        costs[~available] = np.inf
        chosen = int(costs.argmin())
        additions[i] = chosen
        loss_changes[i] = costs[chosen] - np.dot(weights, current**2)
        available[chosen] = False
        np.minimum(current, errors[:, chosen], out=current)
    return additions, loss_changes


def _sample_panel(images, image_indices, patches_per_image, rng, normalize):
    rows = []
    for i in image_indices:
        grid = images[i].reshape(-1, images.shape[-1])
        ids = np.sort(rng.choice(len(grid), patches_per_image, replace=False))
        rows.append(grid[ids])
    panel = np.concatenate(rows)
    return unit_rows(panel) if normalize else panel


def _summarize_scores(model, panel, target, prefix):
    scores = supported_nearest(panel, model.bank, model.support_offsets)
    error = scores - target
    return {
        f"{prefix}_rmse": float(np.sqrt(np.mean(error**2))),
        f"{prefix}_q95_overshoot": float(np.quantile(np.maximum(error, 0), 0.95)),
        f"{prefix}_q95_undershoot": float(np.quantile(np.maximum(-error, 0), 0.95)),
        f"{prefix}_max_undershoot": float(max(0, -error.min())),
    }


def fit_centroid_models(build, calibration, config):
    """Return budgeted models and audit rows from image-disjoint normal caches."""
    started = perf_counter()
    methods = [method for method in config.methods if method in CENTROID_METHODS]
    if (
        build.ndim != 4
        or calibration.ndim != 4
        or min(build.shape) == 0
        or min(calibration.shape) == 0
        or build.shape[1:] != calibration.shape[1:]
    ):
        raise ValueError("Centroid methods need matching [image, row, col, feature] caches")
    normalize = config.centroid_normalize
    dim = build.shape[-1]
    source = sample_rows(build.reshape(-1, dim), config.max_bank_pool, config.seed + 1)
    if normalize:
        source = unit_rows(source)
    candidates = sample_rows(source, config.centroid_candidates, config.seed + 2)
    sampled_candidate_count = len(candidates)
    codes = _fp16(candidates)
    reconstruction_error = np.linalg.norm(codes.astype(np.float64) - candidates, axis=1)
    # Cast before deduplication so collapsed rows cannot waste a bank slot.
    _, group = np.unique(codes, axis=0, return_inverse=True)
    group = group.ravel()
    ranked = np.lexsort((reconstruction_error, group))
    first = np.r_[True, np.diff(group[ranked]) != 0]
    ids = np.sort(ranked[first])
    codes = codes[ids]
    offsets = _round_offsets_up(reconstruction_error[ids])
    zero_offsets = np.zeros_like(offsets)
    capacities = {
        budget: _row_capacity(codes, budget, normalize) for budget in config.budgets_bytes
    }
    largest = max(capacities.values())
    mixed_capacities = [count for count in capacities.values() if count >= 2]
    mixed = any(method != "fp16_coreset" for method in methods) and bool(mixed_capacities)

    rng = np.random.default_rng(config.seed + 3)
    order = rng.permutation(len(calibration))
    # Keep diagnostics on separate normal images when enough calibration images exist.
    probe_count = min(config.centroid_probe_images, max(1, len(order) // 2))
    probe_ids = order[:probe_count]
    audit_ids = order[probe_count : probe_count + config.centroid_probe_images]
    per_image = min(config.centroid_patches_per_image, calibration.shape[1] * calibration.shape[2])
    probes = _sample_panel(calibration, probe_ids, per_image, rng, normalize)
    target = np.sqrt(nearest(probes, source)[0])
    audit = None
    if len(audit_ids):
        audit = _sample_panel(calibration, audit_ids, per_image, rng, normalize)
        audit_target = np.sqrt(nearest(audit, source)[0])

    plans = {}
    if largest and "fp16_coreset" in methods:
        order = bank_order(codes, largest, config.seed)
        plans["fp16_coreset"] = (codes[order], zero_offsets[order], 0, None)
    if mixed:
        k = min(config.centroid_count, max(1, min(mixed_capacities) // 4))
        centers = _kmeans(source, k, config.seed)
        seeds = _anchor_ids(centers, codes)
        if "centroid_farthest" in methods:
            additions = _farthest_additions(codes, codes[seeds], largest - k, seeds)
            order = np.r_[seeds, additions]
            plans["centroid_farthest"] = (codes[order], zero_offsets[order], k, None)
        synthetic_methods = {
            "centroid_synthetic_top_r",
            "centroid_synthetic_farthest",
            "centroid_synthetic_supported_tail",
        }
        synthetic = _fp16(centers) if synthetic_methods.intersection(methods) else None
        if synthetic is not None and len(np.unique(synthetic, axis=0)) != k:
            synthetic = None
        if synthetic is not None:
            # Exclude real codes already stored by the synthetic prefix.
            stored_codes = {tuple(row) for row in synthetic}
            excluded = [i for i, row in enumerate(codes) if tuple(row) in stored_codes]
            if "centroid_synthetic_top_r" in methods:
                residuals = nearest(codes, synthetic)[0]
                residuals[excluded] = -np.inf
                additions = np.argsort(-residuals, kind="stable")[: largest - k]
                plans["centroid_synthetic_top_r"] = (
                    np.concatenate([synthetic, codes[additions]]),
                    zero_offsets[:largest],
                    k,
                    None,
                )
            if "centroid_synthetic_farthest" in methods:
                additions = _farthest_additions(codes, synthetic, largest - k, excluded)
                plans["centroid_synthetic_farthest"] = (
                    np.concatenate([synthetic, codes[additions]]),
                    zero_offsets[:largest],
                    k,
                    None,
                )
        score_methods = {
            "centroid_score",
            "centroid_supported",
            "centroid_supported_tail",
            "centroid_supported_tail_raw",
        }
        synthetic_scoring = synthetic is not None and "centroid_synthetic_supported_tail" in methods
        if score_methods.intersection(methods) or synthetic_scoring:
            errors = squared_l2(probes.astype(np.float64), codes.astype(np.float64))
            np.sqrt(errors, out=errors)
            errors -= target[:, None]
            supported_errors = None
            if synthetic_scoring or (score_methods - {"centroid_score"}).intersection(methods):
                supported_errors = errors + offsets[None, :]
            uniform = np.full(len(probes), 1 / len(probes))
            tail = int(np.ceil(config.centroid_tail_fraction * per_image))
            hot = np.argsort(-target.reshape(-1, per_image), axis=1, kind="stable")[:, :tail]
            hot = (np.arange(len(probe_ids))[:, None] * per_image + hot).ravel()
            tail_weights = (1 - config.centroid_tail_weight) * uniform
            tail_weights[hot] += config.centroid_tail_weight / len(hot)
            for method, radii, weights in (
                ("centroid_score", zero_offsets, uniform),
                ("centroid_supported", offsets, uniform),
                ("centroid_supported_tail", offsets, tail_weights),
            ):
                tail_raw = (
                    method == "centroid_supported_tail" and "centroid_supported_tail_raw" in methods
                )
                if method not in methods and not tail_raw:
                    continue
                adjusted = errors if radii is zero_offsets else supported_errors
                additions, changes = _score_additions(
                    adjusted, adjusted[:, seeds].min(axis=1), seeds, largest - k, weights
                )
                order = np.r_[seeds, additions]
                plans[method] = (codes[order], radii[order], k, changes)
                if tail_raw:
                    plans["centroid_supported_tail_raw"] = (
                        codes[order],
                        zero_offsets[order],
                        k,
                        None,
                    )
            if synthetic_scoring:
                _, witnesses = nearest(synthetic, source)
                support = np.linalg.norm(synthetic.astype(np.float64) - source[witnesses], axis=1)
                radii = _round_offsets_up(support)
                current = supported_nearest(probes, synthetic, radii) - target
                additions, changes = _score_additions(
                    supported_errors, current, excluded, largest - k, tail_weights
                )
                plans["centroid_synthetic_supported_tail"] = (
                    np.concatenate([synthetic, codes[additions]]),
                    np.r_[radii, offsets[additions]],
                    k,
                    changes,
                )

    selections, models = [], {}
    for budget, count in capacities.items():
        for method in methods:
            key = f"{method}__b{budget}"
            row = {
                "key": key,
                "method": method,
                "budget_bytes": budget,
                "seed": config.seed,
                "dimension": dim,
                "bank_dtype": "float16",
                "normalize_features": normalize,
                "source_patches": len(source),
                "candidate_unique_codes": len(codes),
                "candidate_duplicate_codes": sampled_candidate_count - len(codes),
                "probe_images": len(probe_ids),
                "probe_patches": len(probes),
                "audit_images": len(audit_ids),
                "status": "infeasible",
                "feasible": False,
            }
            minimum = 1 if method == "fp16_coreset" else 2
            if count < minimum:
                row["reason"] = f"Budget and distinct candidates must fit at least {minimum} rows"
            elif method not in plans:
                row["reason"] = (
                    "FP16 synthetic centroids collapsed; a same-count comparison is unavailable"
                )
            else:
                bank, radii, k, changes = plans[method]
                model = _model(bank[:count], radii[:count], normalize)
                storage = model.storage()
                if storage["artifact_bytes"] > budget:
                    raise RuntimeError("Centroid bank exceeds exact serialized budget")
                row.update(
                    status="selected",
                    feasible=True,
                    bank_count=count,
                    centroid_seed_count=k,
                    coreset_added_count=count - k,
                    **storage,
                    bank_rows_sha256=sha256(model.bank.tobytes()).hexdigest(),
                    support_offset_max=float(model.support_offsets.max()),
                    **_summarize_scores(model, probes, target, "normal_probe"),
                )
                if changes is not None:
                    row["nonimproving_fit_steps"] = int(np.count_nonzero(changes[: count - k] >= 0))
                if audit is not None:
                    row.update(_summarize_scores(model, audit, audit_target, "normal_audit"))
                models[key] = model
            selections.append(row)
    return models, selections, {"centroid_selection_seconds": perf_counter() - started}
