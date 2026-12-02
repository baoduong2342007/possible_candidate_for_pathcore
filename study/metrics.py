"""Source-resolution region metrics and bounded-memory pooled pixel ranking."""

from collections.abc import Callable, Iterable

import numpy as np
from scipy import ndimage

CALIBRATION_BINS = 65_536
PIXEL_SCORE_SHIFT = 12
PIXEL_SCORE_BINS = 1 << (32 - PIXEL_SCORE_SHIFT)
STRATA = ("small", "medium", "large")


def _score_map(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim != 2 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("expected a nonempty, finite, two-dimensional score map")
    return scores


def _score_keys(scores: np.ndarray) -> np.ndarray:
    """Convert finite float32 scores to unsigned keys with numerical ordering."""
    bits = np.asarray(scores, dtype=np.float32, order="C").view(np.uint32)
    sign = np.uint32(0x80000000)
    keys = np.where(bits >= sign, ~bits, bits ^ sign)
    keys[keys == sign - 1] = sign  # -0 and +0 compare equal.
    return keys


def calibration(
    normal_maps: Iterable[np.ndarray] | Callable[[], Iterable[np.ndarray]], fpr: float = 0.01,
) -> tuple[float, float]:
    """Return the exact pooled float32 threshold and strict exceedance rate.

    Two passes over the maps locate the high and low 16 bits of the order
    statistic. Working memory is bounded by the largest map and two histograms.
    Pass a reiterable source or a factory to stream maps on both passes.
    """
    if not 0 <= fpr < 1:
        raise ValueError("fpr must lie in [0, 1)")
    if callable(normal_maps):
        map_source = normal_maps
    else:
        if iter(normal_maps) is normal_maps:
            normal_maps = tuple(normal_maps)

        def map_source():
            return iter(normal_maps)

    high_counts = np.zeros(CALIBRATION_BINS, dtype=np.int64)
    for scores in map_source():
        keys = _score_keys(_score_map(scores))
        high_counts += np.bincount((keys >> 16).ravel(), minlength=CALIBRATION_BINS)
    high_cumulative = np.cumsum(high_counts)
    total = int(high_cumulative[-1])
    if not total:
        raise ValueError("calibration requires normal score maps")
    rank = total - int(fpr * total) - 1
    high = int(np.searchsorted(high_cumulative, rank, side="right"))
    before = int(high_cumulative[high] - high_counts[high])

    low_counts = np.zeros_like(high_counts)
    for scores in map_source():
        keys = _score_keys(_score_map(scores))
        low = keys[(keys >> 16) == high] & np.uint32(0xFFFF)
        low_counts += np.bincount(low, minlength=CALIBRATION_BINS)
    cumulative = np.cumsum(low_counts)
    low = int(np.searchsorted(cumulative, rank - before, side="right"))
    key = (high << 16) | low
    bits = key ^ (0x80000000 if key >= 0x80000000 else 0xFFFFFFFF)
    threshold = float(np.uint32(bits).view(np.float32))
    return threshold, (total - before - int(cumulative[low])) / total


def calibrate(normal_maps: Iterable[np.ndarray], fpr: float = 0.01) -> float:
    return calibration(normal_maps, fpr)[0]


def _score_bins(scores: np.ndarray) -> np.ndarray:
    """Map float32 values to monotone bins by keeping eleven mantissa bits."""
    return (_score_keys(scores) >> PIXEL_SCORE_SHIFT).astype(np.uint32)


def _ranking(positive: np.ndarray, negative: np.ndarray) -> tuple[float | None, float | None]:
    """Compute rank metrics given ascending threshold bins and their counts."""
    n_positive = positive.sum()
    n_negative = negative.sum()
    if not n_positive:
        return None, None
    if not n_negative:
        return None, 1.0
    below = np.cumsum(negative) - negative
    auc = np.dot(positive, below + negative * 0.5) / (int(n_positive) * int(n_negative))
    true_positives = np.cumsum(positive[::-1])[::-1]
    predicted_positives = true_positives + n_negative - below
    precision = np.divide(
        true_positives, predicted_positives,
        out=np.zeros_like(true_positives, dtype=np.float64),
        where=predicted_positives > 0,
    )
    return float(auc), float(np.dot(positive, precision) / n_positive)


def _aupro_weights(negative: np.ndarray, cutoff: float) -> np.ndarray:
    """Return trapezoidal weights and bounds for unresolved within-bin ordering."""
    n_negative = negative.sum()
    limit = cutoff * n_negative
    right = np.cumsum(negative[::-1])[::-1]
    left = right - negative
    complete = right <= limit
    clipped = (left < limit) & ~complete
    area = np.zeros_like(negative, dtype=np.float64)
    area[complete] = limit - (left[complete] + right[complete]) * 0.5
    area[clipped] = (limit - left[clipped]) ** 2 / (2 * negative[clipped])
    lower = np.maximum(limit - right, 0)
    upper = np.maximum(limit - left, 0)
    return np.column_stack((area, lower, upper)) / limit


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def evaluate(
    maps: Iterable[np.ndarray],
    masks: Iterable[np.ndarray],
    ids: Iterable[str],
    threshold: float,
    *,
    small_max_fraction: float = 0.001,
    cutoff: float = 0.3,
    reference_threshold: float | None = None,
) -> tuple[dict, list[dict]]:
    """Evaluate source-resolution maps and 8-connected mask components.

    Image ranks and threshold decisions use exact scores. Pixel ranks and AUPRO
    pool 2^20 ordered float32 score bins. AUPRO uses every nondefect pixel as
    its FPR denominator, integrates trapezoids through the cutoff, and divides
    by that cutoff. Fixed-threshold FPR uses only normal test images.
    """
    if not 0 < cutoff <= 1 or not 0 < small_max_fraction <= 1:
        raise ValueError("cutoff and small_max_fraction must lie in (0, 1]")
    if not np.isfinite(threshold) or (reference_threshold is not None and not np.isfinite(reference_threshold)):
        raise ValueError("thresholds must be finite")

    seen = set()
    image_scores = []
    image_labels = []
    components = []
    normal_pixels = normal_false_positives = full_threshold_false_positives = 0
    positive = np.zeros(PIXEL_SCORE_BINS, dtype=np.int64)
    negative = np.zeros_like(positive)
    weighted = np.zeros((len(STRATA), PIXEL_SCORE_BINS), dtype=np.float64)
    medium_max_fraction = max(0.01, small_max_fraction)
    for raw_scores, raw_mask, image_id in zip(maps, masks, ids, strict=True):
        scores = _score_map(raw_scores)
        mask = np.asarray(raw_mask, dtype=bool)
        if scores.shape != mask.shape:
            raise ValueError(f"score map and mask shapes differ for {image_id}")
        if image_id in seen:
            raise ValueError(f"duplicate image ID {image_id!r}")
        seen.add(image_id)
        is_anomaly = mask.any()
        image_scores.append(scores.max())
        image_labels.append(is_anomaly)
        bins = _score_bins(scores)
        if not is_anomaly:
            normal_pixels += scores.size
            normal_false_positives += int(np.count_nonzero(scores > threshold))
            if reference_threshold is not None:
                full_threshold_false_positives += int(np.count_nonzero(scores > reference_threshold))
            negative += np.bincount(bins.ravel(), minlength=PIXEL_SCORE_BINS)
            continue

        negative += np.bincount(bins[~mask], minlength=PIXEL_SCORE_BINS)
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        for component_id, bounds in enumerate(ndimage.find_objects(labels), start=1):
            component_mask = labels[bounds] == component_id
            component_scores = scores[bounds][component_mask]
            area = len(component_scores)
            fraction = area / scores.size
            stratum_index = 2
            if fraction <= small_max_fraction:
                stratum_index = 0
            elif fraction <= medium_max_fraction:
                stratum_index = 1
            score_bins, counts = np.unique(bins[bounds][component_mask], return_counts=True)
            positive[score_bins] += counts
            weighted[stratum_index, score_bins] += counts / area
            component = {
                "image_id": image_id,
                "component_id": component_id,
                "area": area,
                "area_fraction": fraction,
                "is_small": stratum_index == 0,
                "stratum": STRATA[stratum_index],
                "recall": np.count_nonzero(component_scores > threshold) / area,
            }
            if reference_threshold is not None:
                component["recall_at_full_threshold"] = np.count_nonzero(component_scores > reference_threshold) / area
            components.append(component)

    if not seen:
        raise ValueError("evaluation requires at least one image")
    _, image_bins = np.unique(image_scores, return_inverse=True)
    image_labels = np.asarray(image_labels)
    image_positive = np.bincount(image_bins[image_labels], minlength=image_bins.max() + 1)
    image_negative = np.bincount(image_bins[~image_labels], minlength=len(image_positive))
    image_auroc, image_ap = _ranking(image_positive, image_negative)
    pixel_auroc, pixel_ap = _ranking(positive, negative)
    area = weighted @ _aupro_weights(negative, cutoff) if negative.any() else None
    metrics = {
        "image_auroc": image_auroc,
        "image_ap": image_ap,
        "pixel_auroc": pixel_auroc,
        "pixel_ap": pixel_ap,
        "pro": _mean([row["recall"] for row in components]),
        "normal_fpr": normal_false_positives / normal_pixels if normal_pixels else None,
        "threshold": float(threshold),
        "aupro_cutoff": cutoff,
        "pixel_score_bins": PIXEL_SCORE_BINS,
        "small_max_fraction": small_max_fraction,
        "medium_max_fraction": medium_max_fraction,
        "n_images": len(seen),
        "n_normal_images": int(np.count_nonzero(~image_labels)),
        "n_components": len(components),
        "n_normal_pixels": normal_pixels,
    }
    aupro_names = ("aupro", "aupro_hist_lower", "aupro_hist_upper")
    for index, name in enumerate(aupro_names):
        metrics[name] = float(area[:, index].sum() / len(components)) if area is not None and components else None
    if reference_threshold is not None:
        metrics["reference_threshold"] = float(reference_threshold)
        metrics["normal_fpr_at_full_threshold"] = full_threshold_false_positives / normal_pixels if normal_pixels else None
        metrics["pro_at_full_threshold"] = _mean([row["recall_at_full_threshold"] for row in components])
    for stratum_index, stratum in enumerate(STRATA):
        subset = [row for row in components if row["stratum"] == stratum]
        metrics[f"n_{stratum}_components"] = len(subset)
        metrics[f"{stratum}_pro"] = _mean([row["recall"] for row in subset])
        for index, name in enumerate(aupro_names):
            metrics[f"{stratum}_{name}"] = float(area[stratum_index, index] / len(subset)) if area is not None and subset else None
        if reference_threshold is not None:
            metrics[f"{stratum}_pro_at_full_threshold"] = _mean([row["recall_at_full_threshold"] for row in subset])

    return metrics, components
