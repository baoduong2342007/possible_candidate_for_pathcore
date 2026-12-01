"""Exact tied-score AUROC and connected-region AUPRO on evaluated maps."""

from collections import deque

import numpy as np


def _binary(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.size == 0:
        raise ValueError("Labels and scores must be nonempty with matching shapes")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Labels must be binary and scores finite")
    return labels.astype(bool).ravel(), scores.ravel()


def _curve_points(labels, scores):
    order = np.argsort(-scores, kind="stable")
    y, s = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    fpr = np.r_[0.0, np.cumsum(~y)[ends] / (~y).sum()]
    return order, ends, fpr


def _recall(weights, order, ends):
    return np.r_[0.0, np.cumsum(weights[order])[ends]]


def _curve(labels, scores, weights):
    order, ends, fpr = _curve_points(labels, scores)
    return fpr, _recall(weights, order, ends)


def binary_auroc(labels, scores):
    y, s = _binary(labels, scores)
    if y.all() or not y.any():
        return None
    fpr, tpr = _curve(y, s, y.astype(float) / y.sum())
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def _regions(mask):
    """8-connected foreground regions; each image is labeled separately."""
    seen = np.zeros_like(mask, dtype=bool)
    for y, x in zip(*np.nonzero(mask), strict=True):
        if seen[y, x]:
            continue
        queue, region = deque([(int(y), int(x))]), []
        seen[y, x] = True
        while queue:
            cy, cx = queue.popleft()
            region.append((cy, cx))
            for ny in range(max(0, cy - 1), min(mask.shape[0], cy + 2)):
                for nx in range(max(0, cx - 1), min(mask.shape[1], cx + 2)):
                    if mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        queue.append((ny, nx))
        yield region


def aupro(masks, maps, max_fpr=0.3):
    y, s = _binary(masks, maps)
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 3 or not 0 < max_fpr <= 1:
        raise ValueError("AUPRO needs [images, height, width] masks and max_fpr in (0,1]")
    weights = np.zeros(masks.shape, dtype=np.float64)
    count = 0
    for i, mask in enumerate(masks):
        for region in _regions(mask):
            yy, xx = np.array(region).T
            weights[i, yy, xx] = 1 / len(region)
            count += 1
    if count == 0 or y.all():
        return None
    fpr, pro = _curve(y, s, weights.ravel() / count)
    return _integrate_pro(fpr, pro, max_fpr)


def _integrate_pro(fpr, pro, max_fpr):
    # Preserve vertical segments at both FPR=0 and the integration limit.
    # Dropping points exactly at the limit lets interpolation replace a vertical
    # rise there with a diagonal from the previous FPR, adding spurious area.
    before = fpr <= max_fpr
    boundary = float(np.interp(max_fpr, fpr, pro))
    x = np.r_[fpr[before], max_fpr]
    v = np.r_[pro[before], boundary]
    return float(np.sum(np.diff(x) * (v[1:] + v[:-1]) / 2) / max_fpr)


def _evaluate_small_regions(masks, maps):
    """Use the original background denominator for every PRO curve."""
    masks = np.asarray(masks)
    y, s = _binary(masks, maps)
    if masks.ndim != 3:
        raise ValueError("Small-region AUPRO needs [images, height, width] masks")
    regions = []
    width = masks.shape[2]
    for i, mask in enumerate(masks):
        for region in _regions(mask):
            yy, xx = np.array(region).T
            regions.append(i * mask.size + yy * width + xx)
    threshold = float(np.quantile([len(region) for region in regions], 0.25)) if regions else None
    small = [region for region in regions if len(region) <= threshold] if regions else []
    if not regions or y.all():
        return {
            "pixel_auroc": None,
            "aupro_0_3": None,
            "small_aupro_0_05": None,
            "region_count": len(regions),
            "small_region_count": len(small),
            "small_region_q25_px": threshold,
        }
    order, ends, fpr = _curve_points(y, s)
    tpr = _recall(y.astype(float) / y.sum(), order, ends)
    weights = np.zeros(len(y), np.float64)
    for region in regions:
        weights[region] = 1 / (len(region) * len(regions))
    pro = _integrate_pro(fpr, _recall(weights, order, ends), 0.3)
    weights.fill(0)
    for region in small:
        weights[region] = 1 / (len(region) * len(small))
    return {
        "pixel_auroc": float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)),
        "aupro_0_3": pro,
        "small_aupro_0_05": _integrate_pro(fpr, _recall(weights, order, ends), 0.05),
        "region_count": len(regions),
        "small_region_count": len(small),
        "small_region_q25_px": threshold,
    }


def evaluate(labels, image_scores, masks, maps, *, small_regions=False):
    if small_regions:
        return {
            "image_auroc": binary_auroc(labels, image_scores),
            **_evaluate_small_regions(masks, maps),
            "aupro_connectivity": 8,
        }
    return {
        "image_auroc": binary_auroc(labels, image_scores),
        "pixel_auroc": binary_auroc(masks, maps),
        "aupro_0_3": aupro(masks, maps, 0.3),
        "aupro_connectivity": 8,
    }
