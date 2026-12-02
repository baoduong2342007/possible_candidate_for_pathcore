"""Paired study summaries, plots, and held-out deployment decisions."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from .metrics import PIXEL_SCORE_BINS, STRATA
from .protocol import (
    BUDGETS,
    DEFAULT_EXPANSION,
    EVALUATION_PHASES,
    LADDER_SELECTORS,
    MAX_FPR_INCREASE,
    MAX_TEST_FPR,
    MIN_BASELINE,
    MIN_GROUPS,
    NONINFERIORITY_MARGIN,
    PCA_FULL,
    POOL_FULL,
    PROJECTED_SELECTORS,
    PROTOTYPE_ABLATION_BUDGET,
    PROTOTYPE_BUDGETS,
    PROTOTYPE_MAIN,
    PROTOTYPE_SEARCH,
    SEGMENT_MAIN,
    SEGMENT_PCA_DIM,
    SEGMENT_SUITE,
    SEGMENT_UNMASKED,
    TARGET_FPR,
    Variant,
)

CNN_FULL = Variant("cnn", "full", "fp32").name
BOOTSTRAP_DRAWS = 50_000
BOOTSTRAP_SEED = 1734
PRIMARY = "small_pro"
MARGIN = -NONINFERIORITY_MARGIN
FAMILY_ALPHA = 0.05
POWER_GROUP_SIZES = {"holdout": 7, "external": 8, "visa": 12}
COVERAGE_GATES = (
    "primary_category_coverage", "fpr_category_coverage",
    "same_backbone_category_coverage", "same_backbone_fpr_category_coverage",
)
FLOOR_GATES = ("reference_small_pro_floor", "same_backbone_reference_small_pro_floor")
METRICS = (
    PRIMARY, "medium_pro", "large_pro", "pro", "small_aupro", "medium_aupro",
    "large_aupro", "aupro", "image_auroc", "image_ap", "pixel_auroc", "pixel_ap",
    "normal_fpr", "small_pro_at_full_threshold", "medium_pro_at_full_threshold",
    "large_pro_at_full_threshold", "pro_at_full_threshold", "normal_fpr_at_full_threshold",
)


def _read_records(phase_dir):
    records = {}
    for path in sorted(phase_dir.glob("*/*/*.json")):
        if path.name.endswith(".normal.json"):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        key = record["category"], record["seed"], record["variant"]
        if key in records:
            raise ValueError(f"duplicate study record for {key}")
        records[key] = record
    if not records:
        raise ValueError(f"no study records under {phase_dir}")
    return records


def _write_csv(path, rows, columns=()):
    columns = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _flat_record(record, records):
    row = {
        key: value for key, value in record.items()
        if key not in ("metrics", "components", "test_sources")
    }
    row.update(record["metrics"])
    for key, value in tuple(row.items()):
        if isinstance(value, dict):
            del row[key]
            row.update({f"{key}.{subkey}": subvalue for subkey, subvalue in value.items()})
    reference = Variant(record["backbone"], "full", "fp32").name
    full = records.get((record["category"], record["seed"], reference))
    if full is not None:
        row["reference_variant"] = reference
        row["reference_bank_bytes"] = full["bank_bytes"]
        row["bank_bytes_delta_vs_full"] = record["bank_bytes"] - full["bank_bytes"]
        row["bank_fraction_of_full"] = record["bank_bytes"] / full["bank_bytes"]
        row["artifact_fraction_of_full"] = (record.get("artifact_bytes", record["bank_bytes"])
                                            / full["bank_bytes"])
    return row


def _metric(record, metric):
    value = record["metrics"].get(metric)
    return float(value) if value is not None and np.isfinite(value) else None


def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def _bootstrap(deltas, probabilities):
    values = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    return np.quantile(values[indices].mean(axis=1), probabilities).tolist()


def _t_lower(deltas, alpha):
    """One-sided Student-t lower confidence bound for the mean of category deltas."""
    values = np.asarray(deltas, dtype=np.float64)
    if len(values) < 2:
        return None
    spread = values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean() - student_t.ppf(1 - alpha, len(values) - 1) * spread)


def _t_pvalue(deltas, margin=0.0):
    """One-sided p-value for H0: mean delta <= margin, against mean delta > margin."""
    values = np.asarray(deltas, dtype=np.float64)
    if len(values) < 2:
        return None
    spread = values.std(ddof=1) / np.sqrt(len(values))
    shift = values.mean() - margin
    if spread == 0:
        return 0.0 if shift > 0 else 1.0
    return float(student_t.sf(shift / spread, len(values) - 1))


def _required_mean(spread, groups, alpha=FAMILY_ALPHA):
    """Smallest mean delta whose t lower bound clears the margin with this many categories."""
    return MARGIN + student_t.ppf(1 - alpha, groups - 1) * spread / np.sqrt(groups)


def _macro(records, metric):
    groups = defaultdict(list)
    for row in records:
        value = _metric(row, metric)
        if value is not None:
            groups[row["category"]].append(value)
    return _mean(_mean(values) for values in groups.values()), len(groups)


def _pair_metrics(pairs, variant, reference):
    summary = []
    categories = []
    for metric in METRICS:
        by_category = defaultdict(list)
        aupro_bounds = defaultdict(list)
        for candidate, baseline in pairs:
            candidate_value = _metric(candidate, metric)
            baseline_value = _metric(baseline, metric)
            if candidate_value is not None and baseline_value is not None:
                category = candidate["category"]
                by_category[category].append((candidate_value, baseline_value))
                if metric == "small_aupro":
                    lower = _metric(candidate, "small_aupro_hist_lower")
                    upper = _metric(baseline, "small_aupro_hist_upper")
                    if lower is not None and upper is not None:
                        aupro_bounds[category].append(lower - upper)
        if not by_category:
            continue

        candidate_means, baseline_means = [], []
        for category, values in sorted(by_category.items()):
            candidate_mean, baseline_mean = np.mean(values, axis=0).tolist()
            candidate_means.append(candidate_mean)
            baseline_means.append(baseline_mean)
            category_row = {
                "variant": variant, "reference": reference, "metric": metric, "category": category,
                "paired_seeds": len(values), "candidate_macro": candidate_mean,
                "reference_macro": baseline_mean, "delta": candidate_mean - baseline_mean,
            }
            if metric == "small_aupro":
                bounds = aupro_bounds[category]
                category_row["delta_hist_lower"] = _mean(bounds) if len(bounds) == len(values) else None
            categories.append(category_row)

        deltas = np.asarray(candidate_means) - np.asarray(baseline_means)
        lo, hi = _bootstrap(deltas, [0.025, 0.975]) if len(deltas) > 1 else (None, None)
        summary.append({
            "variant": variant, "reference": reference, "metric": metric,
            "paired_categories": len(deltas),
            "paired_runs": sum(len(values) for values in by_category.values()),
            "candidate_macro": _mean(candidate_means), "reference_macro": _mean(baseline_means),
            "delta": _mean(deltas), "ci95_low": lo, "ci95_high": hi,
        })
    return summary, categories


def _transitions(pairs, variant, reference):
    rows = []
    for candidate, baseline in pairs:
        baseline_components = {
            (row["image_id"], row["component_id"]): row for row in baseline["components"]
        }
        counts = {size: Counter() for size in STRATA}
        for component in candidate["components"]:
            key = component["image_id"], component["component_id"]
            match = baseline_components.pop(key, None)
            if match is None or match["area"] != component["area"] or match["stratum"] != component["stratum"]:
                raise ValueError(f"component mismatch for {variant} vs {reference} in {candidate['category']}: {key}")
            before = match["recall"] >= 0.5
            after = component["recall"] >= 0.5
            counts[component["stratum"]][(before, after)] += 1
        if baseline_components:
            raise ValueError(f"unequal component coverage for {variant} vs {reference} in {candidate['category']}")
        for stratum, count in counts.items():
            rows.append({
                "variant": variant, "reference": reference, "category": candidate["category"],
                "seed": candidate["seed"], "stratum": stratum, "n_components": count.total(),
                "both_pass": count[True, True], "lost": count[True, False],
                "gained": count[False, True], "neither_pass": count[False, False],
            })
    return rows


def _paired_contrast(pair_summary, pair_categories, candidate, reference, alpha, metric=PRIMARY,
                     *, conservative=False):
    """Extract paired primary/FPR summaries and a one-sided Student-t lower bound over categories."""
    primary = pair_summary.get((candidate, reference, metric), {})
    fpr = pair_summary.get((candidate, reference, "normal_fpr"), {})
    key = "delta_hist_lower" if conservative else "delta"
    deltas = [
        category.get(key) for category in pair_categories
        if (category["variant"], category["reference"], category["metric"]) == (candidate, reference, metric)
    ]
    lower = _t_lower(deltas, alpha) if len(deltas) >= MIN_GROUPS and None not in deltas else None
    return primary, fpr, deltas, lower


def _superiority_check(candidate, comparator, budget, pair_summary, pair_categories, alpha=0.05):
    """Evaluate paired small-PRO superiority and FPR guardrails against a comparator."""
    primary, fpr, deltas, lower = _paired_contrast(pair_summary, pair_categories, candidate, comparator, alpha)
    aupro, _, _, aupro_lower = _paired_contrast(
        pair_summary, pair_categories, candidate, comparator, alpha, metric="small_aupro", conservative=True,
    )
    gates = {
        "small_pro_superiority": lower is not None and lower > 0,
        "small_aupro_noninferiority": aupro_lower is not None and aupro_lower >= MARGIN,
        "fpr_category_coverage": fpr.get("paired_categories", 0) >= MIN_GROUPS,
        "fpr_ceiling": fpr.get("candidate_macro", float("inf")) <= MAX_TEST_FPR,
        "fpr_delta_ceiling": fpr.get("delta", float("inf")) <= MAX_FPR_INCREASE,
    }
    return {
        "budget_bytes": budget, "candidate": candidate, "comparator": comparator,
        "one_sided_alpha": alpha, "paired_categories": len(deltas),
        "small_pro_superiority_p": (
            _t_pvalue(deltas) if len(deltas) >= MIN_GROUPS and None not in deltas else None
        ),
        "small_pro_delta": primary.get("delta"), "small_pro_lower_bound": lower,
        "small_aupro_delta": aupro.get("delta"), "small_aupro_lower_bound": aupro_lower,
        "normal_fpr_delta": fpr.get("delta"), "gates": gates,
        "status": "supported" if all(gates.values()) else "not_established",
    }


def _decision(lock, grouped, pair_summary, pair_categories, phase):
    if lock is None:
        return {"status": "missing_lock", "minimum_qualifying_budget": None, "budgets": []}
    budgets = lock.get("budgets", BUDGETS)
    required = PROTOTYPE_BUDGETS if lock.get("development_suite") in (
        "prototype", PROTOTYPE_SEARCH, SEGMENT_SUITE,
    ) else BUDGETS
    if not budgets or len(set(budgets)) != len(budgets) or set(budgets) != set(required):
        raise ValueError(f"Lock budgets must match prescribed budgets {required}")
    # Fixed-sequence testing: largest cap first, each at the full one-sided alpha.
    alpha = FAMILY_ALPHA
    results = []
    for budget in sorted(budgets, reverse=True):
        variant = lock["choices"].get(str(budget))
        row = {"budget_bytes": budget, "variant": variant}
        if variant is None:
            row["status"] = "no_locked_candidate"
            results.append(row)
            continue

        primary, fpr, deltas, lower = _paired_contrast(
            pair_summary, pair_categories, variant, CNN_FULL, alpha
        )
        aupro, _, _, aupro_lower = _paired_contrast(
            pair_summary, pair_categories, variant, CNN_FULL, alpha, metric="small_aupro", conservative=True,
        )
        _, _, _, aupro_point_lower = _paired_contrast(
            pair_summary, pair_categories, variant, CNN_FULL, alpha, metric="small_aupro",
        )
        rows = grouped.get(variant, [])
        limits_data = bool(rows) and all(int(item.get("artifact_bytes", item["bank_bytes"])) <= budget
                                         for item in rows)
        candidate_fpr = fpr.get("candidate_macro")
        fpr_delta = fpr.get("delta")
        baseline_pro = primary.get("reference_macro")
        gates = {
            "bank_bytes_within_budget": limits_data,
            "primary_category_coverage": len(deltas) >= MIN_GROUPS,
            "reference_small_pro_floor": baseline_pro is not None and baseline_pro >= MIN_BASELINE,
            "noninferiority_margin": lower is not None and lower >= MARGIN,
            "small_aupro_noninferiority": aupro_lower is not None and aupro_lower >= MARGIN,
            "fpr_category_coverage": fpr.get("paired_categories", 0) >= MIN_GROUPS,
            "normal_fpr_ceiling": candidate_fpr is not None and candidate_fpr <= MAX_TEST_FPR,
            "normal_fpr_increase_ceiling": fpr_delta is not None and fpr_delta <= MAX_FPR_INCREASE,
        }
        backbone = rows[0]["backbone"] if rows else None
        own_full = Variant(backbone, "full", "fp32").name if backbone else CNN_FULL
        if own_full != CNN_FULL:
            own_primary, own_fpr, own_deltas, own_lower = _paired_contrast(
                pair_summary, pair_categories, variant, own_full, alpha
            )
            own_aupro, _, _, own_aupro_lower = _paired_contrast(
                pair_summary, pair_categories, variant, own_full, alpha, metric="small_aupro", conservative=True,
            )
            _, _, _, own_aupro_point_lower = _paired_contrast(
                pair_summary, pair_categories, variant, own_full, alpha, metric="small_aupro",
            )
            own_baseline_pro = own_primary.get("reference_macro")
            own_fpr_delta = own_fpr.get("delta")
            # Prevent backbone upgrades or FPR drift from masking compression losses.
            gates.update({
                "same_backbone_category_coverage": len(own_deltas) >= MIN_GROUPS,
                "same_backbone_reference_small_pro_floor": (
                    own_baseline_pro is not None and own_baseline_pro >= MIN_BASELINE
                ),
                "same_backbone_noninferiority_margin": own_lower is not None and own_lower >= MARGIN,
                "same_backbone_small_aupro_noninferiority": (
                    own_aupro_lower is not None and own_aupro_lower >= MARGIN
                ),
                "same_backbone_fpr_category_coverage": own_fpr.get("paired_categories", 0) >= MIN_GROUPS,
                "same_backbone_normal_fpr_increase_ceiling": (
                    own_fpr_delta is not None and own_fpr_delta <= MAX_FPR_INCREASE
                ),
            })
        else:
            own_primary, own_fpr, own_deltas, own_lower = primary, fpr, deltas, lower
            own_aupro, own_aupro_lower = aupro, aupro_lower
            own_aupro_point_lower = aupro_point_lower
        point_gates = {**gates,
                       "small_aupro_noninferiority": aupro_point_lower is not None and aupro_point_lower >= MARGIN}
        if own_full != CNN_FULL:
            point_gates["same_backbone_small_aupro_noninferiority"] = (
                own_aupro_point_lower is not None and own_aupro_point_lower >= MARGIN
            )
        if not all(gates[key] for key in COVERAGE_GATES if key in gates):
            status = "insufficient_data"
        elif not all(gates[key] for key in FLOOR_GATES if key in gates):
            status = "baseline_below_floor"
        elif all(gates.values()):
            status = "qualifies"
        elif all(point_gates.values()):
            status = "aupro_resolution_limited"
        else:
            status = "does_not_qualify"
        row.update({
            "status": status,
            "gates": gates, "primary_paired_categories": len(deltas),
            "reference_small_pro": baseline_pro, "candidate_small_pro": primary.get("candidate_macro"),
            "small_pro_delta": primary.get("delta"), "small_pro_lower_bound": lower,
            "reference_small_aupro": aupro.get("reference_macro"),
            "candidate_small_aupro": aupro.get("candidate_macro"),
            "small_aupro_delta": aupro.get("delta"),
            "small_aupro_lower_bound": aupro_lower,
            "fpr_paired_categories": fpr.get("paired_categories", 0),
            "normal_fpr_delta": fpr_delta, "candidate_normal_fpr": candidate_fpr,
            "reference_normal_fpr": fpr.get("reference_macro"),
            "same_backbone_reference": own_full,
            "same_backbone_paired_categories": len(own_deltas),
            "same_backbone_reference_small_pro": own_primary.get("reference_macro"),
            "same_backbone_small_pro_delta": own_primary.get("delta"),
            "same_backbone_small_pro_lower_bound": own_lower,
            "same_backbone_reference_small_aupro": own_aupro.get("reference_macro"),
            "same_backbone_small_aupro_delta": own_aupro.get("delta"),
            "same_backbone_small_aupro_lower_bound": own_aupro_lower,
            "same_backbone_normal_fpr_delta": own_fpr.get("delta"),
            "same_backbone_reference_normal_fpr": own_fpr.get("reference_macro"),
        })
        results.append(row)
    # Budgets without a locked candidate are outside the tested family and do not stop the sequence.
    stopped = False
    for row in results:
        if row["status"] == "no_locked_candidate":
            continue
        row["unadjusted_status"] = row["status"]
        if stopped:
            row["status"] = "not_tested_after_stop"
        elif row["status"] != "qualifies":
            stopped = True
    results.sort(key=lambda row: row["budget_bytes"])
    qualified = [row["budget_bytes"] for row in results if row["status"] == "qualifies"]
    return {
        "status": "qualified_budget" if qualified else "no_qualified_budget",
        "phase": phase,
        "minimum_qualifying_budget": min(qualified) if qualified else None,
        "qualifying_locked_budgets": qualified, "one_sided_alpha": alpha,
        "testing_procedure": "fixed_sequence_largest_budget_first",
        "lower_bound": "one_sided_student_t_over_categories",
        "noninferiority_margin": MARGIN, "aupro_gate": "conservative_histogram_delta", "budgets": results,
    }


def _prototype_references(sample):
    backbone, selector, encoding, budget = (
        sample["backbone"], sample["selector"], sample["encoding"], sample.get("budget"),
    )
    refs = {}
    projection = sample.get("projection_dim")
    if selector in LADDER_SELECTORS:
        if selector == POOL_FULL and projection:
            refs[Variant(backbone, PCA_FULL, "fp32", pca_dim=projection).name] = "ladder_pool"
        return refs
    if selector in PROJECTED_SELECTORS and budget is not None and projection is not None:
        refs[Variant(backbone, POOL_FULL, "fp32", pca_dim=projection).name] = "ladder_selection_quantization"
    dim = sample.get("pca_dim")
    if dim is not None:
        if selector != "pca_greedy":
            refs[Variant(backbone, "pca_greedy", encoding, budget, pca_dim=dim).name] = "prototype_coreset_only"
        if selector == SEGMENT_MAIN:
            refs[Variant(backbone, PROTOTYPE_MAIN, encoding, budget, pca_dim=dim).name] = "prototype_emeans_soft"
            if budget == PROTOTYPE_ABLATION_BUDGET:
                refs[Variant(backbone, SEGMENT_UNMASKED, encoding, budget,
                             pca_dim=dim).name] = "prototype_segment_mask"
                refs[Variant(backbone, PROTOTYPE_MAIN, encoding, budget).name] = "prototype_emeans_soft_pca64"
            return refs
        if dim:
            raw = Variant(backbone, selector, encoding, budget, pca_dim=0,
                          expansion=sample.get("expansion", DEFAULT_EXPANSION))
            refs[raw.name] = "prototype_without_pca"
        if selector == PROTOTYPE_MAIN:
            refs[Variant(backbone, "emeans_soft_count", encoding, budget,
                         pca_dim=dim).name] = "prototype_without_recurrence"
            if sample.get("expansion", DEFAULT_EXPANSION) != DEFAULT_EXPANSION:
                refs[Variant(backbone, selector, encoding, budget,
                             pca_dim=dim).name] = "prototype_expansion_four"
            if backbone == "fusion":
                for branch in ("cnn", "vit"):
                    refs[Variant(branch, selector, encoding, budget,
                                 pca_dim=dim).name] = "prototype_single_backbone"
        if selector in (PROTOTYPE_MAIN, "emeans_hard", "emeans_soft_count", "lloyd_greedy", "emeans_late"):
            refs[Variant(backbone, "emeans_greedy", encoding, budget,
                         pca_dim=dim).name] = "prototype_two_stage"
        if selector == "emeans_greedy":
            refs[Variant(backbone, "emeans_only", encoding, budget,
                         pca_dim=dim).name] = "prototype_emeans_only"
        return refs
    if selector in PROJECTED_SELECTORS and encoding == "int8":
        refs[Variant(backbone, "pca_greedy", encoding, budget).name] = "prototype_coreset_only"
    if selector == "pca_greedy":
        refs[Variant(backbone, "greedy", encoding, budget).name] = "prototype_without_pca"
    if selector in (PROTOTYPE_MAIN, "emeans_hard", "emeans_soft_count", "lloyd_greedy", "emeans_late"):
        refs[Variant(backbone, "emeans_greedy", encoding, budget).name] = "prototype_two_stage"
    if selector == "emeans_greedy":
        refs[Variant(backbone, "emeans_only", encoding, budget).name] = "prototype_emeans_only"
    if selector == PROTOTYPE_MAIN:
        if encoding == "int8":
            refs[Variant(backbone, "emeans_soft_count", encoding, budget).name] = "prototype_without_recurrence"
            if backbone == "fusion":
                refs[Variant("cnn", "supported_tail", "fp16", budget).name] = "prototype_repo_candidate"
                for branch in ("cnn", "vit"):
                    refs[Variant(branch, selector, encoding, budget).name] = "prototype_single_backbone"
        else:
            refs[Variant(backbone, selector, "int8", budget).name] = "prototype_int8"
    return refs


def _prototype_gain(pair_summary, pair_categories):
    """One prespecified model-comparison test at the ablation budget."""
    budget = PROTOTYPE_ABLATION_BUDGET
    candidate = Variant("fusion", PROTOTYPE_MAIN, "int8", budget).name
    comparator = Variant("fusion", "pca_greedy", "int8", budget).name
    result = _superiority_check(candidate, comparator, budget, pair_summary, pair_categories, 0.05)
    result["small_pro_lower_one_sided_95"] = result.pop("small_pro_lower_bound")
    return result


def _segment_contrasts(pair_summary, pair_categories):
    """Prespecified 256 KiB comparisons for the confirmed-segment hybrid bank."""
    budget = PROTOTYPE_ABLATION_BUDGET
    candidate = Variant("fusion", SEGMENT_MAIN, "int8", budget, pca_dim=SEGMENT_PCA_DIM).name
    comparators = (
        ("vs_pca_greedy", Variant("fusion", "pca_greedy", "int8", budget, pca_dim=SEGMENT_PCA_DIM).name),
        ("vs_emeans_soft_pca32", Variant("fusion", PROTOTYPE_MAIN, "int8", budget, pca_dim=SEGMENT_PCA_DIM).name),
        ("vs_segment_unmasked", Variant("fusion", SEGMENT_UNMASKED, "int8", budget, pca_dim=SEGMENT_PCA_DIM).name),
        ("vs_emeans_soft_pca64", Variant("fusion", PROTOTYPE_MAIN, "int8", budget).name),
    )
    # Holm step-down over the four comparators, ordered by small-PRO superiority p-value.
    screened = {
        label: _superiority_check(candidate, comp, budget, pair_summary, pair_categories, FAMILY_ALPHA)
        for label, comp in comparators
    }
    order = sorted(screened, key=lambda label: (
        screened[label]["small_pro_superiority_p"] is None,
        screened[label]["small_pro_superiority_p"] or 0.0,
        label,
    ))
    results = {}
    stopped = False
    for rank, label in enumerate(order):
        level = FAMILY_ALPHA / (len(order) - rank)
        result = _superiority_check(candidate, dict(comparators)[label], budget,
                                    pair_summary, pair_categories, level)
        result["holm_rank"] = rank + 1
        if stopped:
            result["unadjusted_status"] = result["status"]
            result["status"] = "not_tested_after_stop"
        elif result["status"] != "supported":
            stopped = True
        results[label] = result
    return {label: results[label] for label, _ in comparators}


def _search_contrasts(lock, pair_summary, pair_categories):
    """Test whether the locked clustered candidate beats matched greedy at each budget."""
    shortlist = lock.get("shortlist", {})
    budgets = lock.get("budgets", PROTOTYPE_BUDGETS)
    rows = []
    stopped = False
    # Fixed sequence from the largest budget; budgets without both roles are not in the family.
    for budget in sorted(budgets, reverse=True):
        selected = shortlist.get(str(budget), {})
        clustered = selected.get("clustered")
        matched = selected.get("matched_greedy")
        if clustered and matched:
            result = _superiority_check(clustered, matched, budget, pair_summary, pair_categories, FAMILY_ALPHA)
            if stopped:
                result["unadjusted_status"] = result["status"]
                result["status"] = "not_tested_after_stop"
            elif result["status"] != "supported":
                stopped = True
            rows.append(result)
    return sorted(rows, key=lambda row: row["budget_bytes"])


def _power(grouped, pair_categories):
    """Development feasibility: spread of category deltas and the mean needed to clear the margin."""
    by_pair = defaultdict(list)
    for row in pair_categories:
        if row["metric"] in (PRIMARY, "small_aupro") and row.get("delta") is not None:
            by_pair[row["variant"], row["reference"], row["metric"]].append(row["delta"])
    rows = []
    for variant, records in sorted(grouped.items()):
        sample = records[0]
        if sample.get("budget") is None:
            continue
        own_full = Variant(sample["backbone"], "full", "fp32").name
        for reference in dict.fromkeys((CNN_FULL, own_full)):
            for metric in (PRIMARY, "small_aupro"):
                deltas = by_pair.get((variant, reference, metric), [])
                if len(deltas) < 2:
                    continue
                spread = float(np.std(deltas, ddof=1))
                rows.append({
                    "variant": variant, "reference": reference, "metric": metric,
                    "budget_bytes": sample["budget"], "dev_categories": len(deltas),
                    "dev_mean_delta": float(np.mean(deltas)), "dev_category_sd": spread,
                    "required_mean_delta": {
                        phase: float(_required_mean(spread, groups))
                        for phase, groups in POWER_GROUP_SIZES.items()
                    },
                })
    return {
        "margin": MARGIN, "one_sided_alpha": FAMILY_ALPHA,
        "note": "Mean category delta a held-out phase must reach for the Student-t lower bound "
                "to clear the margin if its category SD equals the development SD.",
        "rows": rows,
    }


def _plot(report_dir, phase, grouped, paired, choices, metric=PRIMARY):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    points = defaultdict(list)
    for row in paired:
        variant = row["variant"]
        sample = grouped[variant][0]
        budget = sample.get("budget")
        if row["metric"] != metric or row["reference_type"] != "same_backbone" or not budget:
            continue
        dim = sample.get("pca_dim")
        expansion = sample.get("expansion", DEFAULT_EXPANSION)
        if dim is not None and phase == "dev":
            # The CSV contains the complete grid. Keep the dev chart readable.
            if (sample["backbone"] != "fusion" or sample["encoding"] != "int8"
                    or sample["selector"] not in ("pca_greedy", PROTOTYPE_MAIN, SEGMENT_MAIN, SEGMENT_UNMASKED)
                    or expansion != DEFAULT_EXPANSION):
                continue
        label = " / ".join(sample[key] for key in ("backbone", "selector", "encoding"))
        if dim is not None:
            label += f" / PCA {dim}" if dim else " / raw"
            if expansion != DEFAULT_EXPANSION:
                label += f" / K:M {expansion}"
        family = label
        points[family].append((int(budget), row))
    if not points:
        return
    mark_width = 4.0 if len(points) > 15 else 3.0
    fig, ax = plt.subplots(figsize=(9 + mark_width, max(5.2, 0.24 * len(points) + 2)))
    for label, observations in sorted(points.items()):
        observations.sort(key=lambda item: item[0])
        x = [budget for budget, _ in observations]
        y = [row["delta"] if metric == PRIMARY else row["candidate_macro"] for _, row in observations]
        (line,) = ax.plot(x, y, marker="o", markersize=4, linewidth=1, label=label)
        for (budget, row), point in zip(observations, y, strict=True):
            if metric == PRIMARY and row["ci95_low"] is not None:
                ax.vlines(budget, row["ci95_low"], row["ci95_high"], color=line.get_color(), alpha=0.55)
            if choices.get(str(budget)) == row["variant"]:
                ax.scatter(budget, point, marker="D", facecolor="white", edgecolor=line.get_color(), zorder=4)
    ticks = sorted({budget for observations in points.values() for budget, _ in observations})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [f"{budget / 1024:g}" for budget in ticks])
    if metric == PRIMARY:
        ax.axhline(0, color="0.35", linewidth=0.8)
        ax.axhline(MARGIN, color="0.45", linewidth=0.8, linestyle="--")
        ax.yaxis.set_major_formatter(PercentFormatter(1, symbol=" pp"))
        ax.set(ylabel="Candidate − full FP32 small-component PRO",
               title=f"{phase.title()} small-defect localization at {TARGET_FPR:.0%} calibration FPR")
        filename = "small_pro_by_budget.png"
    else:
        ax.axhline(MAX_TEST_FPR, color="0.45", linewidth=0.8, linestyle="--")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set(ylabel="Macro FPR on normal test images", title=f"{phase.title()} false positives")
        filename = "normal_fpr_by_budget.png"
    ax.set_xlabel("Memory-bank budget (KiB)")
    ax.grid(axis="y", color="0.90")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
    fig.savefig(report_dir / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _percentage(value):
    return "—" if value is None else f"{value:.2%}"


def _write_notes(report_dir, phase, records, decision, cutoff):
    lines = [
        f"# {phase.title()} compression study",
        "",
        f"Evaluated {len(records)} runs across {len({key[0] for key in records})} product categories.",
        "",
        "Small-component PRO averages the fraction of pixels detected in each small defect. "
        f"Each run calibrates to at most {TARGET_FPR:.0%} FPR on all pooled normal calibration pixels, "
        "using an exact float32 order statistic. Strict exceedance may attain a lower FPR on ties. "
        "Paired effects are candidate minus reference. "
        "The analysis averages matching seeds within each category and gives equal weight to categories. "
        f"Each descriptive two-sided 95% interval uses {BOOTSTRAP_DRAWS:,} category bootstrap draws "
        "when at least two categories are paired. Decision bounds use a one-sided Student-t bound "
        "over category deltas.",
        "",
        f"Pixel AUROC, pixel AP, and normalized AUPRO through FPR {cutoff:g} use a pooled histogram "
        f"with {PIXEL_SCORE_BINS:,} ordered float32 score bins. The AUPRO bounds in the run table "
        "cover any ordering of positive and background scores within each bin. "
        "Small-AUPRO decisions bound category deltas from candidate histogram lower bounds "
        "minus reference histogram upper bounds. A cap passing only with the histogram point estimate "
        "is marked aupro_resolution_limited. "
        "Image ranks and fixed-threshold decisions use exact scores. Paired component transitions count recall "
        "of at least 50% as detected and are reported per category and seed.",
    ]
    if phase in ("holdout", *EVALUATION_PHASES):
        lines.extend(["", "## Locked deployment candidates", ""])
        if phase == "ksdd2":
            lines.append("KolektorSDD2 is a single-domain out-of-distribution check (1 category); "
                         f"the >={MIN_GROUPS} category gates report insufficient_data by design.")
        if decision["status"] == "missing_lock":
            lines.append("The development lock was missing, so deployment eligibility could not be assessed.")
        else:
            minimum = decision["minimum_qualifying_budget"]
            lines.append(f"The smallest qualifying tested budget was {minimum:,} bytes." if minimum is not None
                         else "No tested budget qualified.")
            if phase != "holdout":
                lines.append("This replication applies the same criteria to the development-locked candidates.")
        if decision["status"] != "missing_lock":
            lines.extend([
                "",
                f"The decision requires paired small-component PRO and normal FPR from at least {MIN_GROUPS} categories, "
                f"full-bank small-component PRO of at least {MIN_BASELINE:.0%}, a one-sided Student-t lower bound "
                f"(alpha {FAMILY_ALPHA:g}) of at least {MARGIN * 100:g} percentage points for both small-PRO and "
                "threshold-free small-AUPRO against both full CNN and the candidate's own full backbone, "
                f"normal FPR at most {MAX_TEST_FPR:.0%}, and an FPR increase of at most {MAX_FPR_INCREASE * 100:g} "
                "percentage point. Budgets are tested in a fixed sequence from the largest; testing stops at the "
                "first budget that does not qualify. Missing categories give insufficient_data and a full-bank "
                "floor failure gives baseline_below_floor.",
                "",
                "| Budget (bytes) | Candidate | Paired categories | Δ vs CNN | Δ vs own full | Own-full LB | Δ small AUPRO | AUPRO LB | Normal FPR | Decision |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ])
            for row in decision["budgets"]:
                lines.append(
                    f"| {row['budget_bytes']:,} | {row['variant'] or '—'} | "
                    f"{row.get('primary_paired_categories', '—')} | {_percentage(row.get('small_pro_delta'))} | "
                    f"{_percentage(row.get('same_backbone_small_pro_delta'))} | "
                    f"{_percentage(row.get('same_backbone_small_pro_lower_bound'))} | "
                    f"{_percentage(row.get('same_backbone_small_aupro_delta'))} | "
                    f"{_percentage(row.get('same_backbone_small_aupro_lower_bound'))} | "
                    f"{_percentage(row.get('candidate_normal_fpr'))} | "
                    f"{row['status'].replace('_', ' ')} |"
                )
    (report_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(outdir: str | Path, phase: str, records: dict | None = None) -> Path:
    """Write per-run, paired, and deployment summaries into the phase report directory."""
    outdir = Path(outdir)
    phase_dir = outdir / phase
    records = _read_records(phase_dir) if records is None else records
    if not records:
        raise ValueError(f"no study records under {phase_dir}")
    lock_path = outdir / "lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else None
    choices = lock["choices"] if lock else {}
    shortlist = lock.get("shortlist", {}) if lock else {}
    grouped = defaultdict(list)
    for row in records.values():
        grouped[row["variant"]].append(row)

    variant_summary = []
    paired = []
    paired_categories = []
    transitions = []
    for variant, rows in sorted(grouped.items()):
        sample = rows[0]
        summary = {
            "variant": variant, "backbone": sample["backbone"], "selector": sample["selector"],
            "encoding": sample["encoding"], "budget_bytes": sample.get("budget"),
            "pca_dim": sample.get("projection_dim"), "expansion": sample.get("expansion"),
            "n_runs": len(rows), "n_categories": len({row["category"] for row in rows}),
            "median_bank_bytes": float(np.median([row["bank_bytes"] for row in rows])),
            "median_artifact_bytes": float(np.median([
                row.get("artifact_bytes", row["bank_bytes"]) for row in rows
            ])),
            "median_vectors": float(np.median([row["n_vectors"] for row in rows])),
            "locked": variant in choices.values(),
        }
        for target_key, section, field in (
            ("median_search_ms", "timing", "search_median_ms"),
            ("median_encoder_ms", "timing", "encoder_ms_per_image"),
            ("median_estimated_e2e_ms", "timing", "estimated_e2e_ms_per_image"),
            ("median_bank_decoded_fp32_bytes", "runtime_memory", "bank_decoded_fp32_bytes"),
            ("median_cuda_peak_allocated_bytes", "runtime_memory", "cuda_peak_allocated_bytes"),
            ("median_process_peak_rss_bytes", "runtime_memory", "process_peak_rss_bytes"),
            ("median_encoder_param_bytes", "runtime_memory", "encoder_param_bytes"),
        ):
            vals = [row.get(section, {}).get(field) for row in rows]
            vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
            summary[target_key] = float(np.median(vals)) if vals else None
        for metric in METRICS:
            value, count = _macro(rows, metric)
            summary[metric] = value
            summary[f"{metric}_categories"] = count
        for stratum in STRATA:
            summary[f"n_{stratum}_components_across_runs"] = sum(
                row["metrics"][f"n_{stratum}_components"] for row in rows
            )
        variant_summary.append(summary)

        own_full = Variant(sample["backbone"], "full", "fp32").name
        references = {CNN_FULL: "cnn", own_full: "same_backbone"}
        if sample["encoding"] == "int4" and sample.get("budget") is not None:
            equal_budget = Variant(
                sample["backbone"], sample["selector"], "fp16", sample["budget"],
                pca_dim=sample.get("pca_dim"), expansion=sample.get("expansion", DEFAULT_EXPANSION),
            ).name
            references[equal_budget] = "same_budget_fp16"
        references.update(_prototype_references(sample))
        selection = shortlist.get(str(sample.get("budget")), {})
        if variant == selection.get("clustered") and selection.get("greedy"):
            references.setdefault(selection["greedy"], "prototype_best_dev_greedy")
        for reference, reference_type in references.items():
            if reference == variant:
                continue
            pairs = []
            for candidate in rows:
                match = records.get((candidate["category"], candidate["seed"], reference))
                if match is not None:
                    for digest_key in ("normal_digest", "dataset_digest"):
                        if candidate.get(digest_key) != match.get(digest_key):
                            raise ValueError(
                                f"unmatched {digest_key} for {variant} vs {reference} in "
                                f"{candidate['category']} seed {candidate['seed']}"
                            )
                    pairs.append((candidate, match))
            pair_summary, category_summary = _pair_metrics(pairs, variant, reference)
            for row in pair_summary:
                row["reference_type"] = reference_type
                row["candidate_runs"] = len(rows)
            paired.extend(pair_summary)
            paired_categories.extend(category_summary)
            if reference_type != "cnn":
                pair_transitions = _transitions(pairs, variant, reference)
                for row in pair_transitions:
                    row["reference_type"] = reference_type
                transitions.extend(pair_transitions)

    report_dir = phase_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(report_dir / "runs.csv", [_flat_record(record, records) for record in records.values()])
    _write_csv(report_dir / "variants.csv", variant_summary)
    if shortlist:
        summaries = {row["variant"]: row for row in variant_summary}
        fields = ("backbone", "selector", "encoding", "pca_dim", "expansion",
                  "median_artifact_bytes", PRIMARY, "normal_fpr")
        shortlist_rows = []
        for budget, selected in shortlist.items():
            for role, name in selected.items():
                summary = summaries.get(name, {})
                shortlist_rows.append({
                    "budget_bytes": int(budget), "role": role, "variant": name,
                    **{key: summary.get(key) for key in fields},
                })
        _write_csv(report_dir / "search_shortlist.csv", shortlist_rows)
    _write_csv(report_dir / "paired_metrics.csv", paired, ("variant", "reference", "metric"))
    _write_csv(report_dir / "paired_categories.csv", paired_categories, ("variant", "reference", "metric", "category"))
    if any(row["selector"] in PROJECTED_SELECTORS for row in records.values()):
        contrasts = [row for row in paired if row["reference_type"].startswith(("prototype_", "ladder_"))]
        _write_csv(report_dir / "prototype_contrasts.csv", contrasts,
                   ("variant", "reference", "reference_type", "metric"))
    _write_csv(report_dir / "component_transitions.csv", transitions,
               ("variant", "reference", "category", "seed", "stratum"))
    decision = None
    if phase in ("holdout", *EVALUATION_PHASES):
        lookup = {(row["variant"], row["reference"], row["metric"]): row for row in paired}
        decision = _decision(lock, grouped, lookup, paired_categories, phase)
        if lock and lock.get("development_suite") == "prototype":
            decision["prototype_vs_pca_greedy_at_256_kib"] = _prototype_gain(lookup, paired_categories)
        elif lock and lock.get("development_suite") == PROTOTYPE_SEARCH:
            decision["prototype_search_clustered_vs_matched_greedy"] = _search_contrasts(
                lock, lookup, paired_categories
            )
        elif lock and lock.get("development_suite") == SEGMENT_SUITE:
            decision["segment_contrasts_at_256_kib"] = _segment_contrasts(lookup, paired_categories)
        (report_dir / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    if phase == "dev":
        (report_dir / "power.json").write_text(
            json.dumps(_power(grouped, paired_categories), indent=2) + "\n", encoding="utf-8"
        )
    _plot(report_dir, phase, grouped, paired, choices)
    _plot(report_dir, phase, grouped, paired, choices, metric="normal_fpr")
    cutoff = next(iter(records.values()))["metrics"]["aupro_cutoff"]
    _write_notes(report_dir, phase, records, decision, cutoff)
    return report_dir
