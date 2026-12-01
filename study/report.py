"""Paired study summaries, plots, and held-out deployment decisions."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .metrics import CALIBRATION_PIXEL_LIMIT, PIXEL_SCORE_BINS, STRATA
from .protocol import (
    BUDGETS,
    MAX_FPR_INCREASE,
    MAX_TEST_FPR,
    MIN_BASELINE,
    MIN_GROUPS,
    NONINFERIORITY_MARGIN,
    TARGET_FPR,
    Variant,
)

CNN_FULL = Variant("cnn", "full", "fp32").name
BOOTSTRAP_DRAWS = 50_000
BOOTSTRAP_SEED = 1734
PRIMARY = "small_pro"
MARGIN = -NONINFERIORITY_MARGIN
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
        for candidate, baseline in pairs:
            candidate_value = _metric(candidate, metric)
            baseline_value = _metric(baseline, metric)
            if candidate_value is not None and baseline_value is not None:
                by_category[candidate["category"]].append((candidate_value, baseline_value))
        if not by_category:
            continue

        candidate_means, baseline_means = [], []
        for category, values in sorted(by_category.items()):
            candidate_mean, baseline_mean = np.mean(values, axis=0).tolist()
            candidate_means.append(candidate_mean)
            baseline_means.append(baseline_mean)
            categories.append({
                "variant": variant, "reference": reference, "metric": metric, "category": category,
                "paired_seeds": len(values), "candidate_macro": candidate_mean,
                "reference_macro": baseline_mean, "delta": candidate_mean - baseline_mean,
            })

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


def _decision(lock, grouped, pair_summary, pair_categories, phase):
    if lock is None:
        return {"status": "missing_lock", "minimum_qualifying_budget": None, "budgets": []}
    budgets = lock.get("budgets", BUDGETS)
    if not budgets or len(set(budgets)) != len(budgets) or set(budgets) != set(BUDGETS):
        raise ValueError(f"lock budgets must match prescribed budgets {BUDGETS}")
    alpha = 0.05 / len(budgets)
    results = []
    for budget in sorted(budgets):
        variant = lock["choices"].get(str(budget))
        row = {"budget_bytes": budget, "variant": variant}
        if variant is None:
            row["status"] = "no_locked_candidate"
            results.append(row)
            continue

        primary = pair_summary.get((variant, CNN_FULL, PRIMARY), {})
        fpr = pair_summary.get((variant, CNN_FULL, "normal_fpr"), {})
        deltas = [
            category["delta"] for category in pair_categories
            if (category["variant"], category["reference"], category["metric"]) == (variant, CNN_FULL, PRIMARY)
        ]
        lower = _bootstrap(deltas, [alpha])[0] if len(deltas) >= MIN_GROUPS else None
        rows = grouped.get(variant, [])
        limits_data = bool(rows) and all(int(item["bank_bytes"]) <= budget for item in rows)
        candidate_fpr = fpr.get("candidate_macro")
        fpr_delta = fpr.get("delta")
        baseline_pro = primary.get("reference_macro")
        gates = {
            "bank_bytes_within_budget": limits_data,
            "primary_category_coverage": len(deltas) >= MIN_GROUPS,
            "reference_small_pro_floor": baseline_pro is not None and baseline_pro >= MIN_BASELINE,
            "noninferiority_margin": lower is not None and lower >= MARGIN,
            "fpr_category_coverage": fpr.get("paired_categories", 0) >= MIN_GROUPS,
            "normal_fpr_ceiling": candidate_fpr is not None and candidate_fpr <= MAX_TEST_FPR,
            "normal_fpr_increase_ceiling": fpr_delta is not None and fpr_delta <= MAX_FPR_INCREASE,
        }
        row.update({
            "status": "qualifies" if all(gates.values()) else "does_not_qualify",
            "gates": gates, "primary_paired_categories": len(deltas),
            "reference_small_pro": baseline_pro, "candidate_small_pro": primary.get("candidate_macro"),
            "small_pro_delta": primary.get("delta"), "small_pro_lower_bound": lower,
            "fpr_paired_categories": fpr.get("paired_categories", 0),
            "normal_fpr_delta": fpr_delta, "candidate_normal_fpr": candidate_fpr,
            "reference_normal_fpr": fpr.get("reference_macro"),
        })
        results.append(row)
    qualified = [row["budget_bytes"] for row in results if row["status"] == "qualifies"]
    return {
        "status": "qualified_budget" if qualified else "no_qualified_budget",
        "minimum_qualifying_budget": min(qualified) if qualified and phase == "holdout" else None,
        "qualifying_locked_budgets": qualified, "one_sided_alpha": alpha,
        "noninferiority_margin": MARGIN, "budgets": results,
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
        family = sample["backbone"], sample["selector"], sample["encoding"]
        points[family].append((int(budget), row))
    if not points:
        return
    mark_width = 4.0 if len(points) > 15 else 3.0
    fig, ax = plt.subplots(figsize=(9 + mark_width, max(5.2, 0.24 * len(points) + 2)))
    for (backbone, selector, encoding), observations in sorted(points.items()):
        observations.sort(key=lambda item: item[0])
        x = [budget for budget, _ in observations]
        y = [row["delta"] if metric == PRIMARY else row["candidate_macro"] for _, row in observations]
        (line,) = ax.plot(x, y, marker="o", markersize=4, linewidth=1, label=f"{backbone} / {selector} / {encoding}")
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
        f"Each run calibrates its threshold at a nominal {TARGET_FPR:.0%} FPR on normal pixels, "
        f"using deterministic pooled subsampling above {CALIBRATION_PIXEL_LIMIT:,} pixels. "
        "Paired effects are candidate minus reference. "
        "The analysis averages matching seeds within each category and gives equal weight to categories. "
        f"Each two-sided 95% interval uses {BOOTSTRAP_DRAWS:,} category bootstrap draws "
        "when at least two categories are paired.",
        "",
        f"Pixel AUROC, pixel AP, and normalized AUPRO through FPR {cutoff:g} use a pooled histogram "
        f"with {PIXEL_SCORE_BINS:,} ordered float32 score bins. The AUPRO bounds in the run table "
        "cover any ordering of positive and background scores within each bin. "
        "Image ranks and fixed-threshold decisions use exact scores. Paired component transitions count recall "
        "of at least 50% as detected and are reported per category and seed.",
    ]
    if phase in ("holdout", "external"):
        lines.extend(["", "## Locked deployment candidates", ""])
        if decision["status"] == "missing_lock":
            lines.append("The development lock was missing, so deployment eligibility could not be assessed.")
        elif phase == "holdout":
            minimum = decision["minimum_qualifying_budget"]
            lines.append(f"The smallest qualifying tested budget was {minimum:,} bytes." if minimum is not None
                         else "No tested budget qualified.")
        else:
            lines.append("The external replication applies the same criteria to the development-locked candidates.")
        if decision["status"] != "missing_lock":
            lines.extend([
                "",
                f"The decision requires paired small-component PRO and normal FPR from at least {MIN_GROUPS} categories, "
                f"full CNN small-component PRO of at least {MIN_BASELINE:.0%}, a one-sided Bonferroni-adjusted bootstrap "
                f"lower bound of at least {MARGIN * 100:g} percentage points, normal FPR at most {MAX_TEST_FPR:.0%}, "
                f"and an FPR increase of at most {MAX_FPR_INCREASE * 100:g} percentage point above full CNN.",
                "",
                "| Budget (bytes) | Candidate | Paired categories | Δ small PRO | Adjusted lower bound | Normal FPR | Decision |",
                "| ---: | --- | ---: | ---: | ---: | ---: | --- |",
            ])
            for row in decision["budgets"]:
                lines.append(
                    f"| {row['budget_bytes']:,} | {row['variant'] or '—'} | "
                    f"{row.get('primary_paired_categories', '—')} | {_percentage(row.get('small_pro_delta'))} | "
                    f"{_percentage(row.get('small_pro_lower_bound'))} | {_percentage(row.get('candidate_normal_fpr'))} | "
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
            "n_runs": len(rows), "n_categories": len({row["category"] for row in rows}),
            "median_bank_bytes": float(np.median([row["bank_bytes"] for row in rows])),
            "median_vectors": float(np.median([row["n_vectors"] for row in rows])),
            "locked": variant in choices.values(),
        }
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
            equal_budget = Variant(sample["backbone"], sample["selector"], "fp16", sample["budget"]).name
            references[equal_budget] = "same_budget_fp16"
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
    _write_csv(report_dir / "paired_metrics.csv", paired, ("variant", "reference", "metric"))
    _write_csv(report_dir / "paired_categories.csv", paired_categories, ("variant", "reference", "metric", "category"))
    _write_csv(report_dir / "component_transitions.csv", transitions,
               ("variant", "reference", "category", "seed", "stratum"))
    decision = None
    if phase in ("holdout", "external"):
        lookup = {(row["variant"], row["reference"], row["metric"]): row for row in paired}
        decision = _decision(lock, grouped, lookup, paired_categories, phase)
        (report_dir / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    _plot(report_dir, phase, grouped, paired, choices)
    _plot(report_dir, phase, grouped, paired, choices, metric="normal_fpr")
    cutoff = next(iter(records.values()))["metrics"]["aupro_cutoff"]
    _write_notes(report_dir, phase, records, decision, cutoff)
    return report_dir
