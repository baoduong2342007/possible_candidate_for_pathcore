"""Command-line entry points to plan, run, freeze, verify, and report."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from .protocol import (
    BUDGETS, CATEGORIES, EVALUATION_PHASES, MAX_FPR_INCREASE, MAX_TEST_FPR, MIN_BASELINE, MIN_GROUPS,
    NONINFERIORITY_MARGIN, PROTOTYPE_BUDGETS, PROTOTYPE_SEARCH, SEEDS, SEGMENT_SUITE, VERSION, Variant,
    candidates, ladder_refs, prototype_choices, search_trials, segment_choices, variants,
)
from .trace import canonical_hash, implementation_digest, read_json, verify_run_files, write_json


def expected(phase, suite, choices=None):
    return {(category, seed, variant.name): variant
            for category in CATEGORIES[phase] for seed in SEEDS
            for variant in variants(phase, suite, choices)}


def valid_records(out, phase, suite, code, choices=None, verify_files=False):
    rows = {}
    seen_sources = defaultdict(set)
    seen_artifacts = {}
    environments = set()
    missing = []
    for key, variant in expected(phase, suite, choices).items():
        cat, seed, name = key
        folder = out / phase / cat / str(seed)
        path = folder / f"{name}.json"
        if not path.exists():
            missing.append(path.relative_to(out))
            continue
        row = read_json(path)
        if (row["phase"], row["category"], row["seed"], row["variant"]) != (phase, *key):
            raise ValueError(f"Record identity mismatch: {path}")
        if row["run_id"] != code or row["budget"] != variant.budget:
            raise ValueError(f"Research code or budget mismatch: {path}")
        total = row.get("artifact_bytes", row["bank_bytes"])
        pca_bytes = row.get("pca_bytes", 0)
        if (row["bank_bytes"] <= 0 or pca_bytes < 0 or total != row["bank_bytes"] + pca_bytes
                or bool(variant.projection_dim) != (pca_bytes > 0)
                or (variant.pca_dim is not None
                    and (row.get("pca_dim") != variant.pca_dim or row.get("expansion") != variant.expansion))
                or (variant.budget and total > variant.budget)):
            raise ValueError(f"Deployment artifacts exceed budget or have invalid accounting: {path}")
        seen_sources[cat].add((row["normal_digest"], row["dataset_digest"]))
        environments.add(canonical_hash(row["environment"]))
        if verify_files:
            verify_run_files(out, folder, name, row, seen_artifacts)
        rows[key] = row
    if missing:
        raise ValueError(f"{phase}/{suite}: {len(missing)} missing records. First: {missing[:3]}")
    if any(len(pair) != 1 for pair in seen_sources.values()):
        raise ValueError(f"{phase}: variants within a product used different input data")
    if len(environments) != 1:
        raise ValueError(f"{phase}/{suite}: records use different runtime settings or batch sizes")
    return rows


def dev_digest(dev):
    return canonical_hash([dev[key] for key in sorted(dev)])


def development_preservation(rows, variant):
    """Point-estimate screen on dev using the same references as confirmation."""
    references = sorted({"cnn", variant.backbone})
    for backbone in references:
        full = Variant(backbone, "full", "fp32").name
        matched = defaultdict(list)
        for group in CATEGORIES["dev"]:
            for metric in ("small_pro", "small_aupro", "normal_fpr"):
                pairs = [(rows[group, seed, variant.name]["metrics"].get(metric),
                          rows[group, seed, full]["metrics"].get(metric)) for seed in SEEDS]
                if all(a is not None and b is not None for a, b in pairs):
                    matched[metric].append((fmean(a - b for a, b in pairs), fmean(b for _, b in pairs)))
        if any(len(matched[metric]) < MIN_GROUPS for metric in ("small_pro", "small_aupro", "normal_fpr")):
            return False
        if (fmean(b for _, b in matched["small_pro"]) < MIN_BASELINE
                or fmean(a for a, _ in matched["small_pro"]) < -NONINFERIORITY_MARGIN
                or fmean(a for a, _ in matched["small_aupro"]) < -NONINFERIORITY_MARGIN
                or fmean(a for a, _ in matched["normal_fpr"]) > MAX_FPR_INCREASE):
            return False
    return True


def rank_development(rows, budgets, trials, *, search=False):
    rankings = {}
    for budget in budgets:
        ranking = []
        for v in (v for v in trials if v.budget == budget):
            small, fpr, used, sizes = [], [], [], []
            missing_fpr = False
            for group in CATEGORIES["dev"]:
                runs = [rows[group, seed, v.name] for seed in SEEDS]
                metrics = [run["metrics"] for run in runs]
                if search:
                    sizes.extend(run["artifact_bytes"] for run in runs)
                if all(m["small_pro"] is not None for m in metrics):
                    small.append(fmean(m["small_pro"] for m in metrics))
                    used.append(group)
                if all(m["normal_fpr"] is not None for m in metrics):
                    fpr.append(fmean(m["normal_fpr"] for m in metrics))
                else:
                    missing_fpr = True
            score = fmean(small) if small else None
            rate = fmean(fpr) if fpr else None
            eligible = len(used) >= MIN_GROUPS and not missing_fpr and rate is not None and rate <= MAX_TEST_FPR
            ranking.append({
                "variant": v.name, "small_pro": score, "normal_fpr": rate,
                "small_groups": used, "eligible": eligible,
                "dev_preservation_screen": eligible and development_preservation(rows, v),
                **({"median_artifact_bytes": median(sizes)} if search else {}),
            })
        ranking.sort(key=lambda row: (
            not row["eligible"],
            not row["dev_preservation_screen"],
            -(row["small_pro"] if row["small_pro"] is not None else -1),
            row["normal_fpr"] if row["normal_fpr"] is not None else 1,
            row.get("median_artifact_bytes", 0),
            row["variant"],
        ))
        rankings[str(budget)] = ranking
    return rankings


def search_shortlist(rankings, trials):
    by_name = {v.name: v for v in trials}
    shortlist = {}
    for budget, ranking in rankings.items():
        eligible = [by_name[row["variant"]] for row in ranking if row["eligible"]]
        best_greedy = next((v for v in eligible if v.selector == "pca_greedy"), None)
        best_clustered = next((v for v in eligible if v.selector != "pca_greedy"), None)
        matched = None
        if best_clustered:
            matched = Variant(best_clustered.backbone, "pca_greedy", best_clustered.encoding,
                              best_clustered.budget, pca_dim=best_clustered.pca_dim)
            if matched.name not in by_name:
                raise ValueError(f"Missing matched greedy control: {matched.name}")
        shortlist[budget] = {
            role: v.name if v else None for role, v in (
                ("winner", eligible[0] if eligible else None),
                ("greedy", best_greedy), ("clustered", best_clustered), ("matched_greedy", matched),
            )
        }
    return shortlist


def create_lock(out, code, suite="core"):
    destination = out / "lock.json"
    if destination.exists():
        raise ValueError(f"{destination} already exists. Keep it and use a new output for a new protocol.")
    rows = valid_records(out, "dev", suite, code, verify_files=True)
    budgets = BUDGETS if suite == "core" else PROTOTYPE_BUDGETS
    rankings = {}
    extra = {}
    rule = ("Eligible: >=5 development groups with small defects and macro normal FPR <=.02. "
            "Prioritize candidates whose paired dev point estimates meet the full-bank floors, "
            "small-PRO and small-AUPRO margins, and FPR increase cap. "
            "Then select highest development macro small-PRO and lowest normal FPR")
    if suite == "prototype":
        choices = prototype_choices()
        rule = ("Prespecified fusion PCA e-means recurrence-weighted INT8 at every budget. "
                "Development results do not select or tune the candidate.")
    elif suite == SEGMENT_SUITE:
        choices = segment_choices()
        rule = ("Prespecified fusion PCA32 confirmed-segment + raw-patch INT8 bank at every budget. "
                "Development results do not select or tune the candidate.")
    elif suite == PROTOTYPE_SEARCH:
        trials = search_trials()
        rankings = rank_development(rows, budgets, trials, search=True)
        shortlist = search_shortlist(rankings, trials)
        choices = {budget: selected["winner"] for budget, selected in shortlist.items()}
        extra = {"shortlist": shortlist, "confirmation_variants": sorted({
            name for selected in shortlist.values() for name in selected.values() if name is not None
        })}
        rule += ", then smallest median total bytes, then variant ID."
    else:
        rankings = rank_development(rows, budgets, tuple(candidates()))
        choices = {budget: ranking[0]["variant"] if ranking[0]["eligible"] else None
                   for budget, ranking in rankings.items()}
        rule += ", then variant ID."
    content = {
        "version": VERSION, "run_id": code, "choices": choices,
        "development_suite": suite,
        "categories": {k: list(v) for k, v in CATEGORIES.items()},
        "seeds": list(SEEDS), "budgets": list(budgets),
        "development_records_sha256": dev_digest(rows),
        "rule": rule,
        "rankings": rankings,
        **extra,
    }
    write_json(destination, {**content, "lock_sha256": canonical_hash(content)})
    print(destination)


def locked_choices(out, code, suite="core"):
    lock_path = out / "lock.json"
    lock = read_json(lock_path)
    if not lock:
        raise ValueError("Freeze the complete development grid before opening holdout or external data.")
    lock_hash = lock.pop("lock_sha256")
    if canonical_hash(lock) != lock_hash or lock["run_id"] != code:
        raise ValueError("Protocol lock integrity check failed or implementation changed.")
    if lock.get("development_suite", "core") != suite:
        raise ValueError(f"The existing lock belongs to a different study suite than {suite}.")
    dev = valid_records(out, "dev", suite, code)
    if dev_digest(dev) != lock["development_records_sha256"]:
        raise ValueError("Development results changed after selection.")
    return lock["confirmation_variants"] if suite == PROTOTYPE_SEARCH else lock["choices"]


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run", "verify", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--phase", choices=CATEGORIES, required=True)
        sub.add_argument("--suite", choices=("core", "all", "locked", "prototype", PROTOTYPE_SEARCH, SEGMENT_SUITE),
                         default="core")
        sub.add_argument("--out", type=Path)
        if command == "run":
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            sub.add_argument("--batch-size", type=int, default=4)
            sub.add_argument("--cache", type=Path,
                             help="Feature cache folder shared across suites (default: <out>/_cache).")
            sub.add_argument("--category", action="append")
            sub.add_argument("--seed", action="append", type=int, choices=SEEDS)
            sub.add_argument("--variant", action="append",
                             help="Run named variants on dev; includes their FP32 and ladder references.")
            sub.add_argument("--budget-kib", action="append", type=int,
                             choices=[b // 1024 for b in PROTOTYPE_BUDGETS],
                             help="Run part of prototype-search dev; the lock requires all budgets.")
    lock = commands.add_parser("lock")
    lock.add_argument("--suite", choices=("core", "prototype", PROTOTYPE_SEARCH, SEGMENT_SUITE), default="core")
    lock.add_argument("--out", type=Path)
    return parser.parse_args()


def main():
    args = parse()
    code = implementation_digest()
    family = args.suite if args.suite in ("prototype", PROTOTYPE_SEARCH, SEGMENT_SUITE) else "core"
    if args.out is None:
        args.out = Path(f"results/bank-{family if family != 'core' else 'study'}")
    if args.command == "lock":
        create_lock(args.out, code, family)
        return
    phase = args.phase
    if phase == "dev" and args.suite == "locked":
        raise ValueError("The locked suite applies only to holdout and external.")
    manual_plan = args.command == "plan" and phase != "dev" and not (args.out / "lock.json").exists()
    if manual_plan and family == "core" and (phase in EVALUATION_PHASES or args.suite == "locked"):
        print(f"{phase}: {len(CATEGORIES[phase])} categories × {len(SEEDS)} seeds × "
              "1 full baseline plus up to 4 variants selected at lock time.")
        return
    if manual_plan and family == PROTOTYPE_SEARCH:
        print(f"{phase}: full FP32 references and up to three locked variants per budget. "
              "Run and lock development for exact IDs.")
        return
    choices = None if phase == "dev" or manual_plan else locked_choices(args.out, code, family)
    if args.command == "plan":
        matrix = variants(phase, args.suite, choices)
        print(f"{phase}: {len(CATEGORIES[phase])} categories × {len(SEEDS)} seeds × "
              f"{len(matrix)} variants = {len(expected(phase, args.suite, choices))} records")
        for variant in matrix:
            print(variant.name)
        return
    if args.command == "run":
        from .features import FeatureStore
        from .runner import run_category, runtime

        categories = args.category or CATEGORIES[phase]
        seeds = args.seed or SEEDS
        if set(categories) - set(CATEGORIES[phase]) or args.batch_size < 1:
            raise ValueError(f"Use {phase} categories from {CATEGORIES[phase]} and a positive batch size.")
        if args.budget_kib and (family != PROTOTYPE_SEARCH or phase != "dev"):
            raise ValueError("--budget-kib applies only to prototype-search development.")
        if args.variant and phase != "dev":
            raise ValueError("--variant applies only to development pilots.")
        matrix = variants(phase, args.suite, choices)
        if args.budget_kib:
            budgets = {kib * 1024 for kib in args.budget_kib}
            matrix = [v for v in matrix if v.budget is None or v.budget in budgets]
        if args.variant:
            selected = set(args.variant)
            if unknown := selected - {v.name for v in matrix}:
                raise ValueError(f"Unknown variants for {args.suite}: {sorted(unknown)}")
            models = {v.backbone for v in matrix if v.name in selected} | {"cnn"}
            selected.update(Variant(model, "full", "fp32").name for model in models)
            selected.update(v.name for v in ladder_refs([v for v in matrix if v.name in selected]))
            matrix = [v for v in matrix if v.name in selected]
        device, environment = runtime(args.device)
        environment["batch_size"] = args.batch_size
        if family != "core":
            from importlib.metadata import PackageNotFoundError, version

            try:
                environment["packages"]["faiss-cpu"] = version("faiss-cpu")
            except PackageNotFoundError as exc:
                raise RuntimeError("Install faiss-cpu==1.16.0 before running the prototype.") from exc
        cache = FeatureStore(args.cache or args.out / "_cache", device, args.batch_size, environment)
        for category in dict.fromkeys(categories):
            run_category(args.data.resolve(), args.out, phase, category,
                         tuple(dict.fromkeys(seeds)), matrix, code, cache, environment)
        return
    rows = valid_records(args.out, phase, args.suite, code, choices, verify_files=True)
    if args.command == "verify":
        print(f"Verified {len(rows)} {phase}/{args.suite} records, budgets and artifact digests.")
    else:
        from .report import report

        print(report(args.out, phase, records=rows))


if __name__ == "__main__":
    main()
