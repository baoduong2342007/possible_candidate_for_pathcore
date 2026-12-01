"""Command-line entry points to plan, run, freeze, verify, and report."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .data import digest
from .protocol import (
    BUDGETS, CATEGORIES, MAX_TEST_FPR, MIN_GROUPS, SEEDS, VERSION, candidates, variants,
)
from .trace import canonical_hash, implementation_digest, read_json, write_json


def expected(phase, suite, choices=None):
    return {(category, seed, variant.name): variant
            for category in CATEGORIES[phase] for seed in SEEDS
            for variant in variants(phase, suite, choices)}


def valid_records(out, phase, suite, code, choices=None, verify_files=False):
    rows = {}
    seen_sources = defaultdict(set)
    seen_artifacts = {}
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
        if row["bank_bytes"] <= 0 or (variant.budget and row["bank_bytes"] > variant.budget):
            raise ValueError(f"Bank exceeds budget: {path}")
        seen_sources[cat].add((row["normal_digest"], row["dataset_digest"]))
        if verify_files:
            normal = read_json(folder / f"{name}.normal.json")
            bank = out / row.get("bank_file", str((folder / f"{name}.bank").relative_to(out)))
            maps = folder / f"{name}.maps.npz"
            if not normal or not maps.is_file() or not bank.is_file():
                raise ValueError(f"Missing artifact for {path}")
            if bank not in seen_artifacts:
                seen_artifacts[bank] = (bank.stat().st_size, digest(bank))
            if seen_artifacts[bank] != (row["bank_bytes"], row["bank_sha256"]):
                raise ValueError(f"Bank size or digest mismatch: {bank}")
            if any(normal[field] != row[field] for field in
                   ("run_id", "variant", "seed", "threshold", "bank_sha256", "bank_bytes", "normal_digest")):
                raise ValueError(f"Calibration record mismatch: {path}")
            if canonical_hash(normal["normal_sources"]) != row["normal_digest"]:
                raise ValueError(f"Calibration source list changed: {path}")
            if canonical_hash(row["test_sources"]) != row["dataset_digest"]:
                raise ValueError(f"Test source list changed: {path}")
            if digest(maps) != row["maps_sha256"]:
                raise ValueError(f"Score grid archive changed: {maps}")
        rows[key] = row
    if missing:
        raise ValueError(f"{phase}/{suite}: {len(missing)} missing records. First: {missing[:3]}")
    if any(len(pair) != 1 for pair in seen_sources.values()):
        raise ValueError(f"{phase}: variants within a product used different input data")
    return rows


def dev_digest(dev):
    return canonical_hash([dev[key] for key in sorted(dev)])


def create_lock(out, code):
    destination = out / "lock.json"
    if destination.exists():
        raise ValueError(f"{destination} already exists. Keep it and use a new output for a new protocol.")
    rows = valid_records(out, "dev", "core", code, verify_files=True)
    choices = {}
    rankings = {}
    for budget in BUDGETS:
        ranking = []
        for v in (v for v in candidates() if v.budget == budget):
            small, fpr, used = [], [], []
            missing_fpr = False
            for group in CATEGORIES["dev"]:
                metrics = [rows[group, seed, v.name]["metrics"] for seed in SEEDS]
                if all(m["small_pro"] is not None for m in metrics):
                    small.append(fmean(m["small_pro"] for m in metrics))
                    used.append(group)
                if all(m["normal_fpr"] is not None for m in metrics):
                    fpr.append(fmean(m["normal_fpr"] for m in metrics))
                else:
                    missing_fpr = True
            score = fmean(small) if small else None
            rate = fmean(fpr) if fpr else None
            eligible = len(used) >= MIN_GROUPS and not missing_fpr and rate <= MAX_TEST_FPR
            ranking.append({"variant": v.name, "small_pro": score, "normal_fpr": rate,
                            "small_groups": used, "eligible": eligible})
        ranking.sort(key=lambda row: (
            not row["eligible"],
            -(row["small_pro"] if row["small_pro"] is not None else -1),
            row["normal_fpr"] if row["normal_fpr"] is not None else 1,
            row["variant"],
        ))
        rankings[str(budget)] = ranking
        choices[str(budget)] = ranking[0]["variant"] if ranking[0]["eligible"] else None
    content = {
        "version": VERSION, "run_id": code, "choices": choices,
        "categories": {k: list(v) for k, v in CATEGORIES.items()},
        "seeds": list(SEEDS), "budgets": list(BUDGETS),
        "development_records_sha256": dev_digest(rows),
        "rule": "Eligible: >=5 development groups with small defects and macro normal FPR <=.02. "
                "Select highest development macro small-PRO, then lowest normal FPR, then variant ID.",
        "rankings": rankings,
    }
    write_json(destination, {**content, "lock_sha256": canonical_hash(content)})
    print(destination)


def locked_choices(out, code):
    lock_path = out / "lock.json"
    lock = read_json(lock_path)
    if not lock:
        raise ValueError("Freeze the complete development grid before opening holdout or external data.")
    lock_hash = lock.pop("lock_sha256")
    if canonical_hash(lock) != lock_hash or lock["run_id"] != code:
        raise ValueError("Protocol lock integrity check failed or implementation changed.")
    dev = valid_records(out, "dev", "core", code)
    if dev_digest(dev) != lock["development_records_sha256"]:
        raise ValueError("Development results changed after selection.")
    return lock["choices"]


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run", "verify", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--phase", choices=CATEGORIES, required=True)
        sub.add_argument("--suite", choices=("core", "all", "locked"), default="core")
        sub.add_argument("--out", type=Path, default=Path("results/bank-study"))
        if command == "run":
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            sub.add_argument("--batch-size", type=int, default=4)
            sub.add_argument("--category", action="append")
            sub.add_argument("--seed", action="append", type=int, choices=SEEDS)
    lock = commands.add_parser("lock")
    lock.add_argument("--out", type=Path, default=Path("results/bank-study"))
    return parser.parse_args()


def main():
    args = parse()
    code = implementation_digest()
    if args.command == "lock":
        create_lock(args.out, code)
        return
    phase = args.phase
    if phase == "dev" and args.suite == "locked":
        raise ValueError("The locked suite applies only to holdout and external.")
    manual_plan = args.command == "plan" and phase != "dev" and not (args.out / "lock.json").exists()
    if manual_plan and (phase == "external" or args.suite == "locked"):
        print(f"{phase}: {len(CATEGORIES[phase])} categories × {len(SEEDS)} seeds × "
              "1 full baseline plus up to 4 variants selected at lock time.")
        return
    choices = None if phase == "dev" or manual_plan else locked_choices(args.out, code)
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
        device, environment = runtime(args.device)
        environment["batch_size"] = args.batch_size
        cache = FeatureStore(args.out / "_cache", device, args.batch_size, environment)
        matrix = variants(phase, args.suite, choices)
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
