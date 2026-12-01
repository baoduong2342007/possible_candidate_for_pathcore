"""Pin source repos and stage only authorized images for external models."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from study.__main__ import locked_choices
from study.data import digest, image_shape, normal_splits, test_split
from study.protocol import CATEGORIES, EVALUATION_PHASES, PROTOTYPE_SEARCH, SEGMENT_SUITE
from study.trace import canonical_hash, implementation_digest, read_json, write_json

HOME = Path(__file__).resolve().parent
SOURCES = read_json(HOME / "sources.json")


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, text=True, capture_output=True,
    ).stdout.strip()


def upstream(name):
    repo = HOME / "upstream" / name
    url, commit = SOURCES[name]
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        git(repo, "init")
        git(repo, "remote", "add", "origin", url)
        git(repo, "fetch", "--depth=1", "origin", commit)
        git(repo, "checkout", "--detach", "FETCH_HEAD")
    if git(repo, "rev-parse", "HEAD") != commit:
        raise ValueError(f"{repo}: expected pinned commit {commit}")
    return repo


def link_or_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if source.stat().st_size != destination.stat().st_size or digest(source) != digest(destination):
            raise ValueError(f"Existing file differs: {destination}")
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def prepare(data, stage, study, phase, suite, categories):
    locked_choices(study, implementation_digest(), suite)
    lock = read_json(study / "lock.json")
    data, stage = data.resolve(), stage.resolve()
    config = {"phase": phase, "suite": suite, "data": str(data), "categories": list(categories),
              "study_lock_sha256": lock["lock_sha256"]}
    manifest = stage / "manifest.json"
    previous = read_json(manifest)
    if previous and previous["config"] != config:
        raise ValueError(f"Use a new stage directory for a different study or subset: {stage}")
    if previous:
        load_stage(stage)

    entries = {}
    for category in categories:
        normal, signatures = normal_splits(data, category, phase)
        test = test_split(data, category, phase)
        if any(digest(s.path) in signatures for s in test):
            raise ValueError(f"{category}: test duplicates a normal-role image")
        roles = {"build": normal["build"], "calibration": normal["calibration"], "test": test}
        entries[category] = {}
        for role, items in roles.items():
            records = []
            previous_rows = previous["entries"][category][role] if previous else None
            if previous_rows is not None and len(previous_rows) != len(items):
                raise ValueError(f"Stage source list changed. Use a new --stage directory: {stage}")
            for i, sample in enumerate(items):
                # Keep inference files unlabelled. The AD2 loader alias contains both inference roles.
                alias = "1" if role == "calibration" else "2"
                folder = "train/good" if role == "build" else "test_private"
                stem = f"{i:07d}" if role == "build" else f"{alias}{i:07d}"
                rel = Path("images") / category / folder / f"{stem}.png"
                target = stage / rel
                record = {"id": sample.image_id, "alias": rel.as_posix(),
                          "shape": list(image_shape(sample)), "sha256": digest(sample.path)}
                if previous_rows is not None:
                    old = previous_rows[i]
                    if any(old.get(key) != value for key, value in record.items()):
                        raise ValueError(f"Stage source changed. Use a new --stage directory: {sample.path}")
                    records.append(old)
                    continue
                if sample.path.suffix.lower() == ".png":
                    link_or_copy(sample.path, target)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix(".tmp.png")
                    with Image.open(sample.path) as image:
                        image.convert("RGB").save(temporary)
                    temporary.replace(target)
                records.append({**record, "staged_sha256": digest(target)})
            entries[category][role] = records
        (stage / "images" / category / "test_private_mixed").mkdir(parents=True, exist_ok=True)
    content = {"config": config, "entries": entries}
    write_json(manifest, {**content, "manifest_sha256": canonical_hash(content)})
    return stage


def load_stage(stage):
    data = read_json(stage / "manifest.json")
    if not data:
        raise ValueError(f"Run the frontier prepare step first: {stage}")
    if data.get("manifest_sha256") != canonical_hash({"config": data["config"], "entries": data["entries"]}):
        raise ValueError(f"Stage manifest changed or uses the old format. Prepare a new stage: {stage}")
    for roles in data["entries"].values():
        for rows in roles.values():
            for row in rows:
                path = stage / row["alias"]
                if not path.is_file() or digest(path) != row["staged_sha256"]:
                    raise ValueError(f"Staged image missing or changed: {path}")
    return data


def save_score(out, row, scores):
    values = np.asarray(scores, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError(f"Invalid continuous map for {row['id']}")
    height, width = row["shape"]
    if values.shape != (height, width):
        values = np.asarray(
            Image.fromarray(values).resize((width, height), Image.Resampling.BILINEAR))
    path = (out / row["id"]).with_suffix(".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, values, allow_pickle=False)
    temporary.replace(path)


def provenance(out, model, stage, categories, fit_known, artifacts, **settings):
    declared = read_json(out / "provenance.json") or {}
    receipt = {"version": 2, "model": model, "source_revision": SOURCES[model][1],
               "settings": settings, "categories": {}}
    if declared:
        if any(declared.get(key) != receipt[key] for key in ("version", "model", "settings", "source_revision")):
            raise ValueError(f"Use a new export directory for another model configuration: {out}")
        receipt["categories"].update(declared["categories"])
    for category in categories:
        roles = stage["entries"][category]
        inputs = {role: [(entry["id"], entry["sha256"]) for entry in entries]
                  for role, entries in roles.items()}
        row = {
            "inputs_sha256": canonical_hash(inputs),
            "map_sha256": {
                entry["id"]: digest((out / entry["id"]).with_suffix(".npy"))
                for role in ("calibration", "test") for entry in roles[role]
            },
        }
        if fit_known:
            row["fit_ids"] = [image_id for image_id, _ in inputs["build"]]
        if artifacts[category]:
            files = {}
            for source in artifacts[category]:
                target = out / "artifacts" / category / source.name
                link_or_copy(source, target)
                files[target.relative_to(out).as_posix()] = digest(target)
            row["artifact_files"] = files
        receipt["categories"][category] = row
    write_json(out / "provenance.json", receipt)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("models", nargs="*", metavar="MODEL")
    stage = sub.add_parser("prepare")
    stage.add_argument("--data", type=Path, required=True)
    stage.add_argument("--stage", type=Path, required=True)
    stage.add_argument("--study-out", type=Path, required=True)
    stage.add_argument("--phase", choices=("holdout", *EVALUATION_PHASES), required=True)
    stage.add_argument("--suite", choices=("prototype", PROTOTYPE_SEARCH, SEGMENT_SUITE), default=PROTOTYPE_SEARCH)
    stage.add_argument("--category", action="append")
    args = cli.parse_args()
    if args.command == "fetch":
        requested = args.models or list(SOURCES)
        if set(requested) - set(SOURCES):
            cli.error("Models must be drawn from " + ", ".join(SOURCES))
        from .patch_upstream import patch_model

        for model in requested:
            print(model, patch_model(model))
    else:
        categories = args.category or CATEGORIES[args.phase]
        if set(categories) - set(CATEGORIES[args.phase]) or len(categories) != len(set(categories)):
            cli.error("Categories must be distinct and belong to the selected phase.")
        print(prepare(args.data, args.stage, args.study_out, args.phase, args.suite, categories))


if __name__ == "__main__":
    main()
