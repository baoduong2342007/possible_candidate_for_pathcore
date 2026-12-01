"""Run a byte-matched FAISS PQ baseline with the study encoder and PCA."""

import argparse
import importlib.util
from importlib.metadata import version
from pathlib import Path

import numpy as np

from study.__main__ import locked_choices
from study.bank import greedy_order
from study.features import FeatureStore, capture_samples, fuse
from study.protocol import PROTOTYPE_BUDGETS, SEEDS
from study.prototype import MAX_POOL, Projection
from study.runner import runtime
from study.trace import implementation_digest, read_json, write_json

from .workspace import load_stage, provenance, save_score, upstream

SUBSPACES = 8


def author_quantizer():
    path = upstream("moviad") / "src/moviad/models/patchcore/product_quantizer.py"
    spec = importlib.util.spec_from_file_location("moviad_product_quantizer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ProductQuantizer


def save_pq(pool, path, budget, seed):
    import faiss

    # The author codec supports 4–8 bits. Pick a feasible codebook before looking at scores.
    for bits in range(8, 3, -1):
        index = faiss.IndexPQ(pool.shape[1], SUBSPACES, bits)
        overhead = faiss.serialize_index(index).size
        count = min(len(pool), (budget - overhead) // index.code_size)
        if count >= 4 * (1 << bits):
            break
    else:
        raise ValueError(f"Cannot fit a trainable PQ index in {budget} bytes with {len(pool)} source patches")
    selected = np.ascontiguousarray(pool[greedy_order(pool, count, seed)])
    index.pq.cp.seed = seed
    index.pq.cp.min_points_per_centroid = 4
    index.train(selected)
    index.add(selected)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    if path.stat().st_size > budget:
        raise ValueError(f"Serialized PQ index exceeded {budget} bytes")
    return bits


def scorer(codec_type, path):
    codec = codec_type(subspaces=SUBSPACES)
    codec.load(str(path))
    index = codec.quantizer

    def score(data):
        if not len(data):
            return np.empty(0, dtype=np.float32)
        distances = []
        for start in range(0, len(data), 32):
            query = np.ascontiguousarray(data[start:start + 32], dtype=np.float32)
            squared, _ = index.search(query, 1)
            distances.append(np.sqrt(np.maximum(squared[:, 0], 0)))
        return np.concatenate(distances)

    return score


def export(args):
    stage = load_stage(args.stage)
    config = stage["config"]
    study = args.study_out.resolve()
    phase, suite = config["phase"], config["suite"]
    locked_choices(study, implementation_digest(), suite)
    lock = read_json(study / "lock.json")
    if lock["lock_sha256"] != config["study_lock_sha256"]:
        raise ValueError("Stage belongs to a different lock")
    budget = args.budget_kib * 1024
    candidate = lock["choices"].get(str(budget))
    if not candidate:
        raise ValueError("No candidate was locked at this budget")
    _, environment = runtime(args.device)
    device = environment["device"]
    environment["batch_size"] = args.batch_size
    environment["packages"]["faiss-cpu"] = version("faiss-cpu")
    root = Path(config["data"])
    features = FeatureStore(study / "_cache", device, args.batch_size, environment)
    codec_type = author_quantizer()
    from study.data import Sample, digest

    categories = args.category or tuple(stage["entries"])
    if set(categories) - set(stage["entries"]) or len(set(categories)) != len(categories):
        raise ValueError("Categories must be distinct and present in the stage")
    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive")
    for category in categories:
        build = stage["entries"][category]["build"]
        entries = stage["entries"][category]
        cached = {}

        def load_features(backbone, records, split):
            key = (backbone, split)
            if key not in cached:
                if backbone == "fusion":
                    values = fuse(load_features("cnn", records, split), load_features("vit", records, split))
                else:
                    samples = [Sample(root / row["id"], row["id"]) for row in records]
                    source = capture_samples(samples)
                    if any(checksum != row["sha256"] for (_, checksum), row in zip(source, records, strict=True)):
                        raise ValueError(f"{category}: source data changed after preparing the stage")
                    values = features.get(backbone, samples, source, split)
                cached[key] = values
            return cached[key]

        for seed in args.seed or SEEDS:
            result = read_json(study / phase / category / str(seed) / (candidate + ".json"))
            if not result or result["run_id"] != lock["run_id"]:
                raise ValueError(f"Run the locked study first for {category}, seed {seed}")
            if result["environment"] != environment:
                raise ValueError(f"{category}/{seed}: use the same device and batch size as the locked study")
            backbone = result["backbone"]
            train = load_features(backbone, build, "build")
            output = args.out.resolve() / str(seed)
            directory = args.work.resolve() / str(seed) / category
            receipt = {"lock": lock["lock_sha256"], "budget": budget, "model": candidate,
                       "stage_sha256": stage["manifest_sha256"], "environment": environment, "seed": seed}
            current = read_json(directory / "run.json")
            if current and current != receipt:
                raise ValueError(f"Use another PQ work directory: {directory}")
            write_json(directory / "run.json", receipt)

            pca_file = study / result["pca_file"] if result.get("pca_file") else None
            if pca_file and digest(pca_file) != result["pca_sha256"]:
                raise ValueError(f"Study PCA changed after the run: {pca_file}")
            projection = Projection.load(pca_file) if pca_file else None
            x = train.reshape(-1, train.shape[-1])
            order = np.random.default_rng(seed).permutation(len(x))[:MAX_POOL]
            pool = projection.transform(x[order]) if projection else x[order]
            target = directory / "pq-index.faiss"
            bits = save_pq(pool, target, budget - (pca_file.stat().st_size if pca_file else 0), seed)
            search = scorer(codec_type, target)
            for split in ("calibration", "test"):
                scores = load_features(backbone, entries[split], split)
                for row, feature in zip(entries[split], scores, strict=True):
                    vectors = feature.reshape(-1, feature.shape[-1])
                    if projection:
                        vectors = projection.transform(vectors)
                    save_score(output, row, search(vectors).reshape(feature.shape[:2]))
            artifacts = [target] + ([pca_file] if pca_file else [])
            provenance(output, "moviad", stage, [category], True, {category: artifacts},
                       seed=seed, budget=budget, candidate=candidate, lock_sha256=lock["lock_sha256"],
                       phase=phase, suite=suite, stage_sha256=stage["manifest_sha256"])
            print(f"{category}/{seed}: {bits} bits, {target.stat().st_size:,} index bytes", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", type=Path, required=True)
    cli.add_argument("--study-out", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--budget-kib", type=int, choices=[v // 1024 for v in PROTOTYPE_BUDGETS], required=True)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--category", action="append")
    cli.add_argument("--seed", type=int, choices=SEEDS, action="append")
    export(cli.parse_args())


if __name__ == "__main__":
    main()
