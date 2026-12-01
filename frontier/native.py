"""Export continuous maps from pinned SuperADD, RoBiS and ISVL++ code."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from study.data import digest
from study.protocol import SEEDS
from study.trace import canonical_hash, read_json, write_json

from .patch_upstream import patch_model
from .workspace import git, link_or_copy, load_stage, provenance, save_score, upstream

WINDOW = 1024
ROBIS_STEP = int(WINDOW * .90)
ISVL_CHECKPOINT = "INP-Former-Multi-Class_dataset=Mvtec_ad_2_Encoder=dinov3_vith16plus_Resize=512_INP_num=6_Seg=512"


def inference_rows(stage, category):
    return (*stage["entries"][category]["calibration"], *stage["entries"][category]["test"])


def run_superadd(repo, args, stage, categories):
    import torch
    from torchvision.transforms.functional import to_tensor

    sys.path[:0] = [str(repo / "tracks/industrial/src"), str(repo / "utils")]
    dino = args.dino_source or upstream("isvlpp") / "dinov3"
    if not (dino / "hubconf.py").is_file() or args.weights is None or not args.weights.is_file():
        raise ValueError("SuperADD needs --weights and a local DINOv3 source with hubconf.py.")
    os.environ["FRONTIER_DINOV3_SOURCE"] = str(dino)
    from industrial import model as author

    author.get_weights_path = lambda _: args.weights
    config = read_json(repo / "config.json")
    options = {key: config[key] for key in (
        "backbone", "layers", "threshold_fraction", "patch_size", "patch_overlap",
        "max_database_size", "subsampling_iterations", "threshold_percentile",
        "threshold_factor", "evaluation_downscale", "closing_radius", "closing_angles",
        "closing_lower_threshold", "binary_erosion", "brightness_augmentation",
    )}
    options.update(resize_factor=options["patch_size"] / WINDOW, device="cuda")
    root = args.checkpoints or (args.work / "models")
    root.mkdir(parents=True, exist_ok=True)

    def load_image(row):
        with Image.open(args.stage / row["alias"]) as opened:
            tensor = to_tensor(opened.convert("RGB"))
        height, width = row["shape"]
        pad = (0, max(0, WINDOW - width), 0, max(0, WINDOW - height))
        return torch.nn.functional.pad(tensor, pad, mode="replicate") if any(pad) else tensor

    artifacts = {}
    for category in categories:
        base = root / category
        paths = [base.with_suffix(".json"), base.with_suffix(".npz")]
        if args.checkpoints or all(p.is_file() for p in paths):
            if not all(p.is_file() for p in paths):
                raise FileNotFoundError(f"Missing SuperADD bank and settings for {category}: {paths}")
            model = author.SuperADD.from_disk(base)
        else:
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            model = author.SuperADD(**options)
            model.train([load_image(r) for r in stage["entries"][category]["build"]], score_only=True)
            model.to_disk(base)
        artifacts[category] = paths
        for row in inference_rows(stage, category):
            image = load_image(row)
            scores, _ = model.predict(image, score_only=True)
            if list(image.shape[-2:]) != row["shape"]:
                height, width = row["shape"]
                scores = np.asarray(
                    Image.fromarray(scores.astype(np.float32)).resize(
                        (image.shape[-1], image.shape[-2]), Image.Resampling.BILINEAR,
                    )
                )[:height, :width]
            save_score(args.out, row, scores)
        del model
    return artifacts


def robis_merge(row, tiles):
    import tifffile

    height, width = row["shape"]
    values = np.zeros((height, width), np.float32)
    counts = np.zeros((height, width), np.uint16)
    for tile in sorted(tiles):
        grid = tile.stem.rsplit("_", 1)[-1]
        if len(grid) != 2 or not grid.isdigit():
            raise ValueError(f"Unexpected RoBiS tile filename: {tile}")
        y, x = (int(index) * ROBIS_STEP for index in grid)
        tile_values = tifffile.imread(tile).astype(np.float32)
        upscaled = np.asarray(Image.fromarray(tile_values).resize((WINDOW, WINDOW), Image.Resampling.BILINEAR))
        h, w = min(WINDOW, height - y), min(WINDOW, width - x)
        values[y:y + h, x:x + w] += upscaled[:h, :w]
        counts[y:y + h, x:x + w] += 1
    if not counts.all():
        raise ValueError(f"RoBiS tiles do not cover {row['id']}")
    return values / counts


def run_robis(repo, args, stage, categories):
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from models.modules._swin_cropping import _crop
    from models.robis import RoBiS

    crops = args.work / "crops"
    tile_maps = args.work / "tile-scores"
    checkpoints = args.checkpoints or (args.work / "models")
    artifacts = {}
    for category in categories:
        if not (crops / category).is_dir():
            crops.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.work, prefix="robis-crop-") as temporary:
                _crop(str(args.stage / "images"), [category], temporary, WINDOW, .10)
                (Path(temporary) / category).replace(crops / category)
        if not args.checkpoints and len(list((crops / category / "train/good").glob("*.png"))) < args.batch_size:
            raise ValueError(f"{category}: RoBiS needs at least one complete training batch of tiles")
        checkpoint = checkpoints / category / "model.pth"
        cfg = {
            "device": args.gpu,
            "dataset": {
                "dataset_name": "MVTec-AD-2", "original_data_path": str(args.stage / "images"),
                "data_path": str(crops), "mvtecad2_class_list": [category], "test_type": "test_private",
            },
            "model": {"encoder": "dinov2reg_vit_base_14", "input_size": 518,
                      "crop_size": 518, "INP_num": 6},
            "training": {"total_epochs": 200, "batch_size": args.batch_size, "train_state": not args.checkpoints},
            "testing": {"test_state": True},
            "save": {"save_dir": str(checkpoints), "amap_savedir": str(tile_maps)},
        }
        model = RoBiS(cfg, seed=args.seed or 1)
        if args.checkpoints and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not args.checkpoints:
            model.train()
        model.test()
        predictions = tile_maps / category / "test_private"
        for row in inference_rows(stage, category):
            stem = Path(row["alias"]).stem
            save_score(args.out, row, robis_merge(row, predictions.glob(f"{stem}_*.tiff")))
        artifacts[category] = [checkpoint]
    return artifacts


def run_isvlpp(repo, args, stage, categories):
    if stage["config"]["phase"] != "external" or not args.checkpoints:
        raise ValueError("ISVL++ requires the published AD2 checkpoints and the external stage.")
    if args.weights is None or not args.weights.is_file():
        raise ValueError("ISVL++ needs --weights with the authors' DINOv3 ViT-H+ checkpoint.")
    artifacts = {category: [args.checkpoints / f"model_{category}.pth"] for category in categories}
    checkpoints = args.work / "checkpoints"
    for paths in artifacts.values():
        for source in paths:
            link_or_copy(source, checkpoints / ISVL_CHECKPOINT / source.name)
    crops = args.work / "crops"
    subprocess.run([sys.executable, str(repo / "split_crop.py"),
                    "--data_path", str(args.stage / "images"), "--save_path", str(crops),
                    "--class_name", *categories], check=True, cwd=args.work)
    subprocess.run([
        sys.executable, str(repo / "isvl_train_and_test++.py"),
        "--phase", "test", "--item_list", *categories,
        "--data_path", str(crops), "--save_dir", str(checkpoints),
        "--dinov3_repo", str(args.dino_source or (repo / "dinov3")),
        "--dinov3_weights", str(args.weights), "--batch_size", str(args.batch_size),
        "--eval_num_workers", "0", "--train_num_workers", "0",
    ], check=True, cwd=args.work)
    prediction_root = args.work / "results/anomaly_images"
    for category in categories:
        for row in inference_rows(stage, category):
            name = Path(row["alias"]).stem
            prediction = prediction_root / category / "test_private" / (name + ".npy")
            save_score(args.out, row, np.load(prediction, allow_pickle=False))
    return artifacts


def run_patchcore(repo, args, stage, categories):
    import torch
    from torchvision import transforms
    from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

    sys.path.insert(0, str(repo / "src"))
    import patchcore.common
    import patchcore.patchcore
    import patchcore.sampler

    size = args.patchcore_size
    pct = args.patchcore_pct
    if size < 32 or not 0 < pct <= 1:
        raise ValueError("--patchcore-size must be >= 32 and --patchcore-pct in (0, 1].")
    device = torch.device(
        "cpu" if str(args.gpu).lower() == "cpu" or not torch.cuda.is_available()
        else f"cuda:{args.gpu}"
    )
    transform = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def load_batches(rows):
        batches = []
        for start in range(0, len(rows), args.batch_size):
            tensors = []
            for row in rows[start:start + args.batch_size]:
                with Image.open(args.stage / row["alias"]) as opened:
                    tensors.append(transform(opened.convert("RGB")))
            batches.append(torch.stack(tensors))
        return batches

    root = args.checkpoints or (args.work / "models")
    artifacts = {}
    for category in categories:
        model_dir = root / category
        index_file = model_dir / "nnscorer_search_index.faiss"
        params_file = model_dir / "patchcore_params.pkl"
        nn_method = patchcore.common.FaissNN(False, 4)
        model = patchcore.patchcore.PatchCore(device)
        if args.checkpoints or (index_file.is_file() and params_file.is_file()):
            if not (index_file.is_file() and params_file.is_file()):
                raise FileNotFoundError(f"Missing PatchCore artifacts in {model_dir}")
            model.load_from_path(str(model_dir), device=device, nn_method=nn_method)
            if tuple(model.input_shape) != (3, size, size):
                raise ValueError(f"{category}: --patchcore-size does not match the loaded model")
        else:
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
            backbone.name = "wideresnet50"
            backbone.seed = args.seed
            sampler = (
                patchcore.sampler.IdentitySampler() if pct == 1.0
                else patchcore.sampler.ApproximateGreedyCoresetSampler(pct, device)
            )
            model.load(
                backbone=backbone,
                layers_to_extract_from=["layer2", "layer3"],
                device=device,
                input_shape=(3, size, size),
                pretrain_embed_dimension=1024,
                target_embed_dimension=1024,
                patchsize=3,
                anomaly_score_num_nn=1,
                featuresampler=sampler,
                nn_method=nn_method,
            )
            model.fit(load_batches(stage["entries"][category]["build"]))
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save_to_path(str(model_dir))
        artifacts[category] = [index_file, params_file]
        rows = inference_rows(stage, category)
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start:start + args.batch_size]
            tensors = []
            for r in batch_rows:
                with Image.open(args.stage / r["alias"]) as opened:
                    tensors.append(transform(opened.convert("RGB")))
            _, maps = model._predict(torch.stack(tensors))
            for row, score_map in zip(batch_rows, maps, strict=True):
                save_score(args.out, row, score_map)
        del model
    return artifacts


NATIVE = {"superadd": run_superadd, "robis": run_robis, "isvlpp": run_isvlpp, "patchcore": run_patchcore}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=NATIVE)
    cli.add_argument("--stage", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--checkpoints", type=Path)
    cli.add_argument("--dino-source", type=Path)
    cli.add_argument("--weights", type=Path, help="DINOv3 weights for SuperADD or ISVL++")
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--category", action="append")
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--gpu", default="0", help="CUDA device index (or cpu for patchcore)")
    cli.add_argument("--patchcore-size", type=int, default=224, help="Input size for official PatchCore")
    cli.add_argument("--patchcore-pct", type=float, default=0.1, help="Coreset fraction in (0, 1]")
    args = cli.parse_args()
    if bool(args.checkpoints) == bool(args.seed):
        cli.error("Supply either fixed --checkpoints or a rebuild --seed.")
    if args.model == "isvlpp" and not args.checkpoints:
        cli.error("ISVL++ uses the authors' fixed checkpoints.")
    for key in ("stage", "work", "out", "checkpoints", "dino_source", "weights"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.resolve())
    stage = load_stage(args.stage)
    if args.checkpoints and args.model != "patchcore" and stage["config"]["phase"] != "external":
        cli.error("Published checkpoints are for AD2. Rebuild SuperADD or RoBiS for other phases.")
    if args.batch_size <= 0:
        cli.error("Batch size must be positive.")
    categories = args.category or tuple(stage["entries"])
    if set(categories) - set(stage["entries"]) or len(categories) != len(set(categories)):
        cli.error("Categories must be distinct and present in the stage.")
    repo = patch_model(args.model)
    # Keep intermediate maps/checkpoints paired to the exact model and stage on restart.
    settings = {"model": args.model, "seed": args.seed, "checkpoint_dir": str(args.checkpoints),
                "weights": str(args.weights), "phase": stage["config"]["phase"],
                "batch_size": args.batch_size, "gpu": str(args.gpu), "suite": stage["config"]["suite"],
                "lock_sha256": stage["config"]["study_lock_sha256"],
                "stage_sha256": stage["manifest_sha256"],
                "weights_sha256": digest(args.weights) if args.weights else None,
                "upstream_patch_sha256": canonical_hash(git(repo, "diff", "HEAD", "--binary")),
                "dino_source": str(args.dino_source), "stage": str(args.stage)}
    if args.model == "patchcore":
        settings.update(patchcore_size=args.patchcore_size, patchcore_pct=args.patchcore_pct)
    args.work.mkdir(parents=True, exist_ok=True)
    state_paths = (args.work / "run.json", args.out / "run.json")
    for path in state_paths:
        existing = read_json(path)
        if (existing and existing != settings) or (
            not existing and path.parent.is_dir() and any(path.parent.iterdir())
        ):
            raise ValueError(f"Use an empty directory for a new run or different settings: {path.parent}")
    for path in state_paths:
        write_json(path, settings)
    artifacts = NATIVE[args.model](repo, args, stage, categories)
    provenance(args.out, args.model, stage, categories, not args.checkpoints,
               artifacts, **{key: value for key, value in settings.items() if key not in ("model", "stage")})
    print(args.out)


if __name__ == "__main__":
    main()
