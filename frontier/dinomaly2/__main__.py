"""Fit Dinomaly2-B on staged VisA normal images and export continuous maps."""

import argparse
from functools import partial
from importlib.metadata import version
import math
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image

from study.data import digest
from study.protocol import SEEDS
from study.runner import runtime
from study.trace import read_json, write_json

from frontier import workspace

MODEL = "dinomaly2"
UPSTREAM = "https://github.com/guojiajeremy/Dinomaly2.git"
REVISION = "d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17"
WEIGHTS_SHA256 = "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71"
INPUT_SIDE = 392
AUTHOR_STEPS = 40_000
AUTHOR_BATCH_SIZE = 16
AUTHOR_VISA_TRAIN_COUNT = 8_659


def load_encoder(weights):
    import torch
    from dinov2.models.vision_transformer import vit_base

    encoder = vit_base(
        patch_size=14, img_size=518, block_chunks=0, init_values=1e-8,
        num_register_tokens=4, interpolate_antialias=False, interpolate_offset=0.1,
    )
    encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return encoder.eval().requires_grad_(False)


def make_model(encoder):
    from torch import nn
    from models.uad import Dinomaly
    from models.vision_transformer import Block, LinearAttention2

    dim = encoder.embed_dim
    bottleneck = nn.ModuleList([
        nn.Sequential(nn.Linear(dim, 256), nn.Dropout(0.4)),
        nn.Sequential(nn.Linear(256, 4 * dim), nn.GELU(), nn.Dropout(0.4),
                      nn.Linear(4 * dim, dim), nn.Dropout(0.4)),
    ])
    decoder = nn.ModuleList([
        Block(dim=dim, num_heads=12, mlp_ratio=4, qkv_bias=True,
              norm_layer=partial(nn.LayerNorm, eps=1e-8),
              attn=partial(LinearAttention2, eps=1e-8))
        for _ in range(8)
    ])
    groups = [list(range(4)), list(range(4, 8))]
    model = Dinomaly(encoder=encoder, bottleneck=bottleneck, decoder=decoder,
                     target_layers=list(range(2, 10)), fuse_layer_encoder=groups,
                     fuse_layer_decoder=groups, context_aware_recenter=True)
    model.init_weights()
    return model


def prepare_image_transform():
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((INPUT_SIDE, INPUT_SIDE), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])


class StagedImages:
    def __init__(self, stage_dir, rows, transform):
        self.stage_dir = stage_dir
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.stage_dir / self.rows[index]["alias"]) as image:
            return self.transform(image.convert("RGB"))


def training_steps(image_count, batch_size):
    """Match the author protocol's approximate sample exposures per train image."""
    return math.ceil(AUTHOR_STEPS * AUTHOR_BATCH_SIZE * image_count / (AUTHOR_VISA_TRAIN_COUNT * batch_size))


def fit(model, build, batch_size, device, seed, steps):
    import torch
    from optimizers import StableAdamW
    from utils import WarmupCosineScheduler, global_cosine_hm_percent

    loader = torch.utils.data.DataLoader(build, batch_size=batch_size, shuffle=True, drop_last=True,
                                         generator=torch.Generator().manual_seed(seed))
    optimizer = StableAdamW([
        {"params": model.bottleneck[0].parameters(), "lr": 2e-4},
        {"params": model.bottleneck[1].parameters()},
        {"params": model.decoder.parameters()},
    ], lr=2e-3, betas=(.9, .999), weight_decay=1e-4, amsgrad=False, eps=1e-10)
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=min(100, steps - 1),
                                      total_epochs=steps, final_ratio=.1)
    trainable = tuple(model.bottleneck.parameters()) + tuple(model.decoder.parameters())
    model.train()
    model.encoder.eval()
    step = 0
    while step < steps:
        for image in loader:
            en, de = model(image.to(device))
            loss = global_cosine_hm_percent(en, de, p=min(.9 * step / 1000, .9), factor=.1)
            if not loss.isfinite().item():
                raise RuntimeError(f"Dinomaly2-B training loss became nonfinite at step {step + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=.1)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 500 == 0 or step == steps:
                print(f"  {step}/{steps} updates, loss {loss.item():.5f}", flush=True)
            if step == steps:
                break


def export_maps(model, stage_dir, rows, transform, batch_size, device, out):
    import torch
    from utils import cal_anomaly_maps, get_gaussian_kernel

    loader = torch.utils.data.DataLoader(StagedImages(stage_dir, rows, transform), batch_size=batch_size)
    gaussian = get_gaussian_kernel(kernel_size=5, sigma=4).to(device).eval()
    model.eval()
    offset = 0
    with torch.inference_mode():
        for images in loader:
            en, de = model(images.to(device))
            scores, _ = cal_anomaly_maps(en, de, INPUT_SIDE)
            maps = gaussian(scores).squeeze(1).cpu().numpy()
            for row, values in zip(rows[offset:offset + len(maps)], maps, strict=True):
                workspace.save_score(out, row, values)
            offset += len(maps)


def prepare_run_dirs(args, settings):
    for root in (args.work, args.out):
        existing = read_json(root / "run.json")
        if existing and existing != settings:
            raise ValueError(f"Choose a new directory for changed settings: {root}")
        if not existing and root.is_dir() and any(root.iterdir()):
            raise ValueError(f"Choose an empty directory for the first run: {root}")
    for root in (args.work, args.out):
        write_json(root / "run.json", settings)


def run(args, stage, categories, device, settings):
    import torch

    encoder = load_encoder(args.weights).to(device)
    transform = prepare_image_transform()
    artifacts = {}
    for category in categories:
        roles = stage["entries"][category]
        size = len(roles["build"])
        if not size:
            raise ValueError(f"{category}: Dinomaly2-B needs staged build images")
        batch_size = min(args.batch_size, size)
        steps = 2 if args.smoke else training_steps(size, batch_size)
        print(f"VisA/{category}/seed {args.seed}: {size} build images, {steps} updates", flush=True)

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        model = make_model(encoder).to(device)
        checkpoint = args.work / "models" / category / "dinomaly2_b.pth"
        receipt_path = checkpoint.with_suffix(".json")
        checkpoint_receipt = read_json(receipt_path)
        if checkpoint_receipt:
            if (not checkpoint.is_file() or checkpoint_receipt["checkpoint_sha256"] != digest(checkpoint)
                    or checkpoint_receipt["steps"] != steps):
                raise ValueError(f"Completed Dinomaly2-B checkpoint is missing or changed: {checkpoint}")
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            model.bottleneck.load_state_dict(state["bottleneck"])
            model.decoder.load_state_dict(state["decoder"])
        else:
            fit(model, StagedImages(args.stage, roles["build"], transform),
                batch_size, device, args.seed, steps)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint.with_suffix(".tmp.pth")
            torch.save({"bottleneck": model.bottleneck.state_dict(), "decoder": model.decoder.state_dict()},
                       temporary)
            temporary.replace(checkpoint)
            write_json(receipt_path, {"checkpoint_sha256": digest(checkpoint), "steps": steps})
        export_maps(model, args.stage, [*roles["calibration"], *roles["test"]],
                    transform, args.batch_size, device, args.out)
        artifacts[category] = [checkpoint]

    if not args.smoke:
        workspace.provenance(args.out, MODEL, stage, categories, True, artifacts, **settings)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("stage", "work", "out", "weights"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--category", action="append")
    cli.add_argument("--batch-size", type=int, default=AUTHOR_BATCH_SIZE)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--smoke", action="store_true", help="Two train updates with no comparison receipt.")
    args = cli.parse_args()
    for flag in ("stage", "work", "out", "weights"):
        setattr(args, flag, getattr(args, flag).resolve())
    stage = workspace.load_stage(args.stage)
    config = stage["config"]
    if config["phase"] != "visa":
        cli.error("Dinomaly2-B is configured for the VisA phase.")
    categories = args.category or list(stage["entries"])
    if not categories or len(set(categories)) != len(categories) or set(categories) - set(stage["entries"]):
        cli.error("Use distinct category names from the staged VisA categories.")
    if args.batch_size < 1 or not args.weights.is_file():
        cli.error("Supply a positive batch size and a local DINOv2 ViT-B/14-reg4 weight file.")
    weights_sha256 = digest(args.weights)
    if weights_sha256 != WEIGHTS_SHA256:
        cli.error(f"The official DINOv2 ViT-B/14-reg4 weights must have SHA-256 {WEIGHTS_SHA256}.")

    # Register this optional baseline for the shared checkout and receipt helpers.
    workspace.SOURCES[MODEL] = (UPSTREAM, REVISION)
    repo = workspace.upstream(MODEL)
    if workspace.git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Use the unmodified pinned Dinomaly2 checkout: {repo}")
    sys.path.insert(0, str(repo))
    device, environment = runtime(args.device)
    import cv2

    environment["packages"].update({name: version(name) for name in ("pandas", "scikit-image", "scikit-learn")})
    environment["packages"]["opencv"] = cv2.__version__
    settings = {
        "phase": "visa", "suite": config["suite"], "seed": args.seed,
        "lock_sha256": config["study_lock_sha256"], "stage_sha256": stage["manifest_sha256"],
        "weights_sha256": weights_sha256, "weights_bytes": args.weights.stat().st_size,
        "source_revision": REVISION, "adapter_sha256": digest(__file__),
        "batch_size": args.batch_size, "input_side": INPUT_SIDE, "smoke": args.smoke,
        "environment": environment,
    }
    prepare_run_dirs(args, settings)
    run(args, stage, categories, device, settings)
    print(args.out)


if __name__ == "__main__":
    main()
