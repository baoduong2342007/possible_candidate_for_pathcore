"""FP16 ViT encoder preparation, SHA-256 verification, preprocessing, and single-pass feature extraction."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from PIL import Image
import timm
import torch
from torch.nn import functional as F

BACKBONE_B14 = "vit_base_patch14_reg4_dinov2.lvd142m"
BACKBONE_S14 = "vit_small_patch14_reg4_dinov2.lvd142m"
V3_BACKBONE = "vit_base_patch16_dinov3.lvd1689m"

ENCODER_B14_FILE = "dinov2-base-reg4-block10-fp16.safetensors"
ENCODER_S14_FILE = "dinov2-small-reg4-block10-fp16.safetensors"
ENCODER_V3_FILE = "dinov3-base-block12-fp16.safetensors"

SIZES = (392, 784)
V1_BLOCKS = (5, 7, 9)
V2_BLOCKS = (5, 6, 7, 8, 9)
EARLY_BLOCKS = (1, 3)
V2_ALL_392_BLOCKS = (1, 3, 5, 6, 7, 8, 9)
V3_BLOCKS = (5, 8, 11)
V3_SIZE = 768

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCH_SPECS = {
    "s14": dict(
        method="multiscale-subspace-v2-s14",
        v1_method="multiscale-subspace-s14",
        backbone=BACKBONE_S14,
        encoder_file=ENCODER_S14_FILE,
        tail_cap=144,
        context_dims=36,
        n_centers=256,
    ),
    "b14": dict(
        method="multiscale-subspace-v2-b14",
        v1_method="multiscale-subspace-b14",
        backbone=BACKBONE_B14,
        encoder_file=ENCODER_B14_FILE,
        tail_cap=224,
        context_dims=48,
        n_centers=320,
    ),
}


def _to_normalized_tensor(rgb: Image.Image) -> torch.Tensor:
    arr = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).view(rgb.height, rgb.width, 3)
    x = arr.permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype).view(3, 1, 1)
    return (x - mean) / std


def make_views(path: str | Path, sizes: tuple[int, ...] = SIZES, preprocessing: str = "full-frame") -> tuple[torch.Tensor, ...]:
    """Load an RGB image and render multi-resolution normalized tensors matching PIL Bilinear preprocessing."""
    with Image.open(path) as image:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        if preprocessing == "center-crop":
            tensors = []
            for side in sizes:
                scale_side = round(side * 8 / 7)
                w, h = rgb.size
                if w < h:
                    rw, rh = scale_side, round(h * scale_side / w)
                else:
                    rw, rh = round(w * scale_side / h), scale_side
                resized = rgb.resize((rw, rh), Image.Resampling.BILINEAR)
                left = max(0, (rw - side) // 2)
                top = max(0, (rh - side) // 2)
                cropped = resized.crop((left, top, left + side, top + side))
                tensors.append(_to_normalized_tensor(cropped))
            return tuple(tensors)
        if preprocessing != "full-frame":
            raise ValueError(f"Unknown preprocessing: {preprocessing}")
        return tuple(
            _to_normalized_tensor(rgb.resize((side, side), Image.Resampling.BILINEAR))
            for side in sizes
        )


def prepare_encoder(directory: str | Path, *, arch: str = "b14", v3: bool = False, local_files_only: bool = False) -> Path:
    """Export truncated FP16 ViT encoder weights to disk if missing."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if v3:
        backbone, max_blk, filename = V3_BACKBONE, max(V3_BLOCKS), ENCODER_V3_FILE
    else:
        spec = ARCH_SPECS[arch]
        backbone, max_blk, filename = spec["backbone"], max(V2_BLOCKS), spec["encoder_file"]
    target = directory / filename
    if not target.exists():
        repo_id = "timm/" + backbone
        if local_files_only:
            src = hf_hub_download(repo_id, "model.safetensors", local_files_only=True)
        else:
            try:
                src = hf_hub_download(repo_id, "model.safetensors", local_files_only=True)
            except Exception:
                src = hf_hub_download(repo_id, "model.safetensors", local_files_only=False)
        model = timm.create_model(backbone, pretrained=False, dynamic_img_size=True)
        model.load_state_dict(load_file(src))
        model.blocks = model.blocks[: max_blk + 1]
        tmp = target.with_suffix(".tmp")
        save_file(model.half().state_dict(), str(tmp))
        tmp.replace(target)
    return target


def load_encoder(path: str | Path, device: torch.device, expected_sha256: str | None = None, *, arch: str = "b14", v3: bool = False):
    """Load truncated FP16 ViT encoder with optional SHA-256 verification."""
    from safetensors.torch import load_file

    path = Path(path)
    if expected_sha256 is not None and sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"Encoder SHA-256 mismatch: {path}")
    backbone = V3_BACKBONE if v3 else ARCH_SPECS[arch]["backbone"]
    max_blk = max(V3_BLOCKS) if v3 else max(V2_BLOCKS)
    model = timm.create_model(backbone, pretrained=False, dynamic_img_size=True)
    model.blocks = model.blocks[: max_blk + 1]
    model.load_state_dict(load_file(str(path)), assign=True)
    return model.eval().requires_grad_(False).to(device)


def global_descriptor(prefix: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([F.normalize(prefix.float(), dim=-1), F.normalize(tokens.float().mean(1), dim=-1)], dim=-1)


def early_descriptor(early_tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        F.normalize(early_tokens.float().mean(1), dim=-1),
        F.normalize(early_tokens.float().std(1), dim=-1),
    ], dim=-1)


def extract_v2_392(encoder, images: torch.Tensor, device: torch.device):
    levels = encoder.forward_intermediates(
        images.to(device, dtype=torch.float16),
        indices=list(V2_ALL_392_BLOCKS),
        norm=False,
        stop_early=True,
        output_fmt="NLC",
        intermediates_only=True,
        return_prefix_tokens=True,
    )
    early_tok = 0.5 * (levels[0][0].float() + levels[1][0].float())
    deep_tok = sum(t[0].float() for t in levels[2:]) / len(levels[2:])
    deep_pref = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in levels[2:]) / len(levels[2:])
    return deep_tok, global_descriptor(deep_pref, deep_tok), early_descriptor(early_tok)


def extract_spatial_blocks(encoder, images: torch.Tensor, device: torch.device, blocks: tuple[int, ...] = V2_BLOCKS) -> torch.Tensor:
    levels = encoder.forward_intermediates(
        images.to(device, dtype=torch.float16),
        indices=list(blocks),
        norm=False,
        stop_early=True,
        output_fmt="NLC",
        intermediates_only=True,
    )
    return sum(t.float() for t in levels) / len(levels)


def extract_v1_392(encoder, images: torch.Tensor, device: torch.device, blocks: tuple[int, ...] = V1_BLOCKS):
    levels = encoder.forward_intermediates(
        images.to(device, dtype=torch.float16),
        indices=list(blocks),
        norm=False,
        stop_early=True,
        output_fmt="NLC",
        intermediates_only=True,
        return_prefix_tokens=True,
    )
    tokens = sum(t[0].float() for t in levels) / len(levels)
    prefix = sum(F.layer_norm(t[1].float(), (t[1].shape[-1],)).mean(1) for t in levels) / len(levels)
    return tokens, prefix
