"""Frozen feature extraction and content-addressed cache."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .data import digest
from .protocol import DINO_REVISION, GRID, INPUT_SIDE
from .trace import canonical_hash, write_json


class Encoder:
    def __init__(self, name, device):
        import torch
        from torch.nn import functional as F
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

        self.torch = torch
        self.F = F
        self.name = name
        self.device = device
        self.mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
        if name == "cnn":
            self.model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        else:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(
                "facebook/dinov2-small", revision=DINO_REVISION,
                use_safetensors=True, attn_implementation="eager",
            )
        self.model.eval().requires_grad_(False).to(device)

    def _cnn(self, x):
        F = self.F
        m = self.model
        x = m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))
        low = m.layer2(x)
        high = m.layer3(low)
        outputs = []
        for feat, channels in ((low, 128), (high, 256)):
            feat = F.avg_pool2d(feat, 3, stride=1, padding=1, count_include_pad=False)
            feat = F.interpolate(feat, (GRID, GRID), mode="bilinear", align_corners=False)
            # Preserve relative activation across groups by pooling channels before L2.
            n, c, h, w = feat.shape
            feat = feat.reshape(n, channels, c // channels, h, w).mean(2)
            outputs.append(feat)
        return self.torch.cat(outputs, dim=1).permute(0, 2, 3, 1)

    def __call__(self, samples):
        torch = self.torch
        arrays = []
        for sample in samples:
            with Image.open(sample.path) as raw:
                rgb = raw.convert("RGB").resize((INPUT_SIDE, INPUT_SIDE), Image.Resampling.BILINEAR)
                arrays.append(np.asarray(rgb))
        x = torch.from_numpy(np.stack(arrays)).to(self.device, dtype=torch.float32)
        x = (x.permute(0, 3, 1, 2) / 255 - self.mean) / self.std
        with torch.inference_mode():
            if self.name == "cnn":
                output = self._cnn(x)
            else:
                tokens = self.model(pixel_values=x).last_hidden_state[:, 1:]
                output = tokens.reshape(len(x), GRID, GRID, 384)
            output = self.F.normalize(output, dim=-1)
        return output.cpu().numpy()


def capture_samples(samples):
    return [(sample.image_id, digest(sample.path)) for sample in samples]


class FeatureStore:
    def __init__(self, path, device, batch_size, environment):
        self.path = Path(path)
        self.device = device
        self.batch_size = batch_size
        self.environment = environment
        self.encoders = {}

    def get(self, name, samples, source, split):
        if name in self.encoders:
            encoder = self.encoders[name]
        else:
            encoder = None
        signature = canonical_hash({
            "extractor": digest(__file__),
            "source": source,
            "name": name,
            "split": split,
            "input_side": INPUT_SIDE,
            "dino": DINO_REVISION,
            "batch_size": self.batch_size,
            "environment": self.environment,
        })
        path = self.path / f"{name}-{signature}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            if encoder is None:
                encoder = self.encoders[name] = Encoder(name, self.device)
            temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
            target = np.lib.format.open_memmap(
                temporary, "w+", dtype=np.float32, shape=(len(samples), GRID, GRID, 384)
            )
            try:
                for start in range(0, len(samples), self.batch_size):
                    batch = samples[start:start + self.batch_size]
                    target[start:start + len(batch)] = encoder(batch)
                target.flush()
            finally:
                del target
            temporary.replace(path)
            write_json(path.with_suffix(".json"), {"signature": signature, "sources": source})
        bank = np.load(path, mmap_mode="r", allow_pickle=False)
        if bank.shape != (len(samples), GRID, GRID, 384) or bank.dtype != np.float32:
            raise ValueError(f"Invalid feature-cache shape or dtype: {path}")
        return bank


def fuse(cnn, vit):
    """Equal-dimensional fusion: pair-average adjacent channels, then normalize."""
    result = np.concatenate(
        [feature.reshape(*feature.shape[:-1], 192, 2).mean(axis=-1)
         for feature in (cnn, vit)],
        axis=-1,
    )
    for left, right in ((0, 192), (192, 384)):
        branch = result[..., left:right]
        norm = np.linalg.norm(branch, axis=-1, keepdims=True)
        branch /= np.maximum(norm, 1e-12)
    norm = np.linalg.norm(result, axis=-1, keepdims=True)
    return result / np.maximum(norm, 1e-12)
