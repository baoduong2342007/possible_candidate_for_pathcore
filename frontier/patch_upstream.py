"""Replay minimal source changes on the pinned author checkouts."""

from .workspace import upstream


def replace(repo, filename, changes):
    path = repo / filename
    text = path.read_text(encoding="utf-8")
    for old, new in changes:
        if new in text:
            continue
        if text.count(old) != 1:
            raise ValueError(f"Cannot apply the expected source change to {path}: {old.splitlines()[0]!r}")
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")


def patch_model(name):
    repo = upstream(name)
    if name == "superadd":
        replace(repo, "tracks/industrial/src/industrial/model.py", [
            ("import torch\n", "import os\nimport torch\n"),
            ("        self.dino = torch.hub.load(\n            'facebookresearch/dinov3',",
             "        dino_source = os.environ.get('FRONTIER_DINOV3_SOURCE')\n"
             "        self.dino = torch.hub.load(\n"
             "            dino_source or 'facebookresearch/dinov3',\n"
             "            source='local' if dino_source else 'github',"),
            ("    def train(self, train_data: list[torch.Tensor]):\n\n"
             "        train_data_prototypes = [t for i, t in enumerate(train_data) if i % self.threshold_fraction != 0]",
             "    def train(self, train_data: list[torch.Tensor], *, score_only=False):\n"
             "        train_data_prototypes = (train_data if score_only else\n"
             "            [t for i, t in enumerate(train_data) if i % self.threshold_fraction != 0])"),
            ("        anomaly_maps = []\n        for x in tqdm(train_data_threshold",
             "        if score_only:\n            return\n\n"
             "        anomaly_maps = []\n        for x in tqdm(train_data_threshold"),
            ("    def predict(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:",
             "    def predict(self, x: torch.Tensor, *, score_only=False):"),
            ("        binary_result = self.postprocessing(anomaly_map, self.threshold)",
             "        if score_only:\n            return anomaly_map, None\n"
             "        binary_result = self.postprocessing(anomaly_map, self.threshold)"),
        ])
    elif name == "robis":
        replace(repo, "requirements.txt", [
            ("numpy==1.23.2\n", "numpy==1.26.4\ntifffile>=2024.6.18\n"),
        ])
        replace(repo, "models/robis.py", [
            ("        for item in self.item_list:\n            setup_seed(1)",
             "        for item in self.item_list:\n            setup_seed(self.seed)"),
            ("        setup_seed(1)\n        gaussian_kernel",
             "        setup_seed(self.seed)\n        gaussian_kernel"),
            ("'model.pth'), map_location='cuda:0')", "'model.pth'), map_location=self.device)"),
            ("            anomaly_maps = (anomaly_maps - anomaly_maps.min()) / \\\n"
             "                        (anomaly_maps.max() - anomaly_maps.min() + 1e-8) * 255.0\n"
             "            anomaly_maps = anomaly_maps.astype(np.float16)",
             "            # Preserve continuous scores across the calibration and test roles.\n"
             "            anomaly_maps = anomaly_maps.astype(np.float32)"),
            ("                tiff.imsave(save_path, anomaly_maps[idx])",
             "                tiff.imwrite(save_path, anomaly_maps[idx])"),
        ])
        replace(repo, "models/modules/_swin_cropping.py", [
            ("    num_steps_y = int(np.ceil((height - window_size) / step_size)) + 1\n"
             "    num_steps_x = int(np.ceil((width - window_size) / step_size)) + 1",
             "    num_steps_y = max(1, int(np.ceil((height - window_size) / step_size)) + 1)\n"
             "    num_steps_x = max(1, int(np.ceil((width - window_size) / step_size)) + 1)"),
        ])
    elif name == "isvlpp":
        replace(repo, "isvl_train_and_test++.py", [
            ('            suffix=".tiff",\n        )\n\n'
             '        anomaly_map_gray = np.clip(anomaly_map * 255.0, 0, 255).astype(np.uint8)\n'
             '        cv2.imwrite(save_path, anomaly_map_gray)',
             '            suffix=".npy",\n        )\n\n'
             '        np.save(save_path, anomaly_map.astype(np.float32), allow_pickle=False)'),
            ("        del merged_record, anomaly_map, anomaly_map_gray\n",
             "        del merged_record, anomaly_map\n"),
        ])
    elif name == "patchcore":
        replace(repo, "src/patchcore/backbones.py", [
            ("import timm  # noqa\n", "try:\n    import timm  # noqa\nexcept ImportError:\n    timm = None\n"),
        ])
    return repo
