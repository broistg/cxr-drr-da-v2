"""Pinned, local-only Rad-DINO FP32 encoder for the registered M8 adapter."""
from pathlib import Path
import json

import numpy as np

from . import m7, m8

MODEL = "microsoft/rad-dino"
REVISION = "110cbc18d5133582e320b43d53bf5c44e410c936"
FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def verify_lock(root):
    root = Path(root)
    lock = json.loads((root / "model_lock.json").read_text())
    if lock.get("model") != MODEL or lock.get("revision") != REVISION or set(lock.get("files", {})) != set(FILES):
        raise ValueError("Checkpoint lock khác cấu hình M8.")
    for name, digest in lock["files"].items():
        if m7.sha256(root / name) != digest:
            raise ValueError(f"Checkpoint thay đổi: {name}")
    return lock


def prepare_model(root):
    from huggingface_hub import snapshot_download
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "model_lock.json").exists():
        return verify_lock(root)
    snapshot_download(MODEL, revision=REVISION, allow_patterns=list(FILES), local_dir=root)
    lock = dict(model=MODEL, revision=REVISION, files={name: m7.sha256(root / name) for name in FILES})
    m7.write_json(root / "model_lock.json", lock)
    return verify_lock(root)


class Encoder:
    def __init__(self, root, device):
        import torch
        from transformers import AutoModel
        self.lock = verify_lock(root)
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(str(root), local_files_only=True,
                    use_safetensors=True, torch_dtype=torch.float32).to(self.device).eval()
        self.model.requires_grad_(False)
        if any(p.dtype != torch.float32 for p in self.model.parameters()):
            raise ValueError("Backbone chưa ở FP32.")
        processor = json.loads((Path(root) / "preprocessor_config.json").read_text())
        self.mean = torch.tensor(processor["image_mean"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor["image_std"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.preprocess_config = dict(size=518, interpolation="torch_bilinear", align_corners=False,
            antialias=True, divide_by=255, repeat_gray_channels=3, image_mean=processor["image_mean"],
            image_std=processor["image_std"], precision="fp32", autocast=False,
            features="pooler_output_concat_mean_patch", expected_dim=1536)

    def encode(self, image):
        import torch
        import torch.nn.functional as F
        x = torch.from_numpy(np.array(image.convert("L"), dtype=np.float32)).to(self.device)[None, None] / 255.
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            x = F.interpolate(x, (518, 518), mode="bilinear", align_corners=False, antialias=True).repeat(1, 3, 1, 1)
            out = self.model(pixel_values=(x - self.mean) / self.std)
            feature = torch.cat([out.pooler_output, out.last_hidden_state[:, 1:].mean(1)], dim=1)
        if feature.dtype != torch.float32 or feature.shape != (1, 1536):
            raise ValueError(f"Sai dtype/shape Rad-DINO: {feature.dtype}, {feature.shape}")
        return m8.checked_features(feature.cpu().numpy())
