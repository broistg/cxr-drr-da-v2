"""Mô hình phân loại nhị phân (ResNet-18) + tăng cường GPU + suy luận + AdaBN. Cần torch/torchvision.

Tách từ scripts/train_cls.py của Giai đoạn 0 (logic giữ nguyên). Đầu vào là ảnh uint8 (N, H, W) hoặc batch float [0, 1] (B, 1, H, W).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# Tham số của Net.augment_strong (P1-M1b, đăng ký 2026-12-05): đổi sau khi thấy số = viết bản sửa đổi có ngày trong spec.
STRONG_AUG = dict(rot_deg=8.0, scale_x=(0.85, 1.15), scale_y=(0.9, 1.1), shift=0.1, gamma=(0.7, 1.5), blur_sigma=(0.3, 1.5), sharpen_amount=(0.5, 1.5),
                  p_blur=0.5, p_sharpen=0.25, contrast=0.35, brightness=0.15, noise=0.03)

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Net:
    def __init__(self, dev: torch.device, pretrained: bool = True):
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = torchvision.models.resnet18(weights=w)
        self.model.fc = nn.Linear(512, 1)
        self.model.to(dev)
        self.dev = dev
        self.mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)

    @property
    def amp(self) -> dict:
        return dict(device_type=self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda")

    def to_input(self, x01: torch.Tensor) -> torch.Tensor:          # (B, 1, H, W) in [0, 1]
        return (x01.expand(-1, 3, -1, -1) - self.mean) / self.std

    def features(self, x: torch.Tensor) -> torch.Tensor:            # 512-d post-GAP (what LMMD aligns)
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
        return torch.flatten(m.avgpool(x), 1)

    def augment(self, x: torch.Tensor) -> torch.Tensor:             # cùng một phép cho mọi nhánh
        dev, B = self.dev, x.shape[0]
        flip = torch.rand(B, device=dev) < 0.5
        x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
        ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(8)
        sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.1
        tx, ty = [(torch.rand(B, device=dev) * 2 - 1) * 0.1 for _ in range(2)]
        th = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), tx], 1),
                          torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), ty], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.2
        b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.1
        x = (x - 0.5) * c + 0.5 + b
        x = x + torch.randn_like(x) * (torch.rand(B, 1, 1, 1, device=dev) * 0.02)
        return x.clamp(0, 1)

    def augment_strong(self, x: torch.Tensor) -> torch.Tensor:
        """Tăng cường mạnh hơn cho P1-M1b `m1_onepose` (tham số cố định ``STRONG_AUG``, đăng ký trước, không chỉnh sau khi thấy số): co giãn khác nhau theo
        chiều rộng/cao (tỉ lệ thân), gamma, mờ hoặc làm nét, tương phản/độ sáng/nhiễu rộng hơn ``augment``."""
        dev, B, A = self.dev, x.shape[0], STRONG_AUG
        u = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(B, *shape, device=dev)      # noqa: E731
        flip = torch.rand(B, device=dev) < 0.5
        x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
        ang = u(-1, 1) * math.radians(A["rot_deg"])
        sx, sy = u(*A["scale_x"]), u(*A["scale_y"])
        tx, ty = u(-A["shift"], A["shift"]), u(-A["shift"], A["shift"])
        th = torch.stack([torch.stack([sx * torch.cos(ang), -sy * torch.sin(ang), tx], 1),
                          torch.stack([sx * torch.sin(ang), sy * torch.cos(ang), ty], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)
        x = x.clamp(1e-4, 1) ** torch.exp(u(math.log(A["gamma"][0]), math.log(A["gamma"][1]), 1, 1, 1))
        mode = torch.rand(B, device=dev)
        sig = u(*A["blur_sigma"])
        blurred = self._gauss(x, sig)
        amt = u(*A["sharpen_amount"]).view(B, 1, 1, 1)
        x = torch.where((mode < A["p_blur"]).view(B, 1, 1, 1), blurred,
                        torch.where(((mode >= A["p_blur"]) & (mode < A["p_blur"] + A["p_sharpen"])).view(B, 1, 1, 1),
                                    x + amt * (x - self._gauss(x, torch.full((B,), 1.0, device=dev))), x))
        c = 1 + u(-A["contrast"], A["contrast"], 1, 1, 1)
        b = u(-A["brightness"], A["brightness"], 1, 1, 1)
        x = (x - 0.5) * c + 0.5 + b
        x = x + torch.randn_like(x) * u(0.0, A["noise"], 1, 1, 1)
        return x.clamp(0, 1)

    @staticmethod
    def _gauss(x: torch.Tensor, sigma: torch.Tensor, size: int = 9) -> torch.Tensor:
        """Làm mờ Gauss tách được, độ lệch chuẩn riêng cho từng ảnh trong batch (conv theo nhóm)."""
        B, _, H, W = x.shape
        r = torch.arange(size, device=x.device, dtype=x.dtype) - size // 2
        k = torch.exp(-(r.view(1, -1) ** 2) / (2 * sigma.clamp_min(1e-3).view(-1, 1) ** 2))
        k = (k / k.sum(1, keepdim=True)).view(B, 1, 1, size)
        y = F.conv2d(F.pad(x.reshape(1, B, H, W), (size // 2, size // 2, 0, 0), mode="reflect"), k, groups=B)
        y = F.conv2d(F.pad(y, (0, 0, size // 2, size // 2), mode="reflect"), k.view(B, 1, size, 1), groups=B)
        return y.reshape(B, 1, H, W)

    def tensor(self, x_uint8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x_uint8).to(self.dev).float().div(255).unsqueeze(1)

    @torch.no_grad()
    def predict(self, x_uint8: np.ndarray) -> np.ndarray:
        self.model.eval()
        s = []
        for i in range(0, len(x_uint8), 64):
            with torch.autocast(**self.amp):
                s.append(torch.sigmoid(self.model(self.to_input(self.tensor(x_uint8[i:i + 64]))).float()).squeeze(1).cpu().numpy())
        return np.concatenate(s)

    def state(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    @torch.no_grad()
    def adapt_bn(self, pool: np.ndarray, n: int = 3000, seed: int = 4242) -> None:
        """AdaBN: thống kê BatchNorm tích luỹ trên pool đích không nhãn; trọng số giữ nguyên."""
        bns = [m for m in self.model.modules() if isinstance(m, nn.BatchNorm2d)]
        for m in bns:
            m.reset_running_stats(); m.momentum = None
        sub = np.random.default_rng(seed).choice(len(pool), min(n, len(pool)), replace=False)
        self.model.train()
        for i in range(0, len(sub), 64):
            with torch.autocast(**self.amp):
                self.model(self.to_input(self.tensor(pool[np.sort(sub[i:i + 64])])))
        for m in bns:
            m.momentum = 0.1
        self.model.eval()
