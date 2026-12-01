"""U-Net (encoder ResNet-18) cho phân vùng tổn thương trên DRR, tuỳ chọn thêm đầu phân loại (P1-T5). Cần torch/torchvision.

Encoder dùng cùng khởi tạo ImageNet và cùng chuẩn hoá đầu vào với `cls_net.Net`, để so sánh công bằng với M1. Không phải bản sao của
DRR4Covid (nhánh FCN trên lưới 8x8): decoder có skip-connection ở các bước 1/2, 1/4, 1/8, 1/16 và trả logit ở độ phân giải đầy đủ.
Đầu vào (B, 1, H, W) với H, W chia hết cho 32 (256 là hợp lệ).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .cls_net import MEAN, STD


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = _block(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNetR18(nn.Module):
    def __init__(self, pretrained: bool = True, with_cls: bool = False):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)              # 64 @ 1/2
        self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4   # 64/128/256/512 @ 1/4..1/32
        self.u4, self.u3, self.u2, self.u1 = _Up(512, 256, 256), _Up(256, 128, 128), _Up(128, 64, 64), _Up(64, 64, 64)
        self.head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))
        self.cls: Optional[nn.Linear] = nn.Linear(512, 1) if with_cls else None

    def forward(self, x) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        s1 = self.stem(x)
        s2 = self.l1(self.pool(s1))
        s3 = self.l2(s2)
        s4 = self.l3(s3)
        s5 = self.l4(s4)
        d = self.u1(self.u2(self.u3(self.u4(s5, s4), s3), s2), s1)
        seg = self.head(F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False))
        cls = self.cls(torch.flatten(F.adaptive_avg_pool2d(s5, 1), 1)).squeeze(1) if self.cls is not None else None
        return seg, cls


def augment_pair(x: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cùng phép tăng cường như `Net.augment` (lật, quay ±8°, co giãn ±10%, dịch ±10%, tương phản, sáng, nhiễu), nhưng phần hình học áp
    đồng thời lên ảnh x và mask m (B, 1, H, W); phần cường độ chỉ áp lên x. Mask được nội suy rồi nhị phân hoá ở 0,5."""
    dev, B = x.device, x.shape[0]
    xm = torch.cat([x, m], 1)
    flip = torch.rand(B, device=dev) < 0.5
    xm = torch.where(flip.view(B, 1, 1, 1), xm.flip(-1), xm)
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(8)
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.1
    tx, ty = [(torch.rand(B, device=dev) * 2 - 1) * 0.1 for _ in range(2)]
    th = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), tx], 1),
                      torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), ty], 1)], 1)
    xm = F.grid_sample(xm, F.affine_grid(th, xm.shape, align_corners=False), padding_mode="zeros", align_corners=False)
    x, m = xm[:, :1], (xm[:, 1:] > 0.5).to(x.dtype)
    c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.2
    b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.1
    x = (x - 0.5) * c + 0.5 + b
    x = x + torch.randn_like(x) * (torch.rand(B, 1, 1, 1, device=dev) * 0.02)
    return x.clamp(0, 1), m


def soft_dice_loss(logits: torch.Tensor, m: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - Dice mềm tính trên cả batch (ảnh âm có mask rỗng không làm Dice không xác định)."""
    p = torch.sigmoid(logits)
    return 1 - (2 * (p * m).sum() + eps) / (p.sum() + m.sum() + eps)


class SegNet:
    """Bọc UNetR18 với thiết bị, chuẩn hoá, suy luận. `score` của một ảnh: đầu phân loại (có with_cls) hoặc trung bình top-k xác suất."""

    def __init__(self, dev: torch.device, with_cls: bool = False, pretrained: bool = True, topk_frac: float = 0.01):
        self.model = UNetR18(pretrained, with_cls).to(dev)
        self.dev, self.with_cls, self.topk_frac = dev, with_cls, topk_frac
        self.mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)

    @property
    def amp(self) -> dict:
        return dict(device_type=self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda")

    def to_input(self, x01: torch.Tensor) -> torch.Tensor:
        return (x01.expand(-1, 3, -1, -1) - self.mean) / self.std

    def tensor(self, x_uint8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(x_uint8)).to(self.dev).float().div(255).unsqueeze(1)

    def state(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    @torch.no_grad()
    def infer(self, x_uint8: np.ndarray, bs: int = 32, keep_maps: bool = False):
        """(điểm (N,), bản đồ xác suất (N, H, W) hoặc None). Điểm = sigmoid của đầu phân loại nếu có, ngược lại trung bình top-k."""
        self.model.eval()
        scores, maps = [], []
        for i in range(0, len(x_uint8), bs):
            with torch.autocast(**self.amp):
                seg, cls = self.model(self.to_input(self.tensor(x_uint8[i:i + bs])))
            p = torch.sigmoid(seg.float())[:, 0]
            if cls is not None:
                s = torch.sigmoid(cls.float())
            else:
                k = max(1, int(round(self.topk_frac * p[0].numel())))
                s = p.flatten(1).topk(k, dim=1).values.mean(1)
            scores.append(s.cpu().numpy())
            if keep_maps:
                maps.append(p.cpu().numpy())
        return np.concatenate(scores), (np.concatenate(maps) if keep_maps else None)
