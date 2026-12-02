"""C-CAM của P1-T5: bản đồ kích hoạt lớp (CAM) của bộ phân loại M1 (ResNet-18, một đầu ra) và gộp pointing game theo ảnh qua các run.

``cam_maps`` cần torch; ``aggregate`` chỉ cần numpy. Với ResNet-18 có GAP và một đơn vị tuyến tính, Grad-CAM đúng bằng ReLU(sum_c w_c A_c) trên
bản đồ đặc trưng 8 x 8 cuối, phóng lên bằng nội suy song tuyến (cùng công thức `scripts/diag/gradcam.py`). Chấm CAM bằng đúng
``localization.localize_rows`` như S/J (cùng ảnh, hộp, vùng ảnh thật), nên so sánh pointing game là so cùng phép thử.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np


def cam_maps(net, x_uint8: np.ndarray, size: int = 256, batch: int = 32) -> np.ndarray:
    """CAM (N, size, size) float32 của ``cls_net.Net`` cho ảnh uint8 (N, H, W) (H = W = size). Không âm; chưa chuẩn hoá."""
    import torch
    import torch.nn.functional as F
    m = net.model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_uint8), batch):
            x = net.to_input(net.tensor(x_uint8[i:i + batch]))
            a = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))))      # (B, 512, h, w)
            cam = F.relu((m.fc.weight.view(1, -1, 1, 1) * a).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)
            out.append(cam[:, 0].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, size, size), np.float32)


def aggregate(per_run: Sequence[Sequence[dict]]) -> List[dict]:
    """Gộp ``localize_rows`` của nhiều run C: mỗi ảnh một dòng với ``hit`` và ``enrichment`` là trung bình qua các run có ảnh đó
    (định dạng ``--cam-csv`` của summarize_p1_t5.py: cột image_id, hit)."""
    acc: Dict[str, List[dict]] = {}
    for rows in per_run:
        for d in rows:
            acc.setdefault(d["image_id"], []).append(d)
    out = []
    for iid in sorted(acc):
        ds = acc[iid]
        enr = np.array([d["enrichment"] for d in ds], dtype=float)
        out.append({"image_id": iid, "hit": float(np.mean([float(d["hit"]) for d in ds])),
                    "enrichment": float(np.nanmean(enr)) if np.isfinite(enr).any() else float("nan"),
                    "chance": float(np.mean([d["chance"] for d in ds])), "n_runs": len(ds)})
    return out
