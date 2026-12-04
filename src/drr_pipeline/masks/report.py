"""Chẩn đoán từng ca: % voxel mask tham chiếu còn lại qua từng bước, và ảnh chồng lớp (matplotlib, tuỳ chọn)."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from .pneumothorax import downsample_mask


def _pct(a, b):
    n = int(b.sum())
    return round(100.0 * int((a & b).sum()) / n, 1) if n else None


def stage_coverage(stages: Mapping, ref: np.ndarray, air_hu: float) -> dict:
    """% voxel ReX (đưa về lưới tính) nằm trong từng mặt nạ trung gian, xét riêng lẻ."""
    r = downsample_mask(ref, stages["hu"].shape)
    h = stages["hu"]
    return {k: _pct(m, r) for k, m in [
        ("cavity", stages["cavity"]), ("pleural", stages["pleural"]), ("mediastinum", stages["mediastinum"]),
        ("thoracic_air", stages["thoracic_air"]), ("hu_below_air", h < air_hu), ("not_lung", ~stages["lung"]),
        ("not_excluded", ~stages["excluded"]), ("candidate", stages["candidate"]), ("ptx", stages["ptx"])]}


def overlay_png(path, stages_by_source: Mapping[str, Mapping], ref: Optional[np.ndarray]) -> Path:
    """Mỗi nguồn: một lát trục và một lát vành qua trung vị mask tham chiếu (hoặc giữa khối nếu không có).
    Vàng lồng sườn, lam trung thất, xanh dương khí lồng ngực, lục ReX, đỏ dự đoán. Ảnh CT: dữ liệu có giấy phép, để ngoài git."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    first = next(iter(stages_by_source.values()))
    shape = first["hu"].shape
    r = downsample_mask(ref, shape) if ref is not None else np.zeros(shape, bool)
    if r.any():
        zc, yc = int(np.median(np.nonzero(r)[2])), int(np.median(np.nonzero(r)[1]))
    else:
        zc, yc = shape[2] // 2, shape[1] // 2
    views = [("trục", lambda m: m[:, :, zc].T), ("vành", lambda m: np.flipud(m[:, yc, :].T))]
    n = len(stages_by_source)
    fig, ax = plt.subplots(n, 2, figsize=(11, 5.5 * n), squeeze=False)
    for i, (src, s) in enumerate(stages_by_source.items()):
        for j, (vname, sl) in enumerate(views):
            a = ax[i, j]
            a.imshow(sl(np.clip(s["hu"], -1000, 200)), cmap="gray")
            for m, col in ((s["cavity"], "yellow"), (s["mediastinum"], "cyan"), (s["thoracic_air"], "blue"),
                           (r, "lime"), (s["ptx"], "red")):
                if m.any():
                    a.contour(sl(m.astype(float)), levels=[0.5], colors=col, linewidths=0.8)
            a.set_title(f"{src} / {vname}", fontsize=9)
            a.axis("off")
    fig.suptitle("vàng lồng sườn, lam trung thất, xanh dương khí lồng ngực, lục ReX, đỏ dự đoán", fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=100, bbox_inches="tight")
    plt.close(fig)
    tmp.replace(path)
    return path
