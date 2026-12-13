"""Đích NIH người lớn cho train_cls.py --nih-target (P1-M5A, docs/specs/P1-M5A-lmmd-adult.md) [numpy].

Cross-fit theo cột ``fold`` của manifest (chia theo bệnh nhân): fold ``k`` được chấm, ảnh ngoài fold là pool KHÔNG NHÃN để thích nghi.
Hàm cố ý không trả nhãn của pool. ``val`` (tối đa 300 ảnh) chỉ để ghi log mỗi epoch, không chọn checkpoint.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import nih_eval as N

VAL_LOG = 300


def load(manifest, sign: str, fold, seed: int = 0, cache=None) -> dict:
    """fold: số nguyên (cross-fit) hoặc 'all' (chấm mọi ảnh; chỉ cho nhánh không dùng ảnh đích). Ảnh lấy từ ``x256.npz`` cạnh manifest."""
    manifest = Path(manifest)
    rows = N.select(N.read_manifest(manifest), sign)
    z = np.load(Path(cache) if cache else manifest.parent / "x256.npz", allow_pickle=False)
    at = {n: i for i, n in enumerate(z["names"].tolist())}
    miss = [r["image"] for r in rows if r["image"] not in at]
    if miss:
        raise ValueError(f"cache thiếu {len(miss)} ảnh của manifest, ví dụ {miss[:3]}")
    x = z["x"][[at[r["image"]] for r in rows]]
    y = np.array([int(r[sign] == "positive") for r in rows])
    f = np.array([r["fold"] for r in rows])
    by_patient = {}
    for r in rows:
        by_patient.setdefault(r["patient_id"], set()).add(r["fold"])
    if any(len(v) > 1 for v in by_patient.values()):
        raise ValueError("có bệnh nhân nằm ở nhiều fold đích: cross-fit bị rò rỉ")
    if fold == "all":
        ev, pool = np.arange(len(rows)), np.array([], int)
    else:
        ev, pool = np.where(f == fold)[0], np.where(f != fold)[0]
        if not len(ev):
            raise ValueError(f"fold đích {fold} không có trong manifest (có {sorted(set(f.tolist()))})")
    base = pool if len(pool) else ev
    val = np.sort(np.random.default_rng(1000 + seed).choice(base, min(VAL_LOG, len(base)), replace=False))
    return {"x_eval": x[ev], "y_eval": y[ev], "ids": [rows[i]["image"] for i in ev], "roles": np.array([rows[i][sign] for i in ev]),
            "x_pool": x[pool], "x_val": x[val], "y_val": y[val]}
