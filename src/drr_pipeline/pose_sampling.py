"""Lấy mẫu theo CT cho P1-M1b `m1_onepose` (numpy; không cần torch).

Mặc định (``--poses-per-case 0``) một epoch đi qua MỌI tư thế của mọi CT (~20 tư thế gần giống nhau mỗi CT), nên mô hình thấy mỗi CT hàng chục lần
trước khi `source_val` kịp đổi chiều (epoch chọn trung bình 2,8). Ở chế độ theo CT, mỗi epoch lấy ``k`` tư thế ngẫu nhiên cho MỖI CT (không lặp trong epoch),
nên số ảnh mỗi epoch ≈ k x số CT và mỗi CT đóng góp như nhau, dù có bao nhiêu tư thế còn sau lọc nhãn.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def groups_by_case(items: Sequence[tuple]) -> List[np.ndarray]:
    """Chỉ số các mục của ``SourceDRR/SegDRR.items`` (case, view, kind, pose) gom theo CT (thứ tự CT theo tên; khớp mọi view của CT)."""
    by: Dict[str, List[int]] = {}
    for k, it in enumerate(items):
        by.setdefault(it[0], []).append(k)
    return [np.asarray(by[c], dtype=np.int64) for c in sorted(by)]


def sample_epoch(groups: Sequence[np.ndarray], k: int, rng: np.random.Generator) -> np.ndarray:
    """``k`` chỉ số khác nhau cho mỗi CT (ít hơn nếu CT còn ít tư thế), rồi xáo trộn thứ tự."""
    if k < 1:
        raise ValueError("k >= 1")
    pick = [g if len(g) <= k else rng.choice(g, k, replace=False) for g in groups]
    out = np.concatenate(pick) if pick else np.zeros(0, np.int64)
    return rng.permutation(out)
