"""Nguồn DRR cho P1-T5 (S, J, Null-S, S-dense): ảnh và mask uint8 dựng MỘT lần rồi dùng lại.

`SourceDRR` giữ cả tệp cache float32 (M, R của mọi tư thế, cả hai kiểu) trong RAM và dựng lại ảnh từ M, R (float64, phân vị) ở MỖI lần `get`. Đo từ smoke run
(2026-12-01): ~20,6 ms/ảnh huấn luyện và ~6,7 ms/ảnh đánh giá, tức khoảng 6 phút/epoch và 6 giờ/run ở N = tất cả (ước lượng ngoại suy). Với một ô (w, T2) duy nhất
(đúng cấu hình các dấu hiệu Phase 1) ảnh và mask của một tư thế là xác định, nên dựng sẵn được:
  - ảnh thường (CT âm): weighted(M_normal, R_normal, normal_w) -> uint8, mask rỗng;
  - ảnh dương (CT dương): weighted(M_positive, R_positive, w) -> uint8; mask = pi2 > T2, và nếu `dense_hu` được đặt (nhánh phụ S-dense) thì chỉ giữ pixel có HU
    trung bình dọc tia qua tổn thương >= dense_hu (HU = 1000 * R2 / M2 - 1000, nghịch đảo của render.hu_to_rho trong [-1000, 3000]);
  - tư thế dương được giữ khi mask có >= max(min_px, 1) pixel (SourceDRR: cùng luật khi min_pct = 0; chỉ khác khi min_px = 0).
Kết quả lưu ở <cache_root>/imgcache/<profile>/<view>/<mã cấu hình>/<ca>.npz để các run sau (cùng cấu hình) nạp trong vài giây; không nằm trong cache DRR gốc.
Cùng giao diện với SourceDRR (`items`, `labels()`, `get(k, rng, with_mask)`, `dropped`, `len`) và cùng kết quả (test so sánh trực tiếp).
Chỉ hỗ trợ một ô (w, T2) và min_pct = 0.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import dataset as D
from .weighted import weighted_from_projections

VERSION = 1


def lesion_mean_hu(M, R) -> np.ndarray:
    """HU trung bình dọc tia qua tổn thương (loại 2); NaN nơi tia không qua tổn thương."""
    M2, R2 = np.asarray(M[2], np.float64), np.asarray(R[2], np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(M2 > 0, 1000.0 * R2 / M2 - 1000.0, np.nan)


def positive_image_mask(M, R, w, T1: float, T2: float, dense_hu: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    p, _, pi2, _ = weighted_from_projections(M, R, tuple(w), T1, 0.2)
    mask = pi2 > T2
    if dense_hu is not None:
        with np.errstate(invalid="ignore"):
            mask = mask & (lesion_mean_hu(M, R) >= dense_hu)
    return D.to_uint8(p), mask.astype(np.uint8)


def normal_image(M, R, normal_w, T1: float) -> np.ndarray:
    p, _, _, _ = weighted_from_projections(M, R, tuple(normal_w), T1, 0.2)
    return D.to_uint8(p)


def config_tag(w, normal_w, T1, T2, dense_hu) -> str:
    s = json.dumps({"v": VERSION, "w": list(map(float, w)), "nw": list(map(float, normal_w)), "T1": float(T1), "T2": float(T2),
                    "dense": None if dense_hu is None else float(dense_hu)}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


class SegDRR:
    def __init__(self, cache_root: Path, profile: str, views: Sequence[str], cases: Sequence[str], weights, thresholds, normal_w,
                 T1: float = 0.0, min_px: int = 1, min_pct: float = 0.0, eval_cell: Tuple[int, int] = (0, 0), eval_mode: bool = False,
                 case_roles: Optional[Dict[str, str]] = None, dense_hu: Optional[float] = None, img_cache: bool = True):
        if len(weights) != 1 or len(thresholds) != 1 or min_pct:
            raise ValueError("SegDRR chỉ hỗ trợ một ô (w, T2) và min_pct = 0; dùng SourceDRR cho lưới nhiều ô")
        w, T2 = tuple(float(x) for x in weights[0]), float(thresholds[0])
        self.weights, self.thresholds, self.normal_w, self.T1 = [list(w)], [T2], list(normal_w), T1
        self.dense_hu, self.dropped = dense_hu, 0
        self.items: List[Tuple[str, str, str, int]] = []
        self._img: List[np.ndarray] = []
        self._msk: List[Optional[np.ndarray]] = []
        tag = config_tag(w, normal_w, T1, T2, dense_hu)
        for case in cases:
            role = case_roles.get(case) if case_roles else None
            assert case_roles is None or role is not None, f"ca {case} không có trong roles"
            need_n, need_p = role != "positive", role != "negative"
            for view in views:
                z = self._case_arrays(cache_root, profile, view, case, tag, w, T2, need_n, need_p, img_cache)
                if need_n:
                    for i in range(len(z["img_normal"])):
                        self.items.append((case, view, "normal", i)); self._img.append(z["img_normal"][i]); self._msk.append(None)
                if need_p:
                    for i in range(len(z["img_pos"])):
                        if int(z["mask_pos"][i].sum()) >= max(int(min_px), 1):
                            self.items.append((case, view, "positive", i)); self._img.append(z["img_pos"][i]); self._msk.append(z["mask_pos"][i])
                        else:
                            self.dropped += 1

    def _case_arrays(self, cache_root, profile, view, case, tag, w, T2, need_n, need_p, img_cache) -> Dict[str, np.ndarray]:
        f = Path(cache_root) / "imgcache" / profile / view / tag / f"{case}.npz"
        have: Dict[str, np.ndarray] = {}
        if img_cache and f.exists():
            with np.load(f) as z:
                have = {k: z[k] for k in z.files}
        need = (["img_normal"] if need_n else []) + (["img_pos", "mask_pos"] if need_p else [])
        if all(k in have for k in need):
            return have
        z = D.load_cache(D.cache_path(cache_root, profile, view, case))
        if need_n and "img_normal" not in have:
            M, R = z["M_normal"], z["R_normal"]
            have["img_normal"] = np.stack([normal_image(M[i], R[i], self.normal_w, self.T1) for i in range(len(M))]) if len(M) else np.zeros((0,) + M.shape[-2:], np.uint8)
        if need_p and "img_pos" not in have:
            M, R = z["M_positive"], z["R_positive"]
            ims, mks = zip(*[positive_image_mask(M[i], R[i], w, self.T1, T2, self.dense_hu) for i in range(len(M))]) if len(M) else ((), ())
            have["img_pos"] = np.stack(ims) if ims else np.zeros((0,) + M.shape[-2:], np.uint8)
            have["mask_pos"] = np.stack(mks) if mks else np.zeros((0,) + M.shape[-2:], np.uint8)
        if img_cache:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, **have)
            tmp.replace(f)
        return have

    def __len__(self) -> int:
        return len(self.items)

    def labels(self) -> np.ndarray:
        return np.array([1 if it[2] == "positive" else 0 for it in self.items])

    def get(self, k: int, rng: Optional[np.random.Generator] = None, with_mask: bool = False):
        """(ảnh uint8, nhãn) hoặc, với `with_mask`, (ảnh, nhãn, mask uint8; số 0 với ảnh thường). Mảng trả về dùng chung bộ nhớ: không sửa tại chỗ."""
        kind = self.items[k][2]
        if kind == "positive" and rng is not None:
            rng.integers(1)                      # SourceDRR rút một ô ở đây; giữ nguyên lệnh gọi để hai lớp tiêu thụ rng giống nhau
        img, y = self._img[k], 1 if kind == "positive" else 0
        if not with_mask:
            return img, y
        return img, y, (self._msk[k] if kind == "positive" else np.zeros(img.shape, np.uint8))


def make_source(cache_root, profile, views, cases, img_cache: bool = True, dense_hu: Optional[float] = None, **kw):
    """SegDRR (ảnh dựng sẵn) khi cấu hình có một ô (w, T2) và min_pct = 0 (các dấu hiệu Phase 1); ngược lại SourceDRR (lưới nhiều ô, Giai đoạn 0).
    Cùng ảnh, nhãn và cách rút rng (test so sánh trực tiếp). `dense_hu` chỉ dùng được với SegDRR."""
    from . import train_data as T
    if len(kw.get("weights", [])) == 1 and len(kw.get("thresholds", [])) == 1 and not kw.get("min_pct", 0.0):
        return SegDRR(cache_root, profile, views, cases, img_cache=img_cache, dense_hu=dense_hu, **kw)
    if dense_hu is not None:
        raise ValueError("--dense-hu cần cấu hình một ô (w, T2)")
    return T.SourceDRR(cache_root, profile, views, cases, **kw)
