"""P1-K3c (docs/specs/P1-K3c-mixed-source.md): huấn luyện trên nguồn TRỘN (X-quang người lớn NIH thật + DRR), chấm VinDr-PCXR không dùng nhãn VinDr.

Phần numpy (không cần torch): hằng số đăng ký, trọng số loss, tiêu chí chọn checkpoint, nạp nguồn NIH và luật đọc. Phần torch nằm trong ``cls_train.fit`` (nhánh ``d.mix``).
Mọi hằng số ở đây đăng ký trước khi chạy; không đổi sau khi thấy số.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

# ---- cấu hình đăng ký (spec K3c mục 2)
MIX_FRAC = 0.5                 # 1:1 trong batch: batch_size/2 ảnh NIH + batch_size/2 DRR
NIH_POS_WEIGHT = 3.0           # như R1: ảnh NIH dương nhân 3 trong loss; DRR không trọng số (như M1 a0)
EPOCHS, PATIENCE = 30, 5       # như R1
# ---- luật đọc
EQ = 0.03
FOLDS_MIN = 3                  # >= 3/4 fold nguồn
GATE = 0.688                   # cận trên CI của B0 crossfit (cổng T1 gốc)
READ_SRC_MIN, READ_NULL_MAX = 0.70, 0.60


def half_batch(batch_size: int) -> int:
    h = int(round(batch_size * MIX_FRAC))
    assert 1 <= h < batch_size, "batch_size quá nhỏ để chia 1:1"
    return h


def loss_weights(y: np.ndarray, is_nih: np.ndarray, pos_weight: float = NIH_POS_WEIGHT) -> np.ndarray:
    """Trọng số từng mẫu: ảnh NIH dương = pos_weight, còn lại = 1."""
    y, is_nih = np.asarray(y), np.asarray(is_nih, bool)
    return np.where(is_nih & (y == 1), pos_weight, 1.0).astype(np.float32)


def select_crit(source_val_auroc: float, nih_val_auroc: float) -> float:
    """Tiêu chí chọn checkpoint (đăng ký): trung bình AUROC DRR source_val và AUROC NIH người lớn giữ ra (mọi tư thế). Chỉ dữ liệu nguồn."""
    return 0.5 * (float(source_val_auroc) + float(nih_val_auroc))


def load_nih_mix(manifest: str, images: str, cache: Optional[str], sign: str, val_fold: int, shuffle_rng: Optional[np.random.Generator] = None) -> Dict[str, np.ndarray]:
    """Nguồn NIH người lớn cho nhánh trộn: huấn luyện = mọi fold ≠ val_fold, giữ ra = fold val_fold (cùng định nghĩa fold với R1).
    ``shuffle_rng`` khác None -> xáo nhãn huấn luyện (null, nhãn fold giữ ra giữ nguyên)."""
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import eval_nih
    from . import nih_eval as N
    rows = N.read_manifest(Path(manifest))
    x = eval_nih.load_cached(Path(images), [r["image"] for r in rows], Path(cache) if cache else Path(manifest).parent / "x256.npz")
    y = np.array([1 if r[sign] == "positive" else 0 for r in rows])
    fold = np.array([r["fold"] for r in rows])
    pa = np.array([r["view"] == "PA" for r in rows])
    return split_nih(x, y, fold, pa, val_fold, shuffle_rng)


def split_nih(x, y, fold, pa, val_fold: int, shuffle_rng: Optional[np.random.Generator] = None) -> Dict[str, np.ndarray]:
    tr, va = np.where(fold != val_fold)[0], np.where(fold == val_fold)[0]
    assert len(tr) and len(va), f"fold NIH {val_fold} rỗng"
    ytr = y[tr].copy()
    if shuffle_rng is not None:
        ytr = shuffle_rng.permutation(ytr)
    return {"x": x[tr], "y": ytr, "xv": x[va], "yv": y[va], "pa_v": pa[va]}


# ---- luật đọc [đăng ký trước, spec K3c mục 4]
def verdict_k3c(d_r1: dict, d_m1: dict, mx_gate_lo: float, mx_null: float, src_pa: float, folds_ge_r1: int, folds_ge_m1: int, complete: bool = True) -> dict:
    """``d_r1`` / ``d_m1`` = {delta, lo, hi} của TB AUROC(MX) − TB AUROC(R1 / M1) (bootstrap theo ảnh); ``mx_gate_lo`` = cận dưới CI95 của TB AUROC MX;
    ``mx_null`` = AUROC MX-null trên VinDr; ``src_pa`` = AUROC NIH giữ ra chỉ PA của MX (TB); ``folds_ge_*`` = số fold nguồn (trên 4) có Δ ≥ +0,03."""
    def beats(d, nf):
        return bool(d["lo"] > 0 and d["delta"] >= EQ and nf >= FOLDS_MIN)
    b_r1, b_m1 = beats(d_r1, folds_ge_r1), beats(d_m1, folds_ge_m1)
    cond = {"MX hơn R1 (CI loại 0, Δ ≥ +0,03, ≥ 3/4 fold)": b_r1, "MX hơn M1 (như trên)": b_m1, "MX vượt cổng B0 (cận dưới CI > 0,688)": bool(mx_gate_lo > GATE)}
    if not (np.isfinite(src_pa) and src_pa >= READ_SRC_MIN) or not (np.isfinite(mx_null) and mx_null <= READ_NULL_MAX):
        label = "không đọc (điều kiện đọc không đạt: AUROC giữ ra PA < 0,70 hoặc MX-null > 0,60)"
    elif not complete:
        label = "CHƯA HOÀN TẤT: chỉ mô tả, không đọc theo luật"
    elif b_r1 and b_m1:
        label = "trộn hai nguồn hơn từng nguồn đơn"
    elif d_r1["hi"] < EQ:
        label = "trộn không giúp (MX không hơn R1 đủ nhiều)"
    else:
        label = "không kết luận"
    return {"label": label, "conditions": cond}
