"""P1-M5A: tổng hợp và luật đọc đăng ký trước (docs/specs/P1-M5A-lmmd-adult.md mục 4-6) [numpy].

Một ô = (fold đích t, seed s). Điểm của một nhánh = AUROC chỉ PA TRONG fold đích t, rồi trung bình qua ô (không gộp điểm của các mô hình khác nhau).
M1 của ô (t, s) là run M1 có fold CT giữ ra t mod 4, chỉ lấy ảnh fold t: cùng dữ liệu nguồn với M5 của ô đó.
CI 95%: bootstrap theo bệnh nhân trong từng fold đích, cùng mẫu cho mọi nhánh.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from . import nih_eval as N

T_FOLDS, SEEDS, S_FOLDS = (0, 1, 2, 3, 4), (0, 1, 2), 4
VARIANTS = ("M1", "M5", "M5c", "nullM5")
EFFECT, NULL_MAX, M1_MIN = 0.03, 0.60, 0.65
COLLAPSE = (0.02, 0.98)


def variant_of(args: dict) -> str:
    if args["arm"] == "a0":
        return "nullM1" if args.get("shuffle_labels") else "M1"
    if args.get("shuffle_labels"):
        return "nullM5" if float(args["gamma"]) == 1 else "khác"
    return {1.0: "M5", 0.0: "M5c"}.get(float(args["gamma"]), "khác")


class Cells:
    """cells[nhánh][(t, s)] = điểm theo thứ tự ảnh của fold t (``rows`` đã lọc theo dấu hiệu)."""

    def __init__(self, rows: List[dict], sign: str, cells: Dict[str, Dict[tuple, np.ndarray]], mode: str = "PA"):
        self.cells, self.mode, self.by = cells, mode, {}
        f = np.array([r["fold"] for r in rows])
        for t in T_FOLDS:
            idx = np.where(f == t)[0]
            y = np.array([int(rows[i][sign] == "positive") for i in idx])
            v = np.array([rows[i]["view"] for i in idx])
            p = np.array([rows[i]["patient_id"] for i in idx])
            self.by[t] = {"y": y, "v": v, "pa": v == "PA", "members": [np.where(p == u)[0] for u in np.unique(p)]}

    def full(self):
        return {t: np.arange(len(b["y"])) for t, b in self.by.items()}

    def draw(self, rng):
        return {t: np.concatenate([b["members"][k] for k in rng.integers(0, len(b["members"]), len(b["members"]))]) for t, b in self.by.items()}

    def auc(self, s, t, i) -> float:
        b = self.by[t]
        if self.mode == "PA":
            i = i[b["pa"][i]]
            return N.weighted_auroc(b["y"][i], s[i])
        return N.weighted_auroc(b["y"][i], s[i], N.view_weights(b["v"][i], b["y"][i]))

    def table(self, variant, pick) -> Dict[tuple, float]:
        return {(t, s): self.auc(x, t, pick[t]) for (t, s), x in self.cells[variant].items()}

    def mean(self, variant, pick=None) -> float:
        """Trung bình qua ô (mỗi fold đích có cùng số seed nên mỗi fold có trọng số bằng nhau)."""
        return float(np.mean(list(self.table(variant, pick or self.full()).values())))

    def ci(self, stat: Callable, n: int = 1000, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        v = np.array([stat(self.draw(rng)) for _ in range(n)])
        v = v[np.isfinite(v)]
        return {"point": float(stat(self.full())), "lo": float(np.quantile(v, 0.025)), "hi": float(np.quantile(v, 0.975))}

    def delta(self, a, b, n=1000, seed=0) -> dict:
        return self.ci(lambda p: self.mean(a, p) - self.mean(b, p), n, seed)

    def per_source_fold(self, a, b) -> Dict[int, float]:
        """Δ theo fold CT nguồn g (fold đích t có t mod 4 = g), đúng nghĩa "fold" của PROTOCOL."""
        A, B = self.table(a, self.full()), self.table(b, self.full())
        return {g: float(np.mean([A[c] - B[c] for c in A if c[0] % S_FOLDS == g])) for g in range(S_FOLDS)}


def complete(cells: dict, variant: str) -> bool:
    return set(cells.get(variant, {})) == {(t, s) for t in T_FOLDS for s in SEEDS}


def gate1(m1: float, m1_b0: dict) -> bool:
    """Cổng bước 1: M1 học được trên đích và hơn metadata."""
    return bool(m1 >= M1_MIN and m1_b0["lo"] > 0)


def effect(d: dict) -> str:
    """Phần chỉ cần M1 và M5 (bước 2)."""
    if d["lo"] > -EFFECT and d["hi"] < EFFECT:
        return "không có hiệu quả"
    if d["point"] <= -EFFECT and d["hi"] < 0:
        return "có hại"
    return "chưa rõ"


def verdict(gate_ok: bool, d: dict, per_fold: dict, real_null: dict = None, null_m5: float = float("nan"), d_c: dict = None) -> str:
    """d = Δ(M5 − M1), real_null = Δ(M5 − null M5), d_c = Δ(M5 − M5c)."""
    if not gate_ok:
        return "dừng ở cổng bước 1: không diễn giải thích nghi miền"
    e = effect(d)
    if e != "chưa rõ":
        return e
    if real_null is None or d_c is None or not np.isfinite(null_m5):
        return "chưa hoàn tất: cần bước 3 (M5c, null M5)"
    if null_m5 > NULL_MAX:
        return "không đọc: null M5 > 0,60"
    ok = d["point"] >= EFFECT and d["lo"] > 0 and sum(v >= EFFECT for v in per_fold.values()) >= 3 and real_null["lo"] > 0
    if not ok:
        return "không kết luận"
    return "có hiệu quả, LMMD là nguyên nhân" if d_c["lo"] > 0 else "có hiệu quả, chưa tách được LMMD khỏi BatchNorm"
