"""P1-K3 (docs/specs/P1-K3-complementarity-nullinit.md): K3a = ensemble P-K + A-K (bổ sung giữa DRR và X-quang thật), K3b = khởi tạo từ Null-R1 (nhánh AN).

Chỉ numpy. Tái dùng ô, ghép cặp và bootstrap của ``k1``. Mọi ngưỡng ở đây đăng ký trước khi chạy; không đổi sau khi thấy số.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from . import k1

# ---- K3a
ENS_DELTA = 0.01               # Δ trung bình tối thiểu của E_PA so với mỗi ensemble cùng nguồn (E_PP, E_AA)
ENS_FOLDS = 3                  # ... và Δ ≥ ENS_DELTA ở ≥ 3/5 fold đích
# ---- K3b
K3B_DELTA = k1.DELTA_MIN       # A − AN: Δ ≥ +0,03 ở ≥ 3/5 fold đích và CI loại 0


def rank01(x: np.ndarray) -> np.ndarray:
    """Hạng trung bình (xử lý hoà) đưa về (0, 1]; để trộn điểm của hai mạng khác thang mà không phụ thuộc hiệu chuẩn."""
    x = np.asarray(x, float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    avg = upper - (cnt - 1) / 2.0
    return avg[inv] / len(x)


def merge_all(*cell_lists: Sequence[dict]) -> List[dict]:
    """Ghép các danh sách ô (cùng (k, s)) thành ô có mọi cột. Dừng nếu ảnh chấm hoặc bộ ảnh có nhãn (ở các K chung) khác nhau, hoặc thiếu ô."""
    base = {(c["k"], c["s"]): c for c in cell_lists[0]}
    out = {key: {"k": c["k"], "s": c["s"], "ids": c["ids"], "y": c["y"], "photometric": c["photometric"], "scores": dict(c["scores"]),
                 "meta": {**c["meta"], "loss_ok": dict(c["meta"].get("loss_ok", {}))}} for key, c in base.items()}
    for cl in cell_lists[1:]:
        for c in cl:
            key = (c["k"], c["s"])
            if key not in out:
                raise ValueError(f"ô k{key[0]} s{key[1]} không có trong danh sách đầu")
            b = out[key]
            if not np.array_equal(b["ids"], c["ids"]):
                raise ValueError(f"ô k{key[0]} s{key[1]}: các nguồn chấm tập ảnh khác nhau")
            l1, l2 = b["meta"].get("labeled_ids", {}), c["meta"].get("labeled_ids", {})
            if not (set(l1) & set(l2)):
                raise ValueError(f"ô k{key[0]} s{key[1]}: không có K chung để kiểm bộ nhãn")
            for kl in set(l1) & set(l2):
                if list(l1[kl]) != list(l2[kl]):
                    raise ValueError(f"ô k{key[0]} s{key[1]} K={kl}: bộ ảnh có nhãn khác nhau (không ghép cặp được)")
            dup = set(b["scores"]) & set(c["scores"])
            for d in dup:
                if not np.allclose(b["scores"][d], c["scores"][d]):
                    raise ValueError(f"ô k{key[0]} s{key[1]}: cột {d} khác nhau giữa các nguồn")
            b["scores"].update(c["scores"])
            b["meta"]["loss_ok"].update(c["meta"].get("loss_ok", {}))
    return [out[k] for k in sorted(out)]


def add_ensembles(cells: List[dict], ks: Sequence = k1.K_VALUES, seeds: Sequence[int] = k1.SEEDS) -> None:
    """Thêm cột ensemble (trung bình hạng) vào từng ô, tại chỗ, cho mỗi K có đủ cột:
      EPA_K = (P_K seed s + A_K seed s)/2          (hai nguồn khác nhau)
      EPP_K = (P_K seed s + P_K seed s+1 mod 3)/2  (cùng nguồn DRR, hai seed: kiểm chứng đây không chỉ là giảm phương sai)
      EAA_K = tương tự với A.
    Ô mà seed s+1 không có (chạy chưa đủ) thì bỏ EPP/EAA của ô đó."""
    by = {(c["k"], c["s"]): c for c in cells}
    seeds = list(seeds)
    for c in cells:
        nxt = seeds[(seeds.index(c["s"]) + 1) % len(seeds)] if c["s"] in seeds else None
        o = by.get((c["k"], nxt))
        for K in ks:
            p, a_ = k1.col("P", K), k1.col("A", K)
            if p in c["scores"] and a_ in c["scores"]:
                c["scores"][f"EPA_{k1.k_label(K)}"] = (rank01(c["scores"][p]) + rank01(c["scores"][a_])) / 2
            if o is not None and nxt != c["s"]:
                if p in c["scores"] and p in o["scores"]:
                    c["scores"][f"EPP_{k1.k_label(K)}"] = (rank01(c["scores"][p]) + rank01(o["scores"][p])) / 2
                if a_ in c["scores"] and a_ in o["scores"]:
                    c["scores"][f"EAA_{k1.k_label(K)}"] = (rank01(c["scores"][a_]) + rank01(o["scores"][a_])) / 2


def add_ensembles_fair(cells: List[dict], ks: Sequence = k1.K_VALUES) -> None:
    """K3a2: đối chứng CÔNG BẰNG. Cùng ô (cùng bộ K nhãn, cùng chuỗi batch), chỉ khác checkpoint khởi tạo:
      EPA_K  = (P_K + A_K)/2     (hai nguồn)
      EPP2_K = (P_K + P2_K)/2    (cùng nguồn DRR, khởi tạo M1 seed khác)
      EAA2_K = (A_K + A2_K)/2    (cùng nguồn thật, khởi tạo R1 seed khác)
    Cột thiếu thì bỏ. Không đụng cột EPP/EAA của bản K3a gốc."""
    for c in cells:
        for K in ks:
            kl = k1.k_label(K)
            p, a_, p2, a2 = k1.col("P", K), k1.col("A", K), k1.col("P2", K), k1.col("A2", K)
            sc = c["scores"]
            if p in sc and a_ in sc:
                sc[f"EPA_{kl}"] = (rank01(sc[p]) + rank01(sc[a_])) / 2
            if p in sc and p2 in sc:
                sc[f"EPP2_{kl}"] = (rank01(sc[p]) + rank01(sc[p2])) / 2
            if a_ in sc and a2 in sc:
                sc[f"EAA2_{kl}"] = (rank01(sc[a_]) + rank01(sc[a2])) / 2


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rank01(a), rank01(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def verdict_k3a(d: Dict[str, dict], losses_ok: bool = True) -> dict:
    """Luật K3a ở K = 20. ``d["PP"]`` = paired_delta(EPA, EPP), ``d["AA"]`` = paired_delta(EPA, EAA)."""
    def ok(v):
        return bool(v.get("n") and v.get("lo", -1) > 0 and v.get("delta", -1) >= ENS_DELTA
                    and sum(x >= ENS_DELTA for x in v.get("by_fold", {}).values()) >= ENS_FOLDS)
    cond = {f"E_PA − E_PP: cận dưới CI > 0, Δ ≥ +{ENS_DELTA:.2f}, ≥ {ENS_FOLDS}/5 fold Δ ≥ +{ENS_DELTA:.2f}": ok(d.get("PP", {})),
            f"E_PA − E_AA: cận dưới CI > 0, Δ ≥ +{ENS_DELTA:.2f}, ≥ {ENS_FOLDS}/5 fold Δ ≥ +{ENS_DELTA:.2f}": ok(d.get("AA", {}))}
    if not losses_ok:
        label = "không đọc (loss tinh chỉnh không giảm: lỗi)"
    elif not (d.get("PP", {}).get("n") and d.get("AA", {}).get("n")):
        label = "chưa đủ dữ liệu (thiếu P-K, A-K hoặc ensemble cùng nguồn)"
    elif all(cond.values()):
        label = "DRR và X-quang thật bổ sung cho nhau (E_PA hơn cả hai ensemble cùng nguồn)"
    elif d["PP"].get("hi", 1) < 0 or d["AA"].get("hi", 1) < 0:
        label = "không bổ sung (E_PA kém hơn ensemble cùng nguồn)"
    else:
        label = "không kết luận (E_PA không vượt rõ ensemble cùng nguồn: đa dạng nguồn chưa chứng minh)"
    return {"label": label, "conditions": cond}


def verdict_k3b(d: Dict[str, dict], losses_ok: bool, t_all: float) -> dict:
    """Luật K3b ở K = 20. ``d["A_AN"]`` = paired_delta(A, AN) (nhãn R1 có ích?), ``d["AN_T"]`` = paired_delta(AN, T) (khởi tạo ảnh thật không nhãn có ích?),
    ``d["AN_N"]`` = paired_delta(AN, N) (mô tả: Null-R1 so với null DRR)."""
    an, nt = d.get("A_AN", {}), d.get("AN_T", {})
    c1 = bool(an.get("lo", -1) > 0 and an.get("delta", -1) >= K3B_DELTA and sum(x >= K3B_DELTA for x in an.get("by_fold", {}).values()) >= k1.FOLDS_MIN)
    c2 = bool(nt.get("lo", -1) > 0)
    cond = {"nhãn R1 có ích: A − AN CI loại 0, Δ ≥ +0,03, ≥ 3/5 fold": c1, "khởi tạo Null-R1 hơn ImageNet: AN − T cận dưới CI > 0": c2}
    if not losses_ok:
        label = "không đọc (loss AN-K không giảm: lỗi)"
    elif np.isfinite(t_all) and t_all < k1.NOREAD_MAX:
        label = "không đọc (T-K ở K = tất cả < 0,60)"
    elif not an.get("n"):
        label = "chưa đủ dữ liệu (thiếu AN-K hoặc A-K)"
    elif c1 and not c2:
        label = "nhãn thật của R1 là phần đóng góp (Null-R1 không hơn ImageNet)"
    elif c1 and c2:
        label = "cả nhãn thật lẫn ảnh thật không nhãn đều góp (Null-R1 hơn ImageNet, R1 còn hơn Null-R1)"
    elif c2 and not c1:
        label = "lợi ích khởi tạo không đến từ nhãn R1 (Null-R1 hơn ImageNet, R1 không hơn Null-R1): thống kê ảnh/tiền tinh chỉnh, không phải dấu hiệu"
    else:
        label = "không kết luận"
    return {"label": label, "conditions": cond, "t_all": t_all}
