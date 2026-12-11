"""Tổng hợp P1-T5 (numpy): so sánh ghép cặp s / j / null_s theo ảnh và theo cặp (fold, seed), áp quy tắc đăng ký trước
(docs/specs/P1-T5-localization-multitask.md mục 5). Ngưỡng ở đây là các hằng số của đặc tả; đổi chúng nghĩa là đổi đặc tả.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PG_GAIN_OVER_CAM = 0.10      # s hơn CAM
AUROC_GAIN = 0.02            # j hơn c
PG_GAIN_J_OVER_S = 0.05      # j hơn s
AUROC_NONINF, PG_NONINF = -0.02, -0.05
MIN_FOLDS = 3                # trên 4 fold nguồn


def _f(v):
    if v in ("", "None"):
        return float("nan")
    if v in ("True", "False"):                        # train_seg.py ghi hit và hit_center là True/False; bản cũ gọi float(v) trước nên báo lỗi
        return 1.0 if v == "True" else 0.0
    return float(v)


def load_seg_runs(root: Path) -> List[dict]:
    """Các run của train_seg.py: {arm (s, j, null_s hoặc s_dense = s với --dense-hu), fold, seed, auroc, per = {image_id: {hit, hit_center, chance, iou}}}."""
    runs = []
    for mp in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(mp.read_text(encoding="utf8"))
        a = m["args"]
        if a.get("arm") not in ("s", "j", "null_s"):
            continue
        cp, per = mp.parent / "localization_per_image.csv", {}
        if cp.exists():
            with open(cp, encoding="utf8", newline="") as f:
                per = {r["image_id"]: {k: _f(r.get(k, "")) for k in ("hit", "hit_center", "chance", "iou", "enrichment", "enrichment_center")} for r in csv.DictReader(f)}
        arm = "s_dense" if a["arm"] == "s" and a.get("dense_hu") is not None else a["arm"]      # nhánh phụ S-dense (train_seg --dense-hu) KHÔNG được lẫn vào S
        runs.append({"arm": arm, "fold": int(a["val_fold"]), "seed": int(a["seed"]), "auroc": float(m["test"]["auroc"]), "per": per, "run": m["run"]})
    return runs


def load_cls_runs(root: Path) -> List[dict]:
    """Các run phân loại M1 của T1 (nhánh a0, không xáo nhãn, N = tất cả): {arm: 'c', fold, seed, auroc}."""
    out = []
    for mp in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(mp.read_text(encoding="utf8"))
        a = m["args"]
        if a.get("arm") == "a0" and not a.get("shuffle_labels") and not a.get("max_train_cases"):
            out.append({"arm": "c", "fold": int(a["val_fold"]), "seed": int(a["seed"]), "auroc": float(m["test"]["auroc"]), "per": {}, "run": m["run"]})
    return out


def boot_ci(d: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """(trung bình, cận dưới, cận trên 95%) bootstrap theo phần tử của d."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.default_rng(seed)
    bs = d[r.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _matched(ra: List[dict], rb: List[dict]):
    kb = {(r["fold"], r["seed"]): r for r in rb}
    return [(r, kb[(r["fold"], r["seed"])]) for r in ra if (r["fold"], r["seed"]) in kb]


def pointing_vector(runs: List[dict], key: str = "hit", images: Optional[List[str]] = None) -> np.ndarray:
    """Trung bình theo run của chỉ số từng ảnh (ảnh chung của mọi run)."""
    ids = images if images is not None else sorted(set.intersection(*[set(r["per"]) for r in runs]))
    return np.array([np.mean([r["per"][i][key] for r in runs]) for i in ids])


def compare_pointing(ra: List[dict], rb: List[dict], n_boot: int = 2000) -> dict:
    """a - b: pointing game ghép cặp theo ảnh (bootstrap ảnh) và theo fold; chỉ dùng cặp (fold, seed) chung và ảnh chung."""
    pairs = _matched(ra, rb)
    if not pairs:
        return {"n_pairs": 0}
    ids = sorted(set.intersection(*[set(a["per"]) & set(b["per"]) for a, b in pairs]))
    da = np.array([[a["per"][i]["hit"] - b["per"][i]["hit"] for i in ids] for a, b in pairs])      # (n_pairs, n_img)
    mean, lo, hi = boot_ci(da.mean(0), n_boot)
    folds = {f: float(da[[k for k, (a, _) in enumerate(pairs) if a["fold"] == f]].mean()) for f in sorted({a["fold"] for a, _ in pairs})}
    return {"n_pairs": len(pairs), "n_images": len(ids), "diff": mean, "ci95": [lo, hi], "by_fold": folds}


def compare_auroc(ra: List[dict], rb: List[dict], n_boot: int = 2000) -> dict:
    """a - b: AUROC theo cặp (fold, seed); CI bootstrap theo cặp (không phải theo ảnh)."""
    pairs = _matched(ra, rb)
    if not pairs:
        return {"n_pairs": 0}
    d = np.array([a["auroc"] - b["auroc"] for a, b in pairs])
    mean, lo, hi = boot_ci(d, n_boot)
    folds = {f: float(np.mean([x for x, (a, _) in zip(d, pairs) if a["fold"] == f])) for f in sorted({a["fold"] for a, _ in pairs})}
    return {"n_pairs": len(pairs), "diff": mean, "ci95": [lo, hi], "by_fold": folds}


def _folds_ge(c: dict, thr: float) -> int:
    return sum(v >= thr for v in c.get("by_fold", {}).values())


def verdicts(seg: List[dict], cls: List[dict], cam: Optional[Dict[str, float]] = None, n_boot: int = 2000) -> dict:
    """Áp quy tắc mục 5. `cam`: image_id -> pointing hit trung bình của C-CAM (tuỳ chọn; chưa có script sinh ra nó)."""
    by = {k: [r for r in seg if r["arm"] == k] for k in ("s", "j", "null_s")}
    dense = [r for r in seg if r["arm"] == "s_dense"]
    out: dict = {"n_runs": {k: len(v) for k, v in by.items()} | ({"s_dense": len(dense)} if dense else {})}
    if not by["s"] or not all(r["per"] for r in by["s"]):
        return out | {"note": "thiếu run s hoặc localization_per_image.csv"}
    ids = sorted(set.intersection(*[set(r["per"]) for r in by["s"]]))
    hit = pointing_vector(by["s"], "hit", ids)
    cen = pointing_vector(by["s"], "hit_center", ids)
    chance = float(np.mean(pointing_vector(by["s"], "chance", ids)))
    s_ci, c_ci = boot_ci(hit, n_boot), boot_ci(cen, n_boot)
    out["pointing"] = {"s": s_ci, "center_blob": c_ci, "chance_area_fraction": chance}
    best_baseline_hi = max(c_ci[2], chance)
    if any(np.isfinite(d.get("enrichment", float("nan"))) for r in by["s"] for d in r["per"].values()):     # chỉ số phụ mô tả (đăng ký 2026-12-01): không có ngưỡng kết luận
        enr = {}
        for k, rr in (*by.items(), *((("s_dense", dense),) if dense else ())):
            if rr and all(ids[0] in r["per"] for r in rr):
                v = pointing_vector(rr, "enrichment", ids)
                enr[k] = {"median": float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan"), "share_gt1": float(np.nanmean(v > 1)) if np.isfinite(v).any() else float("nan")}
        ec = pointing_vector(by["s"], "enrichment_center", ids)
        enr["center_blob"] = {"median": float(np.nanmedian(ec)) if np.isfinite(ec).any() else float("nan")}
        out["enrichment"] = enr
    sn = compare_pointing(by["s"], by["null_s"], n_boot) if by["null_s"] else {"n_pairs": 0}
    out["s_minus_null"] = sn
    if dense:                                                           # nhánh phụ mô tả (spec mục 5): không ghi đè quy tắc chính
        dn = compare_pointing(dense, by["null_s"], n_boot) if by["null_s"] else {"n_pairs": 0}
        ds = compare_pointing(dense, by["s"], n_boot)
        out["s_dense_minus_s"], out["s_dense_minus_null"] = ds, dn
        out["s_dense_khac_s"] = bool(ds.get("n_pairs") and (ds["ci95"][0] > 0 or ds["ci95"][1] < 0))
    q1a = s_ci[1] > best_baseline_hi and sn.get("n_pairs", 0) > 0 and sn["ci95"][0] > 0
    out["Q1_S_chi_vung_ton_thuong"] = bool(q1a)
    if cam:
        cam_ids = [i for i in ids if i in cam]
        diff = np.array([hit[ids.index(i)] - cam[i] for i in cam_ids])
        m, lo, hi = boot_ci(diff, n_boot)
        out["s_minus_cam"] = {"diff": m, "ci95": [lo, hi]}
        out["Q1_phan_vung_hon_CAM"] = bool(q1a and lo > 0 and m >= PG_GAIN_OVER_CAM)
    else:
        out["Q1_phan_vung_hon_CAM"] = "chưa đánh giá: thiếu pointing game của C-CAM theo ảnh"
    if by["j"]:
        jc = compare_auroc(by["j"], cls, n_boot) if cls else {"n_pairs": 0}
        js = compare_pointing(by["j"], by["s"], n_boot)
        out["j_minus_c_auroc"], out["j_minus_s_pointing"] = jc, js
        if jc.get("n_pairs") and js.get("n_pairs"):
            gain = (jc["ci95"][0] > 0 and jc["diff"] >= AUROC_GAIN and _folds_ge(jc, AUROC_GAIN) >= MIN_FOLDS) or \
                   (js["ci95"][0] > 0 and js["diff"] >= PG_GAIN_J_OVER_S and _folds_ge(js, PG_GAIN_J_OVER_S) >= MIN_FOLDS)
            no_loss = jc["ci95"][0] > AUROC_NONINF and js["ci95"][0] > PG_NONINF
            out["Q2"] = ("da_nhiem_co_ich" if gain and no_loss else "da_nhiem_khong_kem" if no_loss else "hai_mo_hinh_rieng")
            out["Q2_chi_doc_khi_Q1_dat"] = bool(q1a)
        else:
            out["Q2"] = "chưa đánh giá: thiếu cặp (fold, seed) chung với C hoặc S"
    return out
