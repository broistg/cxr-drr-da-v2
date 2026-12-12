"""P1-T6: khoảng cách tuổi của M1 trên NIH ChestX-ray14 (nhi < 18 và người lớn >= 18) [numpy].

Cùng các checkpoint M1 (huấn luyện chỉ trên DRR người lớn) được chấm trên NIH nhi và NIH người lớn; AUROC theo tầng tuổi và tư thế. Giả thuyết đăng ký:
khoảng cách DRR(người lớn) -> CXR nhũ nhi/trẻ em là do TUỔI, nên AUROC của M1 trên cùng nguồn NIH cao hơn ở người lớn và tăng theo tuổi (docs/specs/P1-T6).
Mọi số là mô tả hoặc theo quy tắc của spec P1-T6; không đổi cổng 0,688 của T1. CI bootstrap theo BỆNH NHÂN.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from . import nih_eval as N

AGE_BINS = (("<10", 0, 10), ("10-13", 10, 14), ("14-17", 14, 18), ("18-29", 18, 30), ("30-44", 30, 45), ("45-59", 45, 60), (">=60", 60, 200))
GRAD_BINS = (("<18", 0, 18), ("18-29", 18, 30), ("30-44", 30, 45), ("45-59", 45, 60), (">=60", 60, 200))     # tầng cho Spearman (nhi gộp: ít ca dương PA)
ADULT_AGE = 18.0
MIN_POS = N.MIN_POS_PATIENTS
# quy tắc đăng ký (docs/specs/P1-T6 mục 5), đặt TRƯỚC khi chấm người lớn
DELTA_SUPPORT = 0.05           # AUROC_PA(người lớn) - AUROC_PA(nhi) tối thiểu để "ủng hộ"
DELTA_REJECT = 0.03            # cận trên CI dưới mức này -> "không ủng hộ"
RHO_MIN = 0.6                  # Spearman(thứ tự tầng tuổi, AUROC PA) tối thiểu qua >= 4 tầng đủ ca
MIN_BINS_RHO = 4
NULL_MAX = 0.60                # null người lớn (PA) trên mức này -> không đọc


def read_predictions(path) -> Dict[str, float]:
    """``<run>_predictions.csv`` do eval_nih.py ghi (cột image, patient_id, view, label, score) -> {image: score}."""
    with open(path, encoding="utf8", newline="") as f:
        return {r["image"]: float(r["score"]) for r in csv.DictReader(f)}


def join_rows(manifest_rows: Sequence[dict], sign: str) -> List[dict]:
    """Dòng positive/negative của ``sign`` từ manifest (tuổi, giới, tư thế, bệnh nhân) kèm nhãn y."""
    return [dict(r, y=1 if r[sign] == "positive" else 0) for r in manifest_rows if r[sign] in ("positive", "negative")]


def _auroc(y, s, views, mode: str) -> float:
    y, s, views = np.asarray(y), np.asarray(s, float), np.asarray(views)
    if mode == "PA":
        m = views == "PA"
        return N.weighted_auroc(y[m], s[m]) if m.any() else float("nan")
    return N.weighted_auroc(y, s, N.view_weights(views, y))


def _pos_patients(rows, mask, mode) -> int:
    return len({r["patient_id"] for r, m in zip(rows, mask) if m and r["y"] == 1 and (mode != "PA" or r["view"] == "PA")})


def bin_masks(ages: Sequence[float]) -> Dict[str, np.ndarray]:
    a = np.asarray(ages, float)
    return {name: (a >= lo) & (a < hi) for name, lo, hi in AGE_BINS}


def meta_oof(rows: Sequence[dict], k: int = 5) -> np.ndarray:
    """B0 metadata (tuổi, tuổi^2, giới, AP) ngoài-fold; fold = mã bệnh nhân mod k nên không tách ảnh của một bệnh nhân. Điểm tham chiếu 'đường tắt metadata'."""
    from . import b0 as B
    X = np.array([[r["age"], r["age"] ** 2, 1.0 if r.get("sex") == "F" else 0.0, 1.0 if r["view"] == "AP" else 0.0] for r in rows], float)
    y = np.array([r["y"] for r in rows], float)
    f = np.array([int(r["patient_id"]) % k for r in rows])
    return B.b0_crossfit(X, y, f)


def age_table(rows: Sequence[dict], S_runs: Sequence[np.ndarray], meta: np.ndarray = None, n_boot: int = 500, seed: int = 0, modes=("weighted", "PA")) -> List[dict]:
    """Mỗi (tầng tuổi, chế độ): số dương/bệnh nhân dương, M1 (TB theo run ± SD), M1 (điểm TB theo run) [CI bootstrap theo bệnh nhân], metadata B0 (nếu có)."""
    from . import p1_summary as S
    y = np.array([r["y"] for r in rows])
    views = np.array([r["view"] for r in rows])
    pids = np.array([r["patient_id"] for r in rows])
    mean_s = np.mean(np.stack(S_runs), axis=0)
    out = []
    for name, m in bin_masks([r["age"] for r in rows]).items():
        for mode in modes:
            sel = m & (views == "PA") if mode == "PA" else m
            npos, nneg = int(y[sel].sum()), int((1 - y[sel]).sum())
            row = {"bin": name, "mode": mode, "n_pos": npos, "n_neg": nneg, "pos_patients": _pos_patients(rows, m, mode), "few": False}
            row["few"] = row["pos_patients"] < MIN_POS
            if npos == 0 or nneg == 0:
                out.append(dict(row, m1_mean=float("nan"), m1_sd=float("nan"), m1_avg=float("nan"), lo=float("nan"), hi=float("nan"), meta=float("nan")))
                continue
            per = np.array([_auroc(y[m], s[m], views[m], mode) for s in S_runs])
            idx = np.where(m)[0]
            stat = lambda i, idx=idx, mode=mode: _auroc(y[idx[i]], mean_s[idx[i]], views[idx[i]], mode)   # noqa: E731
            b = S.bootstrap(stat, len(idx), n_boot, seed, groups=pids[idx])
            row.update(m1_mean=float(per.mean()), m1_sd=float(per.std(ddof=1)) if len(per) > 1 else float("nan"), m1_avg=b["point"], lo=b["lo"], hi=b["hi"],
                       meta=float(_auroc(y[m], meta[m], views[m], mode)) if meta is not None else float("nan"))
            out.append(row)
    return out


def _spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1])


def gradient(rows: Sequence[dict], S_runs: Sequence[np.ndarray]) -> dict:
    """Spearman giữa thứ tự tầng tuổi và AUROC PA (điểm TB theo run) trên ``GRAD_BINS`` (nhi gộp một tầng "<18" vì NIH nhi chỉ có ~48 bệnh nhân dương PA),
    chỉ qua các tầng có >= 30 bệnh nhân dương PA. Bảng mô tả chi tiết vẫn dùng ``AGE_BINS``."""
    y = np.array([r["y"] for r in rows])
    views = np.array([r["view"] for r in rows])
    ages = np.array([r["age"] for r in rows], float)
    mean_s = np.mean(np.stack(S_runs), axis=0)
    xs, vs, names = [], [], []
    for i, (name, lo, hi) in enumerate(GRAD_BINS):
        m = (ages >= lo) & (ages < hi)
        if _pos_patients(rows, m, "PA") < MIN_POS:
            continue
        v = _auroc(y[m], mean_s[m], views[m], "PA")
        if np.isfinite(v):
            xs.append(i); vs.append(v); names.append(name)
    rho = _spearman(xs, vs) if len(xs) >= MIN_BINS_RHO else float("nan")
    return {"n_bins": len(xs), "bins": names, "auroc": vs, "rho": rho}


def adult_vs_peds(rows: Sequence[dict], S_runs: Sequence[np.ndarray], n_boot: int = 1000, seed: int = 0, mode: str = "PA") -> dict:
    """Δ = AUROC(người lớn) - AUROC(nhi) của điểm TB theo run, trong chế độ ``mode`` (mặc định PA). Bootstrap theo bệnh nhân, HAI nhóm lấy mẫu lại độc lập.
    Kèm Δ theo từng run (mô tả)."""
    y = np.array([r["y"] for r in rows])
    views = np.array([r["view"] for r in rows])
    pids = np.array([r["patient_id"] for r in rows])
    ad = np.array([r["age"] for r in rows]) >= ADULT_AGE
    mean_s = np.mean(np.stack(S_runs), axis=0)
    members = {}
    for g, m in (("adult", ad), ("peds", ~ad)):
        idx = np.where(m)[0]
        u = np.unique(pids[idx])
        by = {p: idx[pids[idx] == p] for p in u}
        members[g] = (idx, u, by)

    def delta(s, pick):
        out = {}
        for g in ("adult", "peds"):
            i = pick[g]
            out[g] = _auroc(y[i], s[i], views[i], mode)
        return out["adult"] - out["peds"], out["adult"], out["peds"]

    base = {g: members[g][0] for g in members}
    d0, a0, p0 = delta(mean_s, base)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = {g: np.concatenate([members[g][2][members[g][1][k]] for k in rng.integers(0, len(members[g][1]), len(members[g][1]))]) for g in members}
        v = delta(mean_s, pick)[0]
        if np.isfinite(v):
            vals.append(v)
    lo, hi = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if len(vals) >= 20 else (float("nan"), float("nan"))
    per = [delta(s, base)[0] for s in S_runs]
    pos = {g: len({pids[i] for i in members[g][0] if y[i] == 1 and (mode != "PA" or views[i] == "PA")}) for g in members}
    return {"mode": mode, "adult": a0, "peds": p0, "delta": d0, "lo": lo, "hi": hi, "per_run": per, "pos_patients": pos}


PROBE_C = 1.0                  # sửa đổi 1: logistic L2 C = 1 trên đặc trưng ResNet-18 ImageNet đóng băng (chuẩn hoá trên fold huấn luyện)


def probe_oof(X: np.ndarray, y: np.ndarray, folds: np.ndarray, C: float = PROBE_C) -> np.ndarray:
    """Điểm ngoài-fold của logistic (đặc trưng chuẩn hoá bằng thống kê fold huấn luyện). ``folds`` theo bệnh nhân (cột fold của manifest)."""
    from . import probe as Pr
    X, y, folds = np.asarray(X, float), np.asarray(y, float), np.asarray(folds)
    out = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        if len(np.unique(y[tr])) < 2:
            continue
        mu, sd = Pr.standardize_fit(X[tr])
        w, b = Pr.fit_logreg(Pr.standardize(X[tr], mu, sd), y[tr], C)
        out[te] = Pr.predict_logit(Pr.standardize(X[te], mu, sd), w, b)
    return out


def probe_delta(rows: Sequence[dict], feats: np.ndarray) -> dict:
    """Sửa đổi 1 (mục 0a.1): độ khó của bài toán trong từng nhóm. CHỈ ảnh PA; probe cross-fit theo fold bệnh nhân TRONG từng nhóm (nhãn của chính nhóm đó).
    Δ_probe = AUROC_probe(người lớn) − AUROC_probe(nhi). ``feats`` cùng thứ tự ``rows``."""
    y = np.array([r["y"] for r in rows])
    views = np.array([r["view"] for r in rows])
    ad = np.array([r["age"] for r in rows]) >= ADULT_AGE
    folds = np.array([int(r["fold"]) for r in rows])
    res = {}
    for g, m in (("adult", ad), ("peds", ~ad)):
        m = m & (views == "PA")
        s = probe_oof(feats[m], y[m], folds[m])
        ok = np.isfinite(s)
        res[g] = N.weighted_auroc(y[m][ok], s[ok])
    res["delta"] = res["adult"] - res["peds"]
    return res


def verdict(contrast: dict, grad: dict, null_adult_pa: float, delta_probe: float = float("nan")) -> dict:
    """Quy tắc đăng ký (spec P1-T6 mục 5, sửa đổi 1: thêm (f) Δ_M1 − Δ_probe > 0). Trả nhãn và các điều kiện.
    ``delta_probe`` NaN (chưa có probe) thì không bao giờ trả 'ủng hộ'."""
    d, lo, hi = contrast["delta"], contrast["lo"], contrast["hi"]
    enough = min(contrast["pos_patients"].values()) >= MIN_POS
    cond = {"đủ ca (>= 30 bn dương PA mỗi nhóm)": enough, f"Δ >= +{DELTA_SUPPORT:g}": bool(d >= DELTA_SUPPORT), "cận dưới CI > 0": bool(lo > 0),
            f"null người lớn PA <= {NULL_MAX:g}": bool(null_adult_pa <= NULL_MAX) if np.isfinite(null_adult_pa) else False,
            f"Spearman tầng tuổi >= {RHO_MIN:g} (>= {MIN_BINS_RHO} tầng đủ ca)": bool(np.isfinite(grad["rho"]) and grad["rho"] >= RHO_MIN),
            "(f) Δ_M1 − Δ_probe > 0 (probe ImageNet, sửa đổi 1)": bool(np.isfinite(delta_probe) and d - delta_probe > 0)}
    harder = bool(np.isfinite(delta_probe) and delta_probe >= d)
    if not enough:
        label = "không kết luận (thiếu ca dương PA)"
    elif np.isfinite(null_adult_pa) and null_adult_pa > NULL_MAX:
        label = "không đọc (null người lớn quá cao: có đường tắt)"
    elif all(cond.values()):
        label = "ủng hộ giả thuyết khoảng cách tuổi"
    elif np.isfinite(hi) and hi < DELTA_REJECT:
        label = "không ủng hộ (CI loại trừ khoảng cách >= +0,03)"
    elif harder:
        label = "khác biệt về độ khó của bài toán, không quy cho tuổi (Δ_probe ≥ Δ_M1)"
    elif not np.isfinite(delta_probe) and all(v for k, v in cond.items() if not k.startswith("(f)")):
        label = "không kết luận (chưa có probe: không được tuyên bố ủng hộ H1, chỉ mô tả)"
    else:
        label = "không kết luận"
    return {"label": label, "conditions": cond, "delta_probe": delta_probe}


def markdown(table: Sequence[dict], contrast: dict, grad: dict, ver: dict, n_runs: int, n_null: int, null_adult_pa: float, null_peds_pa: float,
             probe: dict = None) -> str:
    f = lambda x: "-" if x is None or not np.isfinite(x) else f"{x:.3f}"   # noqa: E731
    L = ["# P1-T6: M1 theo tuổi trên NIH (nhi + người lớn)", "",
         "Cùng checkpoint M1 (huấn luyện chỉ DRR), chấm NIH nhi và người lớn. CI 95% bootstrap theo bệnh nhân. Quy tắc: spec P1-T6 mục 5 (đăng ký trước khi chấm người lớn). "
         "Cột metadata = B0 (tuổi, tuổi², giới, AP) ngoài-fold trên cùng ảnh.", "",
         "| tầng tuổi | chế độ | dương (ảnh / bn) | âm (ảnh) | M1 (TB theo run ± SD) | M1 (điểm TB) [CI95] | metadata B0 | ghi chú |", "|---|---|---|---|---|---|---|---|"]
    for r in table:
        note = "ít bn dương, chỉ mô tả" if r["few"] else ""
        L.append(f"| {r['bin']} | {'PA' if r['mode'] == 'PA' else 'gộp, trọng số tư thế'} | {r['n_pos']} / {r['pos_patients']} | {r['n_neg']} | "
                 f"{f(r['m1_mean'])} ± {f(r['m1_sd'])} | {f(r['m1_avg'])} [{f(r['lo'])}, {f(r['hi'])}] | {f(r['meta'])} | {note} |")
    pp = contrast["pos_patients"]
    L += ["", "## Đối chiếu chính (PA, điểm TB theo run)", "",
          f"- AUROC PA: người lớn {f(contrast['adult'])}, nhi {f(contrast['peds'])}; Δ (người lớn − nhi) = {contrast['delta']:+.3f} [CI95 {contrast['lo']:+.3f}, {contrast['hi']:+.3f}] "
          f"(bệnh nhân dương PA: người lớn {pp['adult']}, nhi {pp['peds']}).",
          f"- Δ theo từng run (mô tả, {n_runs} run): TB {np.mean(contrast['per_run']):+.3f}, SD {np.std(contrast['per_run'], ddof=1) if len(contrast['per_run']) > 1 else float('nan'):.3f}, "
          f"{sum(d > 0 for d in contrast['per_run'])}/{len(contrast['per_run'])} dương.",
          f"- Gradient: Spearman(thứ tự tầng tuổi, AUROC PA) = {f(grad['rho'])} qua {grad['n_bins']} tầng đủ ca ({', '.join(f'{b} {v:.3f}' for b, v in zip(grad['bins'], grad.get('auroc', []))) or 'không có'}; nhi gộp <18).",
          f"- Null N tất cả ({n_null} run): PA người lớn {f(null_adult_pa)}, nhi {f(null_peds_pa)}.",
          (f"- Probe tham chiếu (ResNet-18 ImageNet đóng băng + logistic C = 1, cross-fit theo bệnh nhân trong từng nhóm, chỉ PA): người lớn {f(probe['adult'])}, "
           f"nhi {f(probe['peds'])}; Δ_probe = {probe['delta']:+.3f}; Δ_M1 − Δ_probe = {contrast['delta'] - probe['delta']:+.3f}." if probe else
           "- Probe tham chiếu: CHƯA có (không được tuyên bố ủng hộ H1)."), "",
          f"## Kết luận theo quy tắc đăng ký: **{ver['label']}**", ""]
    L += [f"- {'ĐẠT' if v else 'chưa đạt'}: {k}" for k, v in ver["conditions"].items()]
    L += ["", "Giới hạn: nhãn NIH do máy rút từ báo cáo; người lớn và nhi khác phổ bệnh, tỉ lệ tư thế, thiết bị và kích thước tổn thương; vì vậy Δ là bằng chứng GIÁN TIẾP "
          "cho vai trò của tuổi, không tách được khỏi các khác biệt đó. Mô tả, không đổi cổng 0,688 của T1."]
    return "\n".join(L) + "\n"
