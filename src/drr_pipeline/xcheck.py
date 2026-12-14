"""P1-X1: ba phép kiểm bổ sung cho mạch lý luận (docs/specs/P1-X1-controls.md). Phần numpy (không cần torch).

  X1a  đối chứng NIH nhi: probe ImageNet đóng băng (cross-fit theo fold bệnh nhân), metadata, và "M1 có bổ sung cho metadata không" (stack, có đối chứng hoán vị);
  X1b  đặc hiệu giữa các dấu hiệu: mô hình dấu hiệu A có tách ca dương A với ca dương B (cùng tư thế) không;
  X1c  gộp kết quả che hộp (scripts/diag/occlusion.py) qua 12 run M1 và 12 run null.
Mọi chỉ số AUROC của NIH nhi dùng TRỌNG SỐ TƯ THẾ như T1/T3 (nih_eval.view_weights); CI bootstrap theo BỆNH NHÂN, lấy lại trọng số trong từng lần.
Quy tắc đọc đăng ký ở docs/specs/P1-X1-controls.md; không đổi sau khi thấy số.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import k1
from . import nih_eval as N

MIN_PATIENTS = 30            # nhóm dương có ít bệnh nhân hơn: không kết luận (như T1/T3)
EQ = 0.02                    # |Δ| nhỏ hơn mức này coi là "không khác" ở đối chứng hoán vị (X1a)
SPEC_MIN = 0.5               # X1b: cận dưới CI của AUROC (A-only so với B-only) phải > 0,5
OCC_RUNS_MIN = 9             # X1c: số run M1 (trên 12) có chênh true − swapped dương và CI dưới > 0
OCC_NULL_MAX = 3             # X1c: số run null (trên 12) được phép thoả điều kiện trên


# ---------------------------------------------------------------------------------------------- tiện ích
def logit(p, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def pose_auroc(y, s, views) -> float:
    y = np.asarray(y).astype(int)
    return N.weighted_auroc(y, np.asarray(s, float), N.view_weights(np.asarray(views), y))


def meta_features(rows: Sequence[dict]) -> np.ndarray:
    """[tuổi, tuổi², nữ, AP] như nih_shortcut_check."""
    return np.array([[r["age"], r["age"] ** 2, 1.0 if r["sex"] == "F" else 0.0, 1.0 if r["view"] == "AP" else 0.0] for r in rows], float)


def crossfit(X: np.ndarray, y: np.ndarray, folds: np.ndarray, C: float = k1.LOGREG_C) -> np.ndarray:
    """Điểm logistic L2 ngoài-fold: học trên mọi fold khác, chấm fold này (fold = cột `fold` của manifest, chia theo bệnh nhân)."""
    X, y, folds = np.asarray(X, float), np.asarray(y).astype(int), np.asarray(folds)
    out = np.zeros(len(y))
    for f in sorted(set(folds.tolist())):
        te = folds == f
        out[te] = k1.logreg_scores(X[~te], y[~te], [X[te]], C=C)[0]
    return out


def _resamples(pids: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    uniq = np.unique(pids)
    idx = {p: np.where(pids == p)[0] for p in uniq}
    for _ in range(n_boot):
        yield np.concatenate([idx[p] for p in rng.choice(uniq, len(uniq))])


def boot_scores(y, views, pids, scores: Dict[str, np.ndarray], pairs: Sequence[Tuple[str, str]] = (), n_boot: int = 1000, seed: int = 0) -> dict:
    """AUROC trọng số tư thế của từng cột điểm và Δ ghép cặp cho các cặp (a, b), CI 95% bootstrap theo bệnh nhân (cùng mẫu cho mọi cột)."""
    y, views, pids = np.asarray(y).astype(int), np.asarray(views), np.asarray(pids)
    point = {k: pose_auroc(y, s, views) for k, s in scores.items()}
    dpoint = {f"{a} − {b}": point[a] - point[b] for a, b in pairs}
    bs = {k: [] for k in scores}
    bd = {k: [] for k in dpoint}
    for pick in _resamples(pids, n_boot, seed):
        yy = y[pick]
        if not (0 < yy.sum() < len(yy)):
            continue
        cur = {k: pose_auroc(yy, s[pick], views[pick]) for k, s in scores.items()}
        for k, v in cur.items():
            bs[k].append(v)
        for a, b in pairs:
            bd[f"{a} − {b}"].append(cur[a] - cur[b])

    def ci(v):
        v = [x for x in v if np.isfinite(x)]
        return (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) >= 20 else (float("nan"), float("nan"))
    return {"auroc": point, "ci": {k: ci(v) for k, v in bs.items()},
            "delta": {k: {"delta": dpoint[k], "lo": ci(bd[k])[0], "hi": ci(bd[k])[1]} for k in dpoint}}


X1_SIGNS = ("pleural_effusion", "consolidation")


def x1_union_rows(rows: Sequence[dict], signs: Sequence[str] = X1_SIGNS) -> List[dict]:
    """Ảnh NIH nhi (tuổi < 18) dương ít nhất một dấu hiệu, hoặc âm ("No Finding") với mọi dấu hiệu, theo thứ tự manifest. Dùng chung cho cache X1 và đặc trưng ImageNet
    (cache dùng chung `x256.npz` của eval_nih bị ghi đè theo dấu hiệu chấm gần nhất nên KHÔNG dùng cho X1)."""
    return [r for r in rows if r["age"] < 18.0 and (any(r[s] == "positive" for s in signs) or all(r[s] == "negative" for s in signs))]


# ---------------------------------------------------------------------------------------------- X1a
def controls_x1a(rows: Sequence[dict], sign: str, m1_logit: np.ndarray, feats: Optional[np.ndarray], n_boot: int = 1000, seed: int = 0) -> dict:
    """rows = nih_eval.select(manifest, sign, 18); m1_logit = logit TB các run M1 cho đúng các ảnh đó; feats = đặc trưng ImageNet (n, 512) cùng thứ tự hoặc None."""
    y = np.array([1 if r[sign] == "positive" else 0 for r in rows])
    views = np.array([r["view"] for r in rows])
    pids = np.array([r["patient_id"] for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    M = meta_features(rows)
    rng = np.random.default_rng(seed)
    sc = {"M1": np.asarray(m1_logit, float)}
    sc["META"] = crossfit(M, y, folds)
    sc["STACK"] = crossfit(np.c_[M, sc["M1"]], y, folds)
    sc["STACK_perm"] = crossfit(np.c_[M, rng.permutation(sc["M1"])], y, folds)           # đối chứng: điểm M1 bị hoán vị (Δ phải ~ 0)
    pairs = [("STACK", "META"), ("STACK_perm", "META")]
    if feats is not None:
        sc["PROBE"] = crossfit(feats, y, folds)
        sc["PROBE+META"] = crossfit(np.c_[feats, M], y, folds)
        pairs += [("M1", "PROBE"), ("PROBE+META", "META")]
    res = boot_scores(y, views, pids, sc, pairs, n_boot, seed)
    pos_pat = {"all": len(set(pids[y == 1])), "PA": len(set(pids[(y == 1) & (views == "PA")])), "AP": len(set(pids[(y == 1) & (views == "AP")]))}
    res.update({"sign": sign, "n_images": int(len(y)), "n_pos_images": int(y.sum()), "pos_patients": pos_pat, "n_boot": n_boot})
    res["verdict"] = verdict_x1a(res)
    return res


def verdict_x1a(res: dict) -> dict:
    """Luật spec X1 mục 2 (đăng ký trước). Đọc: (i) M1 bổ sung cho metadata?; (ii) M1 so với probe (mô tả mốc độ khó)."""
    d = res["delta"]
    st, perm = d.get("STACK − META", {}), d.get("STACK_perm − META", {})
    flags = []
    if res["pos_patients"]["all"] < N.MIN_POS_PATIENTS:
        flags.append("ít bệnh nhân dương: không kết luận")
    adds = bool(st.get("lo", -1) > 0 and abs(perm.get("delta", 1)) < EQ)
    perm_ok = bool(abs(perm.get("delta", 1)) < EQ)
    if flags:
        label = "không kết luận"
    elif adds:
        label = "M1 bổ sung cho metadata"
    elif not perm_ok:
        label = "không đọc (đối chứng hoán vị lệch: kiểm lỗi)"
    elif st.get("hi", 1) < EQ:
        label = "M1 không bổ sung cho metadata"
    else:
        label = "không kết luận"
    probe = d.get("M1 − PROBE")
    probe_txt = None
    if probe:
        probe_txt = ("M1 hơn probe ImageNet có nhãn NIH (cận dưới CI > 0)" if probe["lo"] > 0 else
                     "probe ImageNet có nhãn NIH hơn M1 (cận trên CI < 0)" if probe["hi"] < 0 else "M1 và probe không tách được")
    return {"label": label, "probe": probe_txt, "flags": flags}


# ---------------------------------------------------------------------------------------------- X1b
def specificity_groups(rows: Sequence[dict], a: str, b: str) -> Dict[str, np.ndarray]:
    """Chỉ số (trong rows) của: A-only (dương A, B không dương), B-only (dương B, A không dương), normal (nhãn âm cả hai = chỉ No Finding)."""
    ia = np.array([r[a] == "positive" and r[b] != "positive" for r in rows])
    ib = np.array([r[b] == "positive" and r[a] != "positive" for r in rows])
    inorm = np.array([r[a] == "negative" and r[b] == "negative" for r in rows])
    return {"A_only": ia, "B_only": ib, "normal": inorm}


def specificity_matrix(rows: Sequence[dict], scores_by_sign: Dict[str, np.ndarray], a: str, b: str, n_boot: int = 1000, seed: int = 0) -> dict:
    """Với mô hình của a và của b: AUROC (A-only so với B-only) trọng số tư thế (đặc hiệu), và AUROC so với normal cho từng nhóm (mô tả)."""
    g = specificity_groups(rows, a, b)
    views = np.array([r["view"] for r in rows])
    pids = np.array([r["patient_id"] for r in rows])
    out = {"n": {k: int(v.sum()) for k, v in g.items()},
           "patients": {k: len(set(pids[v])) for k, v in g.items()}, "models": {}}
    for model, s in scores_by_sign.items():
        s = np.asarray(s, float)
        res = {}
        for name, (pos, neg) in {"A_only_vs_B_only": ("A_only", "B_only"), "A_only_vs_normal": ("A_only", "normal"), "B_only_vs_normal": ("B_only", "normal")}.items():
            m = g[pos] | g[neg]
            y = g[pos][m].astype(int)
            if y.sum() == 0 or y.sum() == len(y):
                res[name] = {"auroc": float("nan"), "lo": float("nan"), "hi": float("nan")}
                continue
            b_ = boot_scores(y, views[m], pids[m], {"s": s[m]}, (), n_boot, seed)
            res[name] = {"auroc": b_["auroc"]["s"], "lo": b_["ci"]["s"][0], "hi": b_["ci"]["s"][1]}
        out["models"][model] = res
    return out


def verdict_x1b(mat: dict, model_a: str, model_b: str) -> dict:
    """Luật spec X1 mục 3: đặc hiệu khi CẢ HAI mô hình tách ca dương dấu hiệu của mình khỏi ca dương dấu hiệu kia (cận dưới CI > 0,5; mô hình b theo hướng ngược lại)."""
    pat = mat["patients"]
    if min(pat["A_only"], pat["B_only"]) < MIN_PATIENTS:
        return {"label": "không kết luận (một nhóm dương có < 30 bệnh nhân)", "conditions": {}}
    ma = mat["models"][model_a]["A_only_vs_B_only"]
    mb = mat["models"][model_b]["A_only_vs_B_only"]          # mô hình b: A-only so với B-only; đặc hiệu nếu điểm của b CAO ở B-only -> AUROC của b < 0,5
    cond = {f"mô hình {model_a}: A-only so với B-only, cận dưới CI > 0,5": bool(ma["lo"] > SPEC_MIN),
            f"mô hình {model_b}: B-only so với A-only, cận trên CI (A-only so với B-only) < 0,5": bool(mb["hi"] < SPEC_MIN)}
    vals = list(cond.values())
    if all(vals):
        label = "đặc hiệu theo dấu hiệu (cả hai hướng)"
    elif not any(vals):
        label = "không đặc hiệu (cả hai mô hình không tách hai dấu hiệu)"
    else:
        label = "đặc hiệu một chiều"
    return {"label": label, "conditions": cond}


# ---------------------------------------------------------------------------------------------- X1c
def occlusion_aggregate(real: Sequence[dict], null: Sequence[dict]) -> dict:
    """Gộp ``occlusion_summary.json`` của các run M1 (real) và null: số run có chênh (hộp thật − hộp hoán đổi) > 0 với CI dưới > 0, TB chênh, chênh vùng dưới/trên.

    Luật spec X1 mục 4: 'điểm dựa vào vùng tổn thương' khi ≥ 9/12 run M1 thoả và null ≤ 3/12 run thoả; 'không dựa' khi ≤ 3/12 run M1 thoả."""
    def per_run(res):
        o = res["box_occlusion"]
        sw, rd = o["true_vs_swapped"], o["true_vs_random"]
        rm = res["region_masking"]
        return {"n_images": o["n_images"], "swap_diff": sw["mean_paired_difference"], "swap_lo": sw["ci95"][0], "swap_hi": sw["ci95"][1],
                "rand_diff": rd["mean_paired_difference"], "rand_lo": rd["ci95"][0],
                "swap_pass": bool(sw["mean_paired_difference"] > 0 and sw["ci95"][0] > 0),
                "bottom_drop": rm["auroc_original"] - rm["auroc_bottom_masked"], "top_drop": rm["auroc_original"] - rm["auroc_top_masked"]}

    def agg(rs):
        rows = [per_run(r) for r in rs]
        if not rows:
            return {"n_runs": 0}
        return {"n_runs": len(rows), "n_pass": int(sum(r["swap_pass"] for r in rows)), "swap_diff_mean": float(np.mean([r["swap_diff"] for r in rows])),
                "swap_diff_sd": float(np.std([r["swap_diff"] for r in rows], ddof=1)) if len(rows) > 1 else float("nan"),
                "rand_diff_mean": float(np.mean([r["rand_diff"] for r in rows])), "n_images": rows[0]["n_images"],
                "bottom_drop_mean": float(np.mean([r["bottom_drop"] for r in rows])), "top_drop_mean": float(np.mean([r["top_drop"] for r in rows])), "runs": rows}
    R, Nl = agg(real), agg(null)
    if R["n_runs"] != 12:
        label = f"không áp dụng luật: cần đúng 12 run M1 đã đăng ký (seed 0-2), có {R['n_runs']}: chỉ mô tả"
    elif Nl["n_runs"] not in (0, 12):
        label = f"không áp dụng luật: cần đúng 12 run null đã đăng ký, có {Nl['n_runs']}: chỉ mô tả"
    elif R["n_images"] < MIN_PATIENTS:
        label = "không kết luận (ít ảnh dương có hộp)"
    elif R["n_pass"] >= OCC_RUNS_MIN and (Nl["n_runs"] == 0 or Nl["n_pass"] <= OCC_NULL_MAX):
        label = "điểm dựa vào vùng tổn thương"
    elif R["n_pass"] <= 12 - OCC_RUNS_MIN:
        label = "điểm không dựa vào vùng tổn thương (hộp thật không hơn hộp hoán đổi)"
    else:
        label = "không kết luận"
    return {"label": label, "real": R, "null": Nl}
