"""Chẩn đoán M1 sau huấn luyện (P1-T1 đông đặc): lịch sử epoch, AUROC theo tầng (thiết bị, tuổi) và AdaBN trên checkpoint có sẵn.

TẤT CẢ là mô tả/chẩn đoán SAU KHI thấy số (docs/specs/P1-M1b mục 0): không dùng để chọn checkpoint, không đổi cổng 0,688 của T1.
Phần numpy (không cần torch): ``history_row``, ``history_summary``, ``strata_masks``, ``strata_table``, ``adabn_pair_summary``.
Phần torch: ``adabn_scores`` (cần cls_net.Net).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from . import metrics as Mx
from . import p1_summary as S

AGE_BINS = (("<6m", 0, 6), ("6-12m", 6, 12), ("12-24m", 12, 24), (">=24m", 24, 1e9))
MIN_POS_STRATUM = 15           # tầng ít dương hơn mức này bị đánh dấu "ít ca dương, chỉ mô tả"


# ----------------------------------------------------------------------------------------------- lịch sử epoch
def _spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = a[ok].argsort().argsort().astype(float), b[ok].argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")


def history_row(metrics: dict, ref: float = S.B0_VINDR_UPPER) -> dict:
    """Một dòng cho một run từ ``metrics.json``: epoch chọn, target_val/source_val tại đó, đỉnh target_val, có epoch nào vượt ``ref``."""
    h = [e for e in metrics.get("history", []) if e.get("target_val_auroc") is not None]
    if not h:
        return {}
    tv = np.array([e["target_val_auroc"] for e in h], float)
    sv = np.array([e["source_val_auroc"] for e in h], float)
    ep = np.array([e["epoch"] for e in h])
    best = metrics.get("best_epoch")
    at_best = tv[ep == best][0] if (ep == best).any() else float("nan")
    j = int(np.nanargmax(tv))
    a = metrics.get("args", {})
    return {"fold": a.get("val_fold"), "seed": a.get("seed"), "epochs_run": len(h), "best_epoch": best, "target_val_at_best": float(at_best),
            "target_val_max": float(tv[j]), "target_val_max_epoch": int(ep[j]), "n_epochs_above_ref": int((tv > ref).sum()),
            "corr_source_target": _spearman(sv, tv), "source_val_at_target_max": float(sv[j])}


def history_summary(rows: Sequence[dict], ref: float = S.B0_VINDR_UPPER) -> dict:
    rows = [r for r in rows if r]
    if not rows:
        return {"n_runs": 0}
    g = lambda k: np.array([r[k] for r in rows], float)   # noqa: E731
    return {"n_runs": len(rows), "ref": ref, "mean_best_epoch": float(np.nanmean(g("best_epoch"))),
            "mean_target_val_at_best": float(np.nanmean(g("target_val_at_best"))), "mean_target_val_max": float(np.nanmean(g("target_val_max"))),
            "mean_target_val_max_epoch": float(np.nanmean(g("target_val_max_epoch"))),
            "runs_any_above_ref": int((g("n_epochs_above_ref") > 0).sum()), "mean_corr_source_target": float(np.nanmean(g("corr_source_target"))),
            "reading": ("một số run có epoch vượt ref, nhưng target_val chỉ có vài chục ca dương và đỉnh của nhiều epoch nhiễu luôn lệch lên: chưa đủ để kết luận "
                        "lỗi nằm ở chọn checkpoint; xem thêm tương quan source~target (thấp = source_val không dự báo được đích)"
                        if (g("n_epochs_above_ref") > 0).any() else "không run nào có epoch vượt ref -> vấn đề ở biểu diễn, không ở chọn checkpoint")}


def history_markdown(rows: Sequence[dict], summ: dict) -> str:
    L = ["# Lịch sử epoch của run M1 (chẩn đoán, sau khi thấy số)", "",
         "`target_val` với `--target-fold all` là một phần phân tầng (~10%, vài chục ca dương) NẰM TRONG tập chấm: rất nhiễu và không được dùng để chọn checkpoint.", "",
         "| fold | seed | epoch chạy | epoch chọn | target_val tại epoch chọn | target_val tối đa (epoch) | số epoch > ref | tương quan source~target |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in rows if r), key=lambda r: (r["fold"], r["seed"])):
        L.append(f"| {r['fold']} | {r['seed']} | {r['epochs_run']} | {r['best_epoch']} | {r['target_val_at_best']:.3f} | "
                 f"{r['target_val_max']:.3f} ({r['target_val_max_epoch']}) | {r['n_epochs_above_ref']} | {r['corr_source_target']:.2f} |")
    if summ.get("n_runs"):
        L += ["", f"Trung bình {summ['n_runs']} run: epoch chọn {summ['mean_best_epoch']:.1f}; target_val tại epoch chọn {summ['mean_target_val_at_best']:.3f}; "
              f"đỉnh target_val {summ['mean_target_val_max']:.3f} (epoch ~{summ['mean_target_val_max_epoch']:.0f}); "
              f"{summ['runs_any_above_ref']}/{summ['n_runs']} run có epoch > {summ['ref']}; tương quan Spearman source~target trung bình {summ['mean_corr_source_target']:.2f}.",
              "", f"Đọc: {summ['reading']}."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------- tầng thiết bị / tuổi
def strata_masks(photometric: Sequence[str], age_months: Sequence[float]) -> Dict[str, np.ndarray]:
    ph = np.array([str(p).upper() for p in photometric])
    age = np.asarray(age_months, float)
    m = {"tất cả": np.ones(len(ph), bool), "MONOCHROME1": ph == "MONOCHROME1", "không MONOCHROME1": ph != "MONOCHROME1"}
    for name, lo, hi in AGE_BINS:
        m[f"tuổi {name}"] = (age >= lo) & (age < hi)
    m["tuổi không rõ"] = ~np.isfinite(age)
    return m


def strata_table(y, S_runs: Sequence[np.ndarray], masks: Dict[str, np.ndarray], extra: Dict[str, np.ndarray] = None, n_boot: int = 500, seed: int = 0) -> List[dict]:
    """AUROC trong từng tầng: trung bình theo run (± SD giữa run), AUROC của điểm trung bình theo run + CI bootstrap theo ảnh, và (tùy chọn) của các điểm ``extra``
    (ví dụ B0 metadata) trên CÙNG ảnh. Tầng ít ca dương bị đánh dấu."""
    y = np.asarray(y).astype(int)
    out = []
    mean_s = np.mean(np.stack(S_runs), axis=0)
    for name, m in masks.items():
        npos, nneg = int(y[m].sum()), int((1 - y[m]).sum())
        row = {"stratum": name, "n_pos": npos, "n_neg": nneg, "few_pos": npos < MIN_POS_STRATUM}
        if npos == 0 or nneg == 0:
            out.append(dict(row, m1_mean=float("nan"), m1_sd=float("nan"), m1_avg_score=float("nan"), lo=float("nan"), hi=float("nan")))
            continue
        per = np.array([Mx.auroc(y[m], s[m]) for s in S_runs])
        ym, sm = y[m], mean_s[m]
        b = S.bootstrap(lambda i: Mx.auroc(ym[i], sm[i]), len(ym), n_boot, seed)
        row.update(m1_mean=float(per.mean()), m1_sd=float(per.std(ddof=1)) if len(per) > 1 else float("nan"), m1_avg_score=b["point"], lo=b["lo"], hi=b["hi"])
        for k, v in (extra or {}).items():
            row[k] = Mx.auroc(ym, np.asarray(v)[m])
        out.append(row)
    return out


def strata_markdown(rows: Sequence[dict], extra_names: Sequence[str] = ()) -> str:
    L = ["# M1 theo tầng thiết bị và tuổi (mô tả, sau khi thấy số)", "",
         "Mô tả, KHÔNG đổi cổng 0,688 của T1. Tầng nhỏ (ít ca dương) chỉ để xem hướng. VinDr chia theo ảnh (chưa có patient_id) nên CI có thể hẹp hơn thực tế.", "",
         "| tầng | dương | âm | M1 (TB theo run ± SD) | M1 (điểm TB theo run) [CI 95%] | " + " | ".join(extra_names) + (" | " if extra_names else "") + "ghi chú |",
         "|---|---|---|---|---|" + "---|" * (len(extra_names) + 1)]
    for r in rows:
        ex = " | ".join(f"{r.get(k, float('nan')):.3f}" for k in extra_names)
        L.append(f"| {r['stratum']} | {r['n_pos']} | {r['n_neg']} | {r['m1_mean']:.3f} ± {r['m1_sd']:.3f} | {r['m1_avg_score']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | "
                 + (ex + " | " if extra_names else "") + ("ít ca dương, chỉ mô tả" if r["few_pos"] else "") + " |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------- AdaBN trên checkpoint có sẵn
def adabn_scores(net, x_eval: np.ndarray, x_pool: np.ndarray, state: dict, n: int = 3000, seed: int = 4242):
    """(điểm M1 không thích nghi, điểm AdaBN) trên ``x_eval`` từ checkpoint ``state``; thống kê BatchNorm tính lại trên ``x_pool`` (không nhãn).
    Trọng số giữ nguyên; trạng thái BN của ``net`` được khôi phục sau đó (gọi nhiều lần an toàn)."""
    net.model.load_state_dict(state)
    s0 = net.predict(x_eval)
    net.adapt_bn(x_pool, n=n, seed=seed)
    s1 = net.predict(x_eval)
    net.model.load_state_dict(state)
    return s0, s1


def adabn_pair_summary(runs: Sequence[dict], n_boot: int = 500, seed: int = 0) -> dict:
    """``runs``: dict(run, fold, seed, y, s_m1, s_ada) với CÙNG thứ tự ảnh. Δ = AUROC(AdaBN) - AUROC(M1) ghép cặp.
    Trả Δ theo run, theo fold nguồn (TB qua seed), mức run (``p1_summary.run_level``) và CI bootstrap theo ảnh của Δ TB theo run (cùng lần lấy mẫu lại)."""
    if not runs:
        return {"n_runs": 0}
    y = np.asarray(runs[0]["y"]).astype(int)
    for r in runs:
        if len(r["y"]) != len(y) or not np.array_equal(np.asarray(r["y"]).astype(int), y):
            raise ValueError("các run phải chấm cùng tập ảnh theo cùng thứ tự")
    per = []
    for r in runs:
        a0, a1 = Mx.auroc(y, np.asarray(r["s_m1"])), Mx.auroc(y, np.asarray(r["s_ada"]))
        per.append({"run": r["run"], "fold": r["fold"], "seed": r["seed"], "m1": a0, "adabn": a1, "diff": a1 - a0})
    folds = {}
    for p in per:
        folds.setdefault(p["fold"], []).append(p["diff"])
    by_fold = {f: float(np.mean(v)) for f, v in sorted(folds.items())}
    S0 = [np.asarray(r["s_m1"]) for r in runs]
    S1 = [np.asarray(r["s_ada"]) for r in runs]
    stat = lambda i: float(np.mean([Mx.auroc(y[i], b[i]) - Mx.auroc(y[i], a[i]) for a, b in zip(S0, S1)]))   # noqa: E731
    return {"n_runs": len(runs), "per_run": per, "by_fold": by_fold, "folds_ge_delta": int(sum(v >= S.DELTA_MIN for v in by_fold.values())),
            "mean_m1": float(np.mean([p["m1"] for p in per])), "mean_adabn": float(np.mean([p["adabn"] for p in per])),
            "run_level": S.run_level([p["diff"] for p in per]), "paired_ci": S.bootstrap(stat, len(y), n_boot, seed)}


def adabn_markdown(res: dict) -> str:
    if not res.get("n_runs"):
        return "# AdaBN trên checkpoint M1: không có run\n"
    rl, ci = res["run_level"], res["paired_ci"]
    L = ["# AdaBN trên checkpoint M1 của T1 (THĂM DÒ, sau khi thấy số)", "",
         "KHÔNG phải kết luận M4: cổng M4 (M1 vượt 0,688 và thắng null) chưa mở, không có null AdaBN, thống kê chọn sau khi thấy M1. Chỉ để biết AdaBN có thu hẹp khoảng cách miền hay không.",
         "Pool không nhãn của fold đích k = ảnh của 4 fold đích còn lại; ảnh được chấm không bao giờ nằm trong pool. Cross-fit chia theo ảnh (chưa có patient_id).", "",
         "| run | fold nguồn | seed | M1 | AdaBN | Δ |", "|---|---|---|---|---|---|"]
    for p in sorted(res["per_run"], key=lambda p: (p["fold"], p["seed"])):
        L.append(f"| {p['run']} | {p['fold']} | {p['seed']} | {p['m1']:.3f} | {p['adabn']:.3f} | {p['diff']:+.3f} |")
    L += ["", f"Trung bình {res['n_runs']} run: M1 {res['mean_m1']:.3f}; AdaBN {res['mean_adabn']:.3f}; Δ {ci['point']:+.3f} (CI bootstrap theo ảnh ghép cặp [{ci['lo']:+.3f}, {ci['hi']:+.3f}]).",
          f"Mức run (mô tả): Δ {rl['mean']:+.3f} ± {rl['se']:.3f} [{rl['lo']:+.3f}, {rl['hi']:+.3f}], {rl['n_pos']}/{rl['n']} run dương.",
          "Δ theo fold nguồn (TB qua seed): " + "; ".join(f"fold {f}: {v:+.3f}" for f, v in res["by_fold"].items()) + f" ({res['folds_ge_delta']}/{len(res['by_fold'])} fold >= +{S.DELTA_MIN}; ngưỡng chỉ để tham chiếu)."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------- M1 có bổ sung cho metadata không?
def _logit(p, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def stack_scores(X_meta, y, fold_ids, s_m1, b0_fn) -> np.ndarray:
    """Điểm ghép ngoài-fold: B0 (``b0_fn(X, y, fold_ids)`` = ``b0.b0_crossfit``) trên [metadata, logit(điểm M1)].
    Cột M1 không có thiếu; metadata giữ cách điền thiếu/chỉ báo thiếu của B0. Dùng nhãn đích của các fold khác (như B0), nên so với B0 là công bằng."""
    X = np.asarray(X_meta, float)
    Z = np.column_stack([X, _logit(s_m1)])
    return b0_fn(Z, np.asarray(y, float), np.asarray(fold_ids))


def stack_pair_summary(y, s_base, stacks: Sequence[np.ndarray], controls: Sequence[np.ndarray] = (), n_boot: int = 500, seed: int = 0) -> dict:
    """Δ = AUROC(ghép) - AUROC(B0) ghép cặp theo ảnh, trung bình qua các run M1 (``stacks``: điểm ghép của từng run). ``controls`` = điểm ghép khi cột M1 bị
    hoán vị ngẫu nhiên (đối chứng: Δ phải ~0, nếu không thì phần tăng đến từ chính việc thêm một cột)."""
    y = np.asarray(y).astype(int)
    base = np.asarray(s_base, float)
    St = [np.asarray(s, float) for s in stacks]
    if not St:
        return {"n_runs": 0}
    a_base = Mx.auroc(y, base)
    per = [Mx.auroc(y, s) - a_base for s in St]
    stat = lambda i: float(np.mean([Mx.auroc(y[i], s[i]) - Mx.auroc(y[i], base[i]) for s in St]))   # noqa: E731
    out = {"n_runs": len(St), "b0": a_base, "stack_mean": float(a_base + np.mean(per)), "per_run": per, "run_level": S.run_level(per),
           "paired_ci": S.bootstrap(stat, len(y), n_boot, seed)}
    if controls:
        Cs = [np.asarray(c, float) for c in controls]
        cper = [Mx.auroc(y, c) - a_base for c in Cs]
        cstat = lambda i: float(np.mean([Mx.auroc(y[i], c[i]) - Mx.auroc(y[i], base[i]) for c in Cs]))   # noqa: E731
        out["control"] = {"n_runs": len(Cs), "mean": float(np.mean(cper)), "paired_ci": S.bootstrap(cstat, len(y), n_boot, seed)}
    return out


def stack_markdown(res: dict, b0_name: str = "b0_meta") -> str:
    if not res.get("n_runs"):
        return "# M1 + metadata: không có run\n"
    rl, ci = res["run_level"], res["paired_ci"]
    L = ["# M1 có bổ sung thông tin cho metadata không? (phân tích SAU KHI thấy số, không đổi cổng 0,688)", "",
         f"Ghép = hồi quy logistic ngoài-fold (cùng `crossfit.csv`) trên [{b0_name}, logit điểm M1]; so với {b0_name} một mình. "
         "Cả hai dùng nhãn đích của các fold khác nên cùng điều kiện giám sát; đây là phân tích về BỔ SUNG THÔNG TIN, không phải một biến thể của M1 và không thay thế cổng T1.", "",
         f"- {b0_name} một mình: AUROC {res['b0']:.3f}.",
         f"- {b0_name} + M1 (TB {res['n_runs']} run, mỗi run ghép riêng): {res['stack_mean']:.3f}; Δ {ci['point']:+.3f} (CI bootstrap theo ảnh ghép cặp [{ci['lo']:+.3f}, {ci['hi']:+.3f}]).",
         f"- Mức run (mô tả): Δ {rl['mean']:+.3f} ± {rl['se']:.3f} [{rl['lo']:+.3f}, {rl['hi']:+.3f}], {rl['n_pos']}/{rl['n']} run dương."]
    c = res.get("control")
    if c:
        cc = c["paired_ci"]
        L.append(f"- Đối chứng (cột M1 hoán vị ngẫu nhiên, {c['n_runs']} lần): Δ {cc['point']:+.3f} [{cc['lo']:+.3f}, {cc['hi']:+.3f}]; phải gần 0.")
    L += ["", "Đọc: Δ > 0 với CI không chứa 0 và đối chứng ~0 nghĩa là M1 mang tín hiệu mà metadata không có (bổ sung), dù tự nó thua B0. "
          "Δ ~ 0 nghĩa là M1 không thêm gì ngoài metadata. CI chỉ phản ánh nhiễu ảnh chấm; VinDr chia theo ảnh (chưa có patient_id)."]
    return "\n".join(L) + "\n"


def load_json(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf8"))
