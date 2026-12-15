"""M8 fixed K-label plans, logistic probes and paired fold bootstrap (CPU)."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import k1, m7, metrics, probe, target_crossfit as TC

KS = (10, 20, 40, "all")
FOLDS = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)
COLUMNS = ("R_10", "R_20", "R_40", "R_all", "Rnull_20")


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def build_plans(manifest, fold_of, annotations, classes, folds=FOLDS, seeds=SEEDS, ks=KS):
    """Preserve manifest order EXACTLY as train_k1.py, including train_labeled order."""
    plans = []
    for fold in folds:
        split = TC.split_for_fold(manifest, fold_of, annotations, classes, fold, seed=k1.SPLIT_SEED)
        ids = {name: [r["image_id"] for r in split[name]] for name in ("eval", "val", "train_labeled")}
        if any(set(ids[a]) & set(ids[b]) for a, b in [("eval", "val"), ("eval", "train_labeled"), ("val", "train_labeled")]):
            raise ValueError("ID train/val/eval giao nhau.")
        y = np.array([int(r["role"] == "positive") for r in split["train_labeled"]])
        ye = [int(r["role"] == "positive") for r in split["eval"]]
        yv = [int(r["role"] == "positive") for r in split["val"]]
        if set(ye) != {0, 1} or set(yv) != {0, 1}:
            raise ValueError("Fold đánh giá/val thiếu một lớp.")
        for seed in seeds:
            labeled = {}
            for K in ks:
                idx = k1.select_labeled(y, fold, seed, K)
                yy = y[idx]
                if int((yy == 0).sum()) != 3 * int(yy.sum()):
                    raise ValueError("Bộ nhãn không đúng tỷ lệ K dương + 3K âm.")
                labeled[k1.k_label(K)] = dict(ids=[ids["train_labeled"][i] for i in idx], y=yy.tolist())
            plans.append(dict(k=int(fold), s=int(seed), eval_ids=ids["eval"], y_eval=ye,
                              val_ids=ids["val"], y_val=yv, labeled=labeled))
    return plans


def null_labels(y, fold, seed):
    return np.random.default_rng([20261213, fold, seed, 20]).permutation(y)


def checked_features(x):
    x = np.asarray(x)
    if x.ndim != 2 or not len(x) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Đặc trưng phải là ma trận FP32 hữu hạn, không rỗng.")
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Đặc trưng có chuẩn 0 hoặc không hữu hạn.")
    return x


def fit_probe(Xtr, y, Xeval, Xval):
    checked_features(Xtr)
    checked_features(Xeval)
    checked_features(Xval)
    y = np.asarray(y, float)
    if len(y) != len(Xtr) or set(y) != {0., 1.}:
        raise ValueError("Nhãn học không hợp lệ.")
    scores, fit = k1.logreg_scores(Xtr, y, [Xeval, Xval], C=1., return_fit=True)
    z = probe.standardize(np.asarray(Xtr, float), fit["mu"], fit["sd"])
    residual = probe.sigmoid(z @ fit["w"] + fit["b"]) - y
    grad = np.r_[z.T @ residual + fit["w"], residual.sum() + 1e-8 * fit["b"]]
    error = float(np.linalg.norm(grad) / max(1, len(y)))
    # Numerical completion check only; no validation/test metric is used to select a fit.
    if not np.isfinite(error) or error > 1e-5 or not all(np.isfinite(s).all() for s in scores):
        raise ValueError(f"Logistic chưa hội tụ hoặc điểm lỗi (normalized gradient={error:.3g}).")
    return scores, fit, error


def fit_cell(plan, feature_ids, features):
    checked_features(features)
    feature_ids = list(feature_ids)
    if len(set(feature_ids)) != len(feature_ids) or len(feature_ids) != len(features):
        raise ValueError("ID đặc trưng trùng hoặc không khớp số hàng.")
    idx = {i: n for n, i in enumerate(feature_ids)}
    def take(ids):
        if any(i not in idx for i in ids):
            raise ValueError("Cache thiếu ID cần cho ô thí nghiệm.")
        return features[[idx[i] for i in ids]]
    ev, val = take(plan["eval_ids"]), take(plan["val_ids"])
    scores, val_scores, fits, info = {}, {}, {}, {}
    for K, entry in plan["labeled"].items():
        col = "R_" + K
        (scores[col], val_scores[col]), fits[col], err = fit_probe(take(entry["ids"]), entry["y"], ev, val)
        info[col] = {"normalized_gradient": err}
        if K == "20":
            yy = null_labels(entry["y"], plan["k"], plan["s"])
            col = "Rnull_20"
            (scores[col], val_scores[col]), fits[col], err = fit_probe(take(entry["ids"]), yy, ev, val)
            info[col] = {"normalized_gradient": err, "null_seed": [20261213, plan["k"], plan["s"], 20],
                         "null_labels": yy.tolist(), "labeled_ids": entry["ids"]}
    if set(scores) != set(COLUMNS):
        raise ValueError("Ô M8 thiếu cấu hình R-K hoặc null.")
    ye, yv = np.array(plan["y_eval"]), np.array(plan["y_val"])
    stats = {}
    for c in scores:
        threshold = metrics.threshold_at_specificity(yv, val_scores[c], .9)
        stats[c] = {**m7.point_metrics(ye, scores[c]), "threshold_from_val": threshold,
                    "sensitivity": metrics.sensitivity_at_threshold(ye, scores[c], threshold),
                    "specificity": float(np.mean(scores[c][ye == 0] <= threshold))}
    cell = dict(k=plan["k"], s=plan["s"], ids=np.array(plan["eval_ids"]), y=ye, scores=scores)
    return cell, val_scores, fits, dict(metrics=stats, fit_info=info)


def validate_cells(cells, folds=FOLDS, seeds=SEEDS):
    want = {(k, s) for k in folds for s in seeds}
    have = [(c["k"], c["s"]) for c in cells]
    if len(set(have)) != len(have) or set(have) != want:
        raise ValueError("Chưa đủ ô thí nghiệm hoặc có ô trùng; không tổng hợp tập con.")
    seen = set()
    for k in folds:
        ref = next(c for c in cells if c["k"] == k)
        if len(set(ref["ids"])) != len(ref["ids"]) or seen & set(ref["ids"]):
            raise ValueError("Ảnh đánh giá trùng trong/giữa các fold.")
        seen.update(ref["ids"])
        if set(ref["y"]) != {0, 1}:
            raise ValueError("Fold thiếu một lớp.")
        for c in (c for c in cells if c["k"] == k):
            if not np.array_equal(c["ids"], ref["ids"]) or not np.array_equal(c["y"], ref["y"]):
                raise ValueError("Các seed cùng fold phải có cùng ID, thứ tự và nhãn.")
            if set(c["scores"]) != set(COLUMNS):
                raise ValueError("Thiếu cột dự đoán.")
            if any(np.asarray(s).shape != np.asarray(c["y"]).shape or not np.isfinite(s).all()
                   for s in c["scores"].values()):
                raise ValueError("Điểm dự đoán không hợp lệ.")


def summarize(cells, n_boot=1000, seed=0, folds=FOLDS, seeds=SEEDS):
    validate_cells(cells, folds, seeds)
    # Stable ordering also makes bootstrap draws independent of directory enumeration order.
    cells = sorted(cells, key=lambda c: (c["k"], c["s"]))
    per = np.array([[[metrics.auroc(c["y"], c["scores"][col]),
                      m7.average_precision(c["y"], c["scores"][col])] for col in COLUMNS] for c in cells])
    refs = {k: next(c for c in cells if c["k"] == k) for k in folds}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        picks = {k: rng.integers(0, len(refs[k]["y"]), len(refs[k]["y"])) for k in folds}
        if any(len(np.unique(refs[k]["y"][picks[k]])) < 2 for k in folds):
            continue
        values = []
        for c in cells:
            pick = picks[c["k"]]
            y = c["y"][pick]
            values.append([[metrics.auroc(y, c["scores"][col][pick]),
                            m7.average_precision(y, c["scores"][col][pick])] for col in COLUMNS])
        boot.append(np.mean(values, axis=0))
    if len(boot) < 20:
        raise ValueError("Không đủ 20 bootstrap hợp lệ; không xuất CI.")
    boot = np.array(boot)
    table = {}
    for j, col in enumerate(COLUMNS):
        table[col] = dict(n_cells=len(cells), auroc=float(per[:, j, 0].mean()),
                          sd_auroc=float(per[:, j, 0].std(ddof=1)), ap=float(per[:, j, 1].mean()),
                          auroc_ci95=np.quantile(boot[:, j, 0], [.025, .975]).tolist(),
                          ap_ci95=np.quantile(boot[:, j, 1], [.025, .975]).tolist(),
                          by_fold={str(k): float(np.mean([per[i, j, 0] for i, c in enumerate(cells) if c["k"] == k])) for k in folds})
    a, b = COLUMNS.index("R_20"), COLUMNS.index("Rnull_20")
    ds = per[:, a, 0] - per[:, b, 0]
    by_fold = {str(k): float(np.mean([ds[i] for i, c in enumerate(cells) if c["k"] == k])) for k in folds}
    delta = dict(delta=float(ds.mean()), ci95=np.quantile(boot[:, a, 0] - boot[:, b, 0], [.025, .975]).tolist(),
                 sd_cells=float(ds.std(ddof=1)), by_fold=by_fold, n_positive_cells=int(np.sum(ds > 0)),
                 n_folds_delta_ge_003=sum(v >= .03 for v in by_fold.values()))
    # Cross-check registered K1 pairing, using identical ordered cells and RNG draws.
    reference = k1.paired_delta(cells, "R_20", "Rnull_20", n_boot, seed)
    if not np.allclose([delta["delta"], *delta["ci95"]], [reference["delta"], reference["lo"], reference["hi"]], atol=1e-10):
        raise ValueError("Bootstrap không khớp cơ chế ghép cặp K1.")
    return dict(n_cells=len(cells), n_fits=len(cells) * len(COLUMNS), table=table, R20_minus_null=delta,
                bootstrap=dict(requested=n_boot, valid=len(boot), seed=seed),
                backbone_finetuned=False, full_spec_complete=False,
                comparisons_status="missing external K1 predictions and matched provenance/labeled_ids")
