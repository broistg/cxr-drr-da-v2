import csv
import json

import numpy as np

from drr_pipeline import m1b_summary as M

FOLDS = range(4)


def _run(root, name, args, ids, y, signal, rng, best=3, epochs=25):
    d = root / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"args": args, "best_epoch": best, "epochs_run": epochs}), encoding="utf8")
    s = y * signal + rng.normal(size=len(y))
    with open(d / "predictions_test.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(["image_id", "role", "label", "score"])
        for i, yy, ss in zip(ids, y, s):
            w.writerow([i, "positive" if yy else "negative", int(yy), f"{ss:.6f}"])


def _args(sign, fold, seed, null=False, **kw):
    return dict({"arm": "a0", "target_fold": "all", "sign": sign, "val_fold": fold, "seed": seed, "shuffle_labels": null}, **kw)


def _make(tmp_path, v_signal, seeds=range(3), null_signal=0.0, with_null=True, base_signal=0.3, n=500):
    rng = np.random.default_rng(0)
    ids = [f"i{k}" for k in range(n)]
    y = (rng.random(n) < 0.25).astype(int)
    for fo in FOLDS:
        for se in seeds:
            _run(tmp_path / "t1", f"base_f{fo}_s{se}", _args("consolidation", fo, se), ids, y, base_signal, rng)
            _run(tmp_path / "m", f"vis_f{fo}_s{se}", _args("consolidation_vis", fo, se), ids, y, v_signal, rng)
            _run(tmp_path / "m", f"visone_f{fo}_s{se}", _args("consolidation_vis", fo, se, poses_per_case=1, aug="strong"), ids, y, base_signal, rng)
        if with_null:
            for se in range(3):
                _run(tmp_path / "m", f"vis_null_f{fo}_s{se}", _args("consolidation_vis", fo, se, null=True), ids, y, null_signal, rng)
    return M.discover_m1b([tmp_path / "t1", tmp_path / "m"])


def test_variant_of():
    assert M.variant_of({"sign": "consolidation"}) == "m1"
    assert M.variant_of({"sign": "consolidation", "poses_per_case": 1, "aug": "strong"}) == "m1_onepose"
    assert M.variant_of({"sign": "consolidation_vis", "poses_per_case": 1, "aug": "strong"}) == "m1_vis_onepose"
    assert M.variant_of({"sign": "consolidation_w113"}) == "m1_w113"
    assert M.variant_of({"sign": "consolidation_w113", "poses_per_case": 1, "aug": "strong"}) is None     # không đăng ký
    assert M.variant_of({"sign": "consolidation", "poses_per_case": 2, "aug": "strong"}) is None
    assert M.variant_of({"sign": "pleural_effusion"}) is None


def test_discover_filters_nall_arm_and_target_fold(tmp_path):
    rng = np.random.default_rng(0)
    ids, y = [f"i{k}" for k in range(30)], rng.integers(0, 2, 30)
    _run(tmp_path, "ok", _args("consolidation", 0, 0), ids, y, 1.0, rng)
    _run(tmp_path, "n10", _args("consolidation", 0, 0, max_train_cases=10), ids, y, 1.0, rng)
    _run(tmp_path, "a1", dict(_args("consolidation", 0, 0), arm="a1"), ids, y, 1.0, rng)
    _run(tmp_path, "cf0", dict(_args("consolidation", 0, 0), target_fold=0), ids, y, 1.0, rng)
    assert [r["run"] for r in M.discover_m1b([tmp_path])] == ["ok"]


def test_improved_variant_and_unchanged_variant(tmp_path):
    runs = _make(tmp_path, 1.3)
    res = M.m1b_analysis(runs, n_boot=100)
    by = {r["variant"]: r for r in res["variants"]}
    v = by["m1_vis"]
    assert v["n_pairs"] == 12 and v["diff"] > 0.03 and v["folds_ge"] == 4 and abs(res["alpha"] - 0.025) < 1e-9
    assert [r["variant"] for r in res["variants"]] == ["m1_vis_onepose", "m1_vis"]
    assert v["auroc_ens"] >= v["auroc"] - 0.05 and 0 < v["auroc_ens_m1"] < 1
    assert v["verdict"]["status"].startswith("cải thiện trên VinDr, chưa xác nhận trên NIH") and not v["verdict"]["provisional"]
    assert v["null"]["n_pairs"] == 12 and v["null"]["diff"] > 0
    o = by["m1_vis_onepose"]
    assert o["verdict"]["status"] in ("không cải thiện",) or o["verdict"]["status"].startswith("không kết luận")
    assert o["null"] is None
    md = M.m1b_markdown(res)
    assert "Bonferroni" in md and "m1_vis" in md and "Số biến thể đã thử" in md


def test_without_null_cannot_be_called_improved_and_few_seeds_is_provisional(tmp_path):
    runs = _make(tmp_path, 1.3, seeds=[0], with_null=False)
    res = M.m1b_analysis(runs, n_boot=100)
    v = next(r for r in res["variants"] if r["variant"] == "m1_vis")
    assert v["verdict"]["status"].startswith("chờ null") and v["verdict"]["provisional"]
    assert "TẠM" in M.m1b_markdown(res)


def test_null_above_stop_and_nih_confirmation(tmp_path):
    runs = _make(tmp_path, 1.3, null_signal=1.5)
    res = M.m1b_analysis(runs, n_boot=100)
    v = next(r for r in res["variants"] if r["variant"] == "m1_vis")
    assert any("null" in s for s in v["verdict"]["stops"])
    # NIH: cùng chiều khi PA biến thể > M1 và >= 30 bệnh nhân dương; ngược chiều thì không kết luận
    runs = _make(tmp_path / "x", 1.3)
    for r in runs:
        d = tmp_path / "nih" / r["sign"]
        d.mkdir(parents=True, exist_ok=True)
        pa = 0.70 if r["variant"] == "m1_vis" else 0.60
        (d / f"{r['run']}.json").write_text(json.dumps({"point": {"auroc_PA": pa}, "counts": {"PA": {"pos_patients": 40}}}), encoding="utf8")
    v = next(r for r in M.m1b_analysis(runs, n_boot=100, nih_root=tmp_path / "nih")["variants"] if r["variant"] == "m1_vis")
    assert v["verdict"]["status"] == "cải thiện (cùng chiều trên NIH PA)"
    for r in runs:
        pa = 0.50 if r["variant"] == "m1_vis" else 0.60
        (tmp_path / "nih" / r["sign"] / f"{r['run']}.json").write_text(json.dumps({"point": {"auroc_PA": pa}, "counts": {"PA": {"pos_patients": 40}}}), encoding="utf8")
    v = next(r for r in M.m1b_analysis(runs, n_boot=100, nih_root=tmp_path / "nih")["variants"] if r["variant"] == "m1_vis")
    assert v["verdict"]["status"].startswith("không xác nhận (NIH PA ngược chiều")


def _row(diff, lo, hi, folds_ge, n_pairs=12, null=None):
    return {"variant": "m1_vis", "n_pairs": n_pairs, "diff": diff, "lo": lo, "hi": hi, "folds_ge": folds_ge, "null": null, "nih": None, "auroc": 0.62}


def test_verdict_small_significant_delta_is_not_improved_and_extension_once():
    # 0 < Δ < 0,03 với CI > 0: "không cải thiện", KHÔNG đòi thêm seed (sửa đổi 1)
    v = M.m1b_verdict(_row(0.015, 0.005, 0.025, 1))
    assert v["status"].startswith("không cải thiện") and "dưới ngưỡng" in v["status"]
    assert M.m1b_verdict(_row(-0.02, -0.04, 0.0, 0))["status"] == "không cải thiện"
    # Δ >= 0,03 nhưng CI chứa 0: thêm seed 3, 4 một lần; đã 20 cặp thì dừng
    assert "thêm seed 3, 4" in M.m1b_verdict(_row(0.04, -0.01, 0.09, 3))["status"]
    assert "đã đủ 5 seed" in M.m1b_verdict(_row(0.04, -0.01, 0.09, 3, n_pairs=20))["status"]
    assert not M.m1b_verdict(_row(0.04, -0.01, 0.09, 3))["above_b0"]


def test_verdict_overall_delta_and_null_fail_go_to_row_c():
    # sửa đổi 2: (1) đòi cả Δ chung >= +0,03; 3/4 fold đạt mà Δ chung 0,02 vẫn là "không cải thiện"
    assert M.m1b_verdict(_row(0.02, 0.01, 0.03, 3))["status"].startswith("không cải thiện")
    # đạt Δ và CI nhưng thật − null <= 0: hàng C, không thêm seed
    st = M.m1b_verdict(_row(0.05, 0.02, 0.08, 4, null={"n_pairs": 12, "auroc_null": 0.5, "diff": -0.01, "lo": -0.03, "hi": 0.01}))["status"]
    assert st.startswith("không cải thiện") and "hàng C" in st and "thêm seed 3" not in st
