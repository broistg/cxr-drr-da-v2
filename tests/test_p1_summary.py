import csv
import json

import numpy as np
import pytest

from drr_pipeline import metrics as Mx
from drr_pipeline import nih_eval as NE
from drr_pipeline import p1_summary as S

FOLDS, SEEDS = range(4), range(3)


def _vindr_run(root, name, fold, seed, n, null, signal, ids, y, rng, sign="consolidation", arm="a0", epochs_run=30):
    d = root / name
    d.mkdir(parents=True)
    args = {"sign": sign, "arm": arm, "val_fold": fold, "seed": seed, "shuffle_labels": null}
    if n != "all":
        args["max_train_cases"] = n
    (d / "metrics.json").write_text(json.dumps({"args": args, "best_epoch": 5, "epochs_run": epochs_run}), encoding="utf8")
    s = y * signal + rng.normal(size=len(y))
    with open(d / "predictions_test.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(["image_id", "role", "label", "score"])
        for i, yy, ss in zip(ids, y, s):
            w.writerow([i, "positive" if yy else "negative", int(yy), f"{ss:.6f}"])


def _make_t1(root, signals, seeds=SEEDS, n_img=600, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"img{i:04d}" for i in range(n_img)]
    y = (rng.random(n_img) < 0.25).astype(int)
    for (n, null), sig in signals.items():
        for fo in FOLDS:
            for se in seeds:
                nm = f"{'null_' if null else ''}n{n}_f{fo}_s{se}"
                _vindr_run(root, nm, fo, se, n, null, sig, ids, y, rng)
    return ids, y


def test_weighted_auroc_vectorised_matches_plain_auroc_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(size=300) + y * 0.5, 1)     # nhiều điểm trùng
    assert NE.weighted_auroc(y, s) == pytest.approx(Mx.auroc(y, s))


def test_bootstrap_cluster_and_iid():
    y = np.r_[np.ones(50), np.zeros(50)]
    s = y + np.random.default_rng(0).normal(size=100)
    st = lambda i: Mx.auroc(y[i], s[i])   # noqa: E731
    a = S.bootstrap(st, 100, 200, 0)
    b = S.bootstrap(st, 100, 200, 0, groups=np.arange(100) // 2)
    assert a["lo"] < a["point"] < a["hi"] and b["lo"] < b["point"] < b["hi"]


def test_discover_filters_sign_and_arm(tmp_path):
    rng = np.random.default_rng(0)
    ids, y = [f"i{k}" for k in range(50)], rng.integers(0, 2, 50)
    _vindr_run(tmp_path, "a", 0, 0, 10, False, 1.0, ids, y, rng)
    _vindr_run(tmp_path, "b", 0, 0, 10, False, 1.0, ids, y, rng, sign="pleural_effusion")
    _vindr_run(tmp_path, "c", 0, 0, 10, False, 1.0, ids, y, rng, arm="a1")
    assert [r["run"] for r in S.discover(tmp_path, "consolidation")] == ["a"]


def test_t1_helpful(tmp_path):
    _make_t1(tmp_path, {(10, False): 0.2, (200, False): 1.2, ("all", False): 1.4, (10, True): 0.0, (200, True): 0.0})
    res = S.t1_analysis(S.discover(tmp_path, "consolidation"), n_boot=100)
    v = res["verdict"]
    assert v["status"] == "CT thêm có ích" and v["complete"] and not v["provisional"]
    d200 = next(d for d in res["deltas"] if d["n"] == 200)
    assert d200["diff"] > 0.03 and d200["folds_ge"] == 4 and d200["n_pairs"] == 12
    assert v["independent"]["above_b0"] and v["independent"]["real_minus_null_200_positive"]
    assert "Δ AUROC" in S.t1_markdown(res)


def test_t1_saturated(tmp_path):
    _make_t1(tmp_path, {(10, False): 1.0, (200, False): 1.0, ("all", False): 1.0, (10, True): 0.0, (200, True): 0.0})
    res = S.t1_analysis(S.discover(tmp_path, "consolidation"), n_boot=100)
    # cùng tín hiệu, khác nhiễu: Δ nhỏ, CI chứa 0 -> bão hoà (hoặc không kết luận nếu nhiễu làm Δ >= 0,03 ngẫu nhiên)
    assert res["verdict"]["status"].startswith(("không có ích", "không kết luận"))
    assert res["verdict"]["status"] != "CT thêm có ích"


def test_t1_incomplete_is_provisional(tmp_path):
    _make_t1(tmp_path, {(10, False): 0.2, (200, False): 1.2, (200, True): 0.0}, seeds=[0, 1])
    res = S.t1_analysis(S.discover(tmp_path, "consolidation"), n_boot=100)
    assert res["verdict"]["provisional"] and "TẠM" in S.t1_markdown(res)


def test_t1_missing_null_cannot_be_helpful(tmp_path):
    _make_t1(tmp_path, {(10, False): 0.2, (200, False): 1.2})
    res = S.t1_analysis(S.discover(tmp_path, "consolidation"), n_boot=100)
    assert res["verdict"]["status"] != "CT thêm có ích" and res["verdict"]["notes"]


def test_t1_null_above_chance_triggers_stop(tmp_path):
    _make_t1(tmp_path, {(10, False): 0.2, (200, False): 1.2, (10, True): 1.5, (200, True): 0.0})
    res = S.t1_analysis(S.discover(tmp_path, "consolidation"), n_boot=100)
    assert any("null" in s for s in res["verdict"]["stops"])


def test_t1_mismatched_images_raise(tmp_path):
    ids, y = _make_t1(tmp_path, {(10, False): 0.2, (200, False): 1.2}, seeds=[0])
    rng = np.random.default_rng(5)
    _vindr_run(tmp_path, "n200_f0_s0_other", 0, 0, 200, False, 1.0, ids[:-1], y[:-1], rng)
    with pytest.raises(ValueError):
        S.t1_analysis(S.discover(tmp_path, "consolidation"), n_boot=50)


def _write_nih(nih_dir, runs, signal_pa, signal_ap, n_pat=900, seed=0):
    rng = np.random.default_rng(seed)
    nih_dir.mkdir(parents=True, exist_ok=True)
    pid = np.repeat(np.arange(n_pat), 2)
    ypat = (rng.random(n_pat) < 0.3).astype(int)
    y = ypat[pid]
    view = np.where(rng.random(len(y)) < 0.4, "PA", "AP")
    names = [f"n{k:05d}.png" for k in range(len(y))]
    for r in runs:
        sig = np.where(view == "PA", signal_pa, signal_ap) * (0 if r["null"] else 1)
        s = y * sig + rng.normal(size=len(y))
        with open(nih_dir / f"{r['run']}_predictions.csv", "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(["image", "patient_id", "view", "label", "score"])
            for k in range(len(y)):
                w.writerow([names[k], f"p{pid[k]}", view[k], int(y[k]), f"{s[k]:.6f}"])


def _make_t3(tmp_path, signal_pa, signal_ap, n_pat=900):
    rng = np.random.default_rng(0)
    ids, y = [f"i{k}" for k in range(20)], rng.integers(0, 2, 20)
    for null in (False, True):
        for fo in FOLDS:
            for se in SEEDS:
                _vindr_run(tmp_path / "tr", f"{'null_' if null else 'm1_'}f{fo}_s{se}", fo, se, "all", null, 0.0, ids, y, rng, sign="pleural_effusion")
    runs = S.discover(tmp_path / "tr", "pleural_effusion")
    _write_nih(tmp_path / "nih", runs, signal_pa, signal_ap, n_pat)
    return runs


def test_t3_signal(tmp_path):
    runs = _make_t3(tmp_path, 1.5, 1.5)
    res = S.t3_analysis(runs, tmp_path / "nih", n_boot=60, b0_upper=0.697)
    assert res["verdict"]["status"] == "có tín hiệu", res["verdict"]
    assert res["counts"]["PA"]["pos_patients"] >= 30
    assert res["paired_null"]["auroc_weighted"]["diff"] > 0.1
    assert "tín hiệu" in S.t3_markdown(res)


def test_t3_few_pa_patients_is_inconclusive(tmp_path):
    runs = _make_t3(tmp_path, 1.5, 1.5, n_pat=40)       # ít bệnh nhân -> tầng PA < 30 dương
    res = S.t3_analysis(runs, tmp_path / "nih", n_boot=60)
    assert res["verdict"]["status"].startswith("không kết luận")


def test_t3_shortcut_flag_when_only_ap_works(tmp_path):
    runs = _make_t3(tmp_path, 0.0, 1.5)
    res = S.t3_analysis(runs, tmp_path / "nih", n_boot=60)
    assert any("AP" in f for f in res["verdict"]["flags"])
    assert res["verdict"]["status"] != "có tín hiệu"


def test_t3_below_b0_is_not_proven(tmp_path):
    runs = _make_t3(tmp_path, 0.4, 0.4)
    res = S.t3_analysis(runs, tmp_path / "nih", n_boot=60, b0_upper=0.697)
    assert res["verdict"]["status"].startswith(("chưa chứng minh", "không kết luận"))


def test_nih_confirmation(tmp_path):
    res = {"deltas": [{"n": 200, "diff": 0.05}]}
    rows = [{"n": 10, "null": False, "auroc_PA": 0.55, "pa_pos_patients": 40},
            {"n": 200, "null": False, "auroc_PA": 0.62, "pa_pos_patients": 40}]
    assert S.nih_confirmation(res, rows).startswith("xác nhận")
    rows[1]["auroc_PA"] = 0.50
    assert S.nih_confirmation(res, rows).startswith("không xác nhận")
    rows[0]["pa_pos_patients"] = 10
    assert S.nih_confirmation(res, rows).startswith("không kết luận")


def test_nih_t1_cells_reads_jsons(tmp_path):
    runs = [{"run": "r1", "n": 10, "null": False}, {"run": "r2", "n": 10, "null": False}]
    for r, a in (("r1", 0.6), ("r2", 0.7)):
        (tmp_path / f"{r}.json").write_text(json.dumps({"point": {"auroc_weighted": a, "auroc_PA": a - 0.1, "auroc_AP": a + 0.05},
                                                          "counts": {"PA": {"pos_patients": 35}}}), encoding="utf8")
    rows = S.nih_t1_cells(runs, tmp_path)
    assert rows[0]["n_runs"] == 2 and rows[0]["auroc_weighted"] == pytest.approx(0.65) and rows[0]["pa_pos_patients"] == 35


def test_run_level_stats():
    r = S.run_level([0.1, 0.2, 0.3, -0.1])
    assert r["n"] == 4 and r["n_pos"] == 3 and r["mean"] == pytest.approx(0.125) and r["lo"] < r["mean"] < r["hi"] and r["se"] > 0
    assert np.isnan(S.run_level([0.1])["se"])


def test_run_level_reported_in_t1_and_t3_without_changing_verdict(tmp_path):
    _make_t1(tmp_path / "a", {(10, False): 0.2, (200, False): 1.2, (10, True): 0.0, (200, True): 0.0})
    res = S.t1_analysis(S.discover(tmp_path / "a", "consolidation"), n_boot=60)
    d = next(d for d in res["deltas"] if d["n"] == 200)
    assert d["run_level"]["n"] == 12 and d["run_level"]["n_pos"] >= 11
    assert "mức run" in S.t1_markdown(res) and res["verdict"]["status"] == "CT thêm có ích"
    runs = _make_t3(tmp_path / "b", 1.5, 1.5)
    r3 = S.t3_analysis(runs, tmp_path / "b" / "nih", n_boot=40)
    assert r3["paired_null"]["auroc_weighted"]["run_level"]["n_pos"] == 12
    assert "mức run" in S.t3_markdown(r3)
