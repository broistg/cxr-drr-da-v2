import numpy as np
import pytest

from drr_pipeline import m1_diag as D


def _metrics(fold, seed, best, tv, sv):
    return {"args": {"val_fold": fold, "seed": seed}, "best_epoch": best,
            "history": [{"epoch": i + 1, "target_val_auroc": t, "source_val_auroc": s} for i, (t, s) in enumerate(zip(tv, sv))]}


def test_history_row_and_summary():
    r = D.history_row(_metrics(0, 0, 3, [0.5, 0.55, 0.6, 0.72, 0.58], [0.6, 0.7, 0.8, 0.75, 0.7]), ref=0.688)
    assert r["best_epoch"] == 3 and r["target_val_at_best"] == pytest.approx(0.6)
    assert r["target_val_max"] == pytest.approx(0.72) and r["target_val_max_epoch"] == 4 and r["n_epochs_above_ref"] == 1
    r2 = D.history_row(_metrics(1, 0, 2, [0.5, 0.52, 0.51], [0.6, 0.7, 0.65]), ref=0.688)
    s = D.history_summary([r, r2, {}], ref=0.688)
    assert s["n_runs"] == 2 and s["runs_any_above_ref"] == 1 and "chọn checkpoint" in s["reading"]
    assert "epoch chọn" in D.history_markdown([r, r2], s)
    assert D.history_row({"history": []}) == {}
    only = D.history_summary([r2], ref=0.688)
    assert "biểu diễn" in only["reading"]


def test_strata_table_masks_and_flags():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    ph = np.where(rng.random(n) < 0.1, "MONOCHROME2", "MONOCHROME1")
    age = rng.uniform(0, 36, n)
    age[:5] = np.nan
    S_runs = [y * 1.0 + rng.normal(size=n) for _ in range(3)]
    masks = D.strata_masks(ph, age)
    assert masks["MONOCHROME1"].sum() + masks["không MONOCHROME1"].sum() == n and masks["tuổi không rõ"].sum() == 5
    rows = D.strata_table(y, S_runs, masks, {"b0_meta": rng.normal(size=n) + y}, n_boot=50)
    allr = rows[0]
    assert allr["stratum"] == "tất cả" and allr["m1_mean"] > 0.6 and allr["lo"] < allr["m1_avg_score"] < allr["hi"] and "b0_meta" in allr
    unk = next(r for r in rows if r["stratum"] == "tuổi không rõ")
    assert unk["few_pos"]
    assert "ít ca dương" in D.strata_markdown(rows, ["b0_meta"])


def _pair_run(i, rng, y, gain):
    base = y * 0.5 + rng.normal(size=len(y))
    return {"run": f"r{i}", "fold": i % 4, "seed": i // 4, "y": y, "s_m1": base, "s_ada": base + gain * y}


def test_adabn_pair_summary_detects_gain_and_checks_images():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.3).astype(int)
    runs = [_pair_run(i, rng, y, 1.0) for i in range(12)]
    res = D.adabn_pair_summary(runs, n_boot=60)
    assert res["n_runs"] == 12 and res["paired_ci"]["point"] > 0.05 and res["run_level"]["n_pos"] == 12 and res["folds_ge_delta"] == 4
    assert "THĂM DÒ" in D.adabn_markdown(res) and "KHÔNG phải kết luận M4" in D.adabn_markdown(res)
    runs[3]["y"] = y[::-1].copy()
    with pytest.raises(ValueError):
        D.adabn_pair_summary(runs, n_boot=20)
    assert D.adabn_pair_summary([])["n_runs"] == 0


def test_adabn_scores_restores_state_and_changes_scores():
    torch = pytest.importorskip("torch")
    from drr_pipeline.cls_net import Net
    torch.manual_seed(0)
    net = Net(torch.device("cpu"), pretrained=False)
    state = net.state()
    rng = np.random.default_rng(0)
    xe = rng.integers(0, 255, (6, 64, 64), dtype=np.uint8)
    xp = np.clip(rng.normal(60, 20, (40, 64, 64)), 0, 255).astype(np.uint8)    # miền khác: tối hơn
    s0, s1 = D.adabn_scores(net, xe, xp, state, n=40)
    assert s0.shape == s1.shape == (6,) and not np.allclose(s0, s1)
    after = net.state()
    assert all(torch.equal(state[k], after[k]) for k in state)                 # trạng thái BN được khôi phục
    s0b, _ = D.adabn_scores(net, xe, xp, state, n=40)
    assert np.allclose(s0, s0b)


def test_nall_runs_selected_by_args_not_by_name(tmp_path):
    import json
    from drr_pipeline import p1_summary as S
    # tên run N = tất cả KHÔNG có hậu tố "_n...": lọc theo tên "nall" sẽ rỗng (lỗi đã gặp), lọc theo args thì đúng
    for nm, mx in (("a0_moderate_ap_f0_s0_consolidation_cf0", None), ("a0_moderate_ap_f0_s0_consolidation_cf0_n10", 10)):
        (tmp_path / nm).mkdir()
        a = {"sign": "consolidation", "arm": "a0", "val_fold": 0, "seed": 0}
        if mx:
            a["max_train_cases"] = mx
        (tmp_path / nm / "metrics.json").write_text(json.dumps({"args": a}), encoding="utf8")
    runs = S.discover(tmp_path, "consolidation")
    assert not [r for r in runs if "nall" in r["run"]]
    sel = [r for r in runs if not r["null"] and r["n"] == "all"]
    assert [r["run"] for r in sel] == ["a0_moderate_ap_f0_s0_consolidation_cf0"]
