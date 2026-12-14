import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import k1  # noqa: E402


def test_select_labeled_counts_nested_and_seeded():
    y = np.r_[np.ones(150), np.zeros(4000)].astype(int)
    a10, a20, aall = (k1.select_labeled(y, 0, 0, K) for K in (10, 20, "all"))
    assert y[a10].sum() == 10 and (1 - y[a10]).sum() == 30
    assert y[a20].sum() == 20 and (1 - y[a20]).sum() == 60
    assert y[aall].sum() == 150 and (1 - y[aall]).sum() == 450
    assert set(a10) <= set(a20) <= set(aall)                          # lồng nhau theo K
    assert np.array_equal(a20, k1.select_labeled(y, 0, 0, 20))        # cố định
    assert not np.array_equal(a20, k1.select_labeled(y, 0, 1, 20))    # khác theo seed
    assert not np.array_equal(a20, k1.select_labeled(y, 1, 0, 20))    # khác theo fold đích
    with pytest.raises(ValueError):
        k1.select_labeled(y, 0, 0, 200)


def test_init_run_name_maps_target_fold_mod4():
    assert k1.init_run_name(4, 2, False) == "a0_moderate_ap_f0_s2_consolidation_cfall_selsrc"
    assert k1.init_run_name(1, 0, True) == "a0_moderate_ap_f1_s0_consolidation_cfall_shuffled_selsrc"


def test_check_init_run(tmp_path):
    d = tmp_path / k1.init_run_name(0, 0, False)
    d.mkdir()
    (d / "best.pt").write_bytes(b"x")
    args = {"arm": "a0", "max_train_cases": 0, "shuffle_labels": False, "target_fold": "all", "select": "source_val", "patience": 20}
    (d / "metrics.json").write_text(json.dumps({"args": args}))
    assert k1.check_init_run(d, null=False)["patience"] == 20
    with pytest.raises(ValueError):
        k1.check_init_run(d, null=True)
    (d / "metrics.json").write_text(json.dumps({"args": {**args, "max_train_cases": 10}}))
    with pytest.raises(ValueError):
        k1.check_init_run(d, null=False)
    with pytest.raises(FileNotFoundError):
        k1.check_init_run(tmp_path / "nope", null=False)


def test_logreg_scores_separable():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 5)); y = (X[:, 0] > 0).astype(int)
    Xt = rng.normal(size=(200, 5))
    s, = k1.logreg_scores(X, y, [Xt])
    from drr_pipeline import metrics as Mx
    assert Mx.auroc((Xt[:, 0] > 0).astype(int), s) > 0.9


def test_loss_decreased():
    assert k1.loss_decreased([1, 0.9, 0.8, 0.5, 0.4, 0.3])
    assert not k1.loss_decreased([0.5, 0.5, 0.5, 0.6, 0.6, 0.6])
    assert not k1.loss_decreased([1, 0.5])


def test_neardup_finds_copy_across_folds_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 64))
    X[10] = X[3] * 2 + 1                        # bản sao (đổi tương phản/độ sáng) của ảnh dương 3, ở fold khác
    X[11] = X[4]                                # bản sao của ảnh dương 4 nhưng CÙNG fold
    is_pos = np.zeros(50, bool); is_pos[[3, 4]] = True
    fold = np.arange(50) % 5
    fold[10], fold[11], fold[4] = 1, 2, 2
    fold[3] = 0
    r = k1.neardup(X, is_pos, fold, 0.98)
    assert r["n_pos_with_dup"] == 1 and r["n_pos_with_dup_same_fold"] == 1
    assert r["pairs"][0][:2] == (3, 10)
    assert "fold khác" in k1.neardup_markdown(r, 0.98, "x.csv")


def _cells(effect_p=0.3, n=300, seed=0):
    rng = np.random.default_rng(seed)
    cells = []
    ys = {k: (rng.random(n) < 0.1).astype(int) for k in k1.TARGET_FOLDS}
    for k in k1.TARGET_FOLDS:
        y = ys[k]
        for s in k1.SEEDS:
            sc = {}
            for K in k1.K_VALUES:
                for arm in k1.FINETUNE_ARMS + k1.PROBE_ARMS:
                    eff = effect_p if arm in ("P", "PL") else 0.2
                    sc[k1.col(arm, K)] = y * eff * 3 + rng.normal(size=n)
            cells.append({"k": k, "s": s, "y": y, "ids": np.array([f"{k}_{i}" for i in range(n)]), "photometric": np.array(["MONOCHROME1"] * n),
                          "scores": sc, "meta": {"loss_ok": {"P_20": True, "T_20": True}}})
    return cells


def test_summary_verdict_positive_and_null():
    cells = _cells(0.6)
    table = k1.arm_table(cells, list(k1.FINETUNE_ARMS + k1.PROBE_ARMS), k1.K_VALUES)
    d = {x: k1.paired_delta(cells, "P_20", f"{x}_20", n_boot=200) for x in k1.COMPARE}
    assert d["T"]["delta"] > 0.1 and d["T"]["lo"] > 0 and d["T"]["n_folds_ge"] >= 3
    v = k1.verdict(d, table, True)
    assert v["label"] == "DRR có giá trị khi có K nhãn", v
    assert k1.verdict(d, table, False)["label"].startswith("không đọc")
    cells0 = _cells(0.05, seed=1)
    table0 = k1.arm_table(cells0, list(k1.FINETUNE_ARMS + k1.PROBE_ARMS), k1.K_VALUES)
    d0 = {x: k1.paired_delta(cells0, "P_20", f"{x}_20", n_boot=200) for x in k1.COMPARE}
    assert k1.verdict(d0, table0, True)["label"] in ("không có giá trị", "không kết luận",
                                                    "không đọc (T-K và L-K ở K = tất cả đều < 0,60: nhãn/dữ liệu đích là giới hạn)")


def test_paired_delta_rejects_mismatched_images():
    cells = _cells()
    cells[1]["ids"] = cells[1]["ids"][::-1].copy()
    with pytest.raises(ValueError):
        k1.paired_delta(cells, "P_20", "T_20", n_boot=10)


# ---------------------------------------------------------------------------------------------- P1-K2 (nhánh A)
def test_r1_run_name_and_check(tmp_path):
    assert k1.r1_run_name(4, 2) == "r1_consolidation_f0_s2"
    d = tmp_path / k1.r1_run_name(1, 0)
    d.mkdir()
    (d / "best.pt").write_bytes(b"x")
    args = {"arm": "r1", "shuffle_labels": False, "max_train": 0, "val_fold": 1, "seed": 0}
    (d / "metrics.json").write_text(json.dumps({"args": args}))
    assert k1.check_r1_run(d, 1, 0)["val_fold"] == 1
    with pytest.raises(ValueError):
        k1.check_r1_run(d, 2, 0)                                   # sai fold giữ ra
    with pytest.raises(ValueError):
        k1.check_r1_run(d, 1, 1)                                   # sai seed
    (d / "metrics.json").write_text(json.dumps({"args": {**args, "shuffle_labels": True}}))
    with pytest.raises(ValueError):
        k1.check_r1_run(d, 1, 0)                                   # Null-R1 không được dùng làm khởi tạo
    with pytest.raises(FileNotFoundError):
        k1.check_r1_run(tmp_path / "nope", 1, 0)


def test_k2_arm_not_in_k1_defaults():
    assert "A" not in k1.FINETUNE_ARMS + k1.PROBE_ARMS and k1.K2_ARMS == ("A",)


def _k2_cells(eff_a, n=300, seed=0):
    rng = np.random.default_rng(seed)
    cells = []
    for k in k1.TARGET_FOLDS:
        y = (rng.random(n) < 0.1).astype(int)
        for s in k1.SEEDS:
            sc = {}
            for K in k1.K_VALUES:
                for arm, eff in (("P", 0.6), ("T", 0.3), ("N", 0.3), ("A", eff_a)):
                    sc[k1.col(arm, K)] = y * eff * 3 + rng.normal(size=n)
            cells.append({"k": k, "s": s, "y": y, "ids": np.array([f"{k}_{i}" for i in range(n)]), "photometric": np.array(["MONOCHROME1"] * n), "scores": sc,
                          "meta": {"loss_ok": {"A_20": True}}})
    return cells


def test_verdict_k2_three_outcomes():
    def run(eff_a):
        cells = _k2_cells(eff_a)
        d = {x: k1.paired_delta(cells, "A_20", f"{x}_20", n_boot=200) for x in k1.K2_COMPARE}
        return k1.verdict_k2(d, True, 0.8)["label"]
    assert run(1.1).startswith("thật hơn DRR")
    assert run(0.2).startswith("DRR không kém thật")
    assert run(0.62) == "không kết luận"
    cells = _k2_cells(1.1)
    d = {x: k1.paired_delta(cells, "A_20", f"{x}_20", n_boot=100) for x in k1.K2_COMPARE}
    assert k1.verdict_k2(d, False, 0.8)["label"].startswith("không đọc")
    assert k1.verdict_k2(d, True, 0.5)["label"].startswith("không đọc")


def test_merge_cells_requires_same_labeled_ids():
    sys.path.insert(0, str(ROOT / "scripts"))
    import summarize_k2 as S2
    c1, c2 = _k2_cells(0.6)[:1], _k2_cells(0.6)[:1]
    for c, ids in ((c1[0], ["a", "b"]), (c2[0], ["a", "b"])):
        c["meta"]["labeled_ids"] = {"20": ids}
    assert "A_20" in S2.merge_cells(c1, c2)[0]["scores"]
    c2[0]["meta"]["labeled_ids"] = {"20": ["a", "c"]}
    with pytest.raises(ValueError):
        S2.merge_cells(c1, c2)
    c2[0]["meta"]["labeled_ids"] = {"20": ["a", "b"]}
    c2[0]["ids"] = c2[0]["ids"][::-1].copy()
    with pytest.raises(ValueError):
        S2.merge_cells(c1, c2)
