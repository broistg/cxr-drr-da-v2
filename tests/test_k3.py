import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import k1, k3  # noqa: E402


def test_rank01_ties_and_range():
    r = k3.rank01(np.array([3.0, 1.0, 1.0, 2.0]))
    assert np.allclose(r, [1.0, 0.375, 0.375, 0.75])
    assert 0 < r.min() and r.max() <= 1


def test_r1_null_run_name_and_check(tmp_path):
    assert k1.r1_run_name(4, 2, null=True) == "r1_consolidation_f0_s0_shuffled"
    d = tmp_path / k1.r1_run_name(1, 2, null=True)
    d.mkdir()
    (d / "best.pt").write_bytes(b"x")
    args = {"arm": "r1", "shuffle_labels": True, "max_train": 0, "val_fold": 1, "seed": 0}
    (d / "metrics.json").write_text(json.dumps({"args": args}))
    assert k1.check_r1_run(d, 1, 2, null=True)["seed"] == 0
    with pytest.raises(ValueError):
        k1.check_r1_run(d, 1, 2, null=False)                      # null không được dùng làm R1 thật
    (d / "metrics.json").write_text(json.dumps({"args": {**args, "shuffle_labels": False}}))
    with pytest.raises(ValueError):
        k1.check_r1_run(d, 1, 2, null=True)                       # R1 thật không được dùng làm null
    (d / "metrics.json").write_text(json.dumps({"args": {**args, "seed": 1}}))
    with pytest.raises(ValueError):
        k1.check_r1_run(d, 1, 2, null=True)                       # sai seed null


def test_k3b_arm_not_in_defaults():
    assert k1.K3B_ARMS == ("AN",) and "AN" not in k1.FINETUNE_ARMS + k1.PROBE_ARMS + k1.K2_ARMS


def _cells(eff, n=400, seed=0, noise_share=0.0):
    """eff: dict arm -> hiệu ứng. P và A mang nhiễu riêng (độc lập) nên ensemble P+A có lợi; cùng arm hai seed có nhiễu độc lập luôn."""
    rng = np.random.default_rng(seed)
    cells = []
    for k in k1.TARGET_FOLDS:
        y = (rng.random(n) < 0.2).astype(int)
        for s in k1.SEEDS:
            sc = {}
            for K in k1.K_VALUES:
                for arm, e in eff.items():
                    sc[k1.col(arm, K)] = y * e + rng.normal(size=n)
            cells.append({"k": k, "s": s, "y": y, "ids": np.array([f"{k}_{i}" for i in range(n)]), "photometric": np.array([""] * n), "scores": sc,
                          "meta": {"loss_ok": {"P_20": True, "A_20": True}, "labeled_ids": {"20": ["a"]}}})
    return cells


def test_add_ensembles_columns_and_gain():
    cells = _cells({"P": 1.0, "A": 1.0})
    k3.add_ensembles(cells)
    c = cells[0]
    assert {"EPA_20", "EPP_20", "EAA_20", "EPA_all"} <= set(c["scores"])
    assert np.all((c["scores"]["EPA_20"] > 0) & (c["scores"]["EPA_20"] <= 1))
    d = k1.paired_delta(cells, "EPA_20", "P_20", n_boot=100)
    assert d["delta"] > 0                                           # trung bình hai mạng nhiễu độc lập hơn một mạng


def test_add_ensembles_missing_seed_skips_same_source():
    cells = [c for c in _cells({"P": 1.0, "A": 1.0}) if c["s"] != 1]
    k3.add_ensembles(cells)
    c0 = next(c for c in cells if c["s"] == 0)
    assert "EPA_20" in c0["scores"] and "EPP_20" not in c0["scores"]


def test_verdict_k3a_outcomes():
    def run(eff_p, eff_a):
        cells = _cells({"P": eff_p, "A": eff_a})
        k3.add_ensembles(cells)
        d = {"PP": k1.paired_delta(cells, "EPA_20", "EPP_20", n_boot=200), "AA": k1.paired_delta(cells, "EPA_20", "EAA_20", n_boot=200)}
        return k3.verdict_k3a(d)["label"]
    # nhiễu độc lập giữa mọi mô hình: E_PA ≈ E_PP ≈ E_AA -> không đủ để khẳng định bổ sung
    assert run(1.0, 1.0).startswith("không kết luận") or run(1.0, 1.0).startswith("không bổ sung")
    # A rất yếu: E_PA kém hơn E_PP
    assert run(1.5, 0.0).startswith("không bổ sung")
    assert k3.verdict_k3a({}, False)["label"].startswith("không đọc")
    assert k3.verdict_k3a({})["label"].startswith("chưa đủ")


def test_verdict_k3a_complementary_when_errors_are_source_specific():
    rng = np.random.default_rng(1)
    n = 500
    cells = []
    for k in k1.TARGET_FOLDS:
        y = (rng.random(n) < 0.2).astype(int)
        shared_p, shared_a = rng.normal(size=n), rng.normal(size=n)   # nhiễu theo NGUỒN (chung giữa seed), khác nhau giữa P và A
        for s in k1.SEEDS:
            sc = {}
            for K in k1.K_VALUES:
                sc[k1.col("P", K)] = y * 1.0 + 1.5 * shared_p + 0.3 * rng.normal(size=n)
                sc[k1.col("A", K)] = y * 1.0 + 1.5 * shared_a + 0.3 * rng.normal(size=n)
            cells.append({"k": k, "s": s, "y": y, "ids": np.array([f"{k}_{i}" for i in range(n)]), "photometric": np.array([""] * n), "scores": sc,
                          "meta": {"loss_ok": {"P_20": True, "A_20": True}}})
    k3.add_ensembles(cells)
    d = {"PP": k1.paired_delta(cells, "EPA_20", "EPP_20", n_boot=200), "AA": k1.paired_delta(cells, "EPA_20", "EAA_20", n_boot=200)}
    assert k3.verdict_k3a(d)["label"].startswith("DRR và X-quang thật bổ sung")


def test_verdict_k3b_outcomes():
    def run(eff_a, eff_an, eff_t=0.3):
        cells = _cells({"A": eff_a, "AN": eff_an, "T": eff_t, "N": 0.3, "P": 0.6})
        d = {"A_AN": k1.paired_delta(cells, "A_20", "AN_20", n_boot=200), "AN_T": k1.paired_delta(cells, "AN_20", "T_20", n_boot=200)}
        return k3.verdict_k3b(d, True, 0.8)["label"]
    assert run(1.2, 0.3).startswith("nhãn thật của R1")
    assert run(1.2, 0.9).startswith("cả nhãn thật")
    assert run(0.9, 0.9, 0.2).startswith("lợi ích khởi tạo không đến từ nhãn")
    assert run(0.3, 0.3) == "không kết luận"
    assert k3.verdict_k3b({}, False, 0.8)["label"].startswith("không đọc")
    assert k3.verdict_k3b({}, True, 0.5)["label"].startswith("không đọc")
    assert k3.verdict_k3b({}, True, 0.8)["label"].startswith("chưa đủ")


def test_merge_all_checks():
    a, b = _cells({"P": 1.0})[:1], _cells({"A": 1.0})[:1]
    assert {"P_20", "A_20"} <= set(k3.merge_all(a, b)[0]["scores"])
    b[0]["ids"] = b[0]["ids"][::-1].copy()
    with pytest.raises(ValueError):
        k3.merge_all(a, b)
    b = _cells({"A": 1.0})[:1]
    b[0]["meta"]["labeled_ids"] = {"20": ["z"]}
    with pytest.raises(ValueError):
        k3.merge_all(a, b)
    b = _cells({"P": 2.0})[:1]
    with pytest.raises(ValueError):                                 # cột trùng tên nhưng khác giá trị
        k3.merge_all(a, b)


def test_k3a2_arms_and_shifted_seed():
    assert k1.K3A2_ARMS == ("P2", "A2") and not set(k1.K3A2_ARMS) & set(k1.FINETUNE_ARMS + k1.K2_ARMS + k1.K3B_ARMS)
    assert [k1.shifted_seed(s) for s in (0, 1, 2)] == [1, 2, 0]


def test_add_ensembles_fair_same_cell_columns():
    cells = _cells({"P": 1.0, "A": 1.0, "P2": 1.0, "A2": 1.0})
    k3.add_ensembles_fair(cells)
    c = cells[0]
    assert {"EPA_20", "EPP2_20", "EAA2_20"} <= set(c["scores"]) and "EPP_20" not in c["scores"]
    d = k1.paired_delta(cells, "EPP2_20", "P_20", n_boot=100)
    assert d["delta"] > 0                                              # hai mô hình nhiễu độc lập hơn một mô hình
    cells = [dict(c, scores={k: v for k, v in c["scores"].items() if not k.startswith("A2")}) for c in _cells({"P": 1.0, "A": 1.0, "P2": 1.0, "A2": 1.0})]
    k3.add_ensembles_fair(cells)
    assert "EAA2_20" not in cells[0]["scores"] and "EPP2_20" in cells[0]["scores"]


def test_verdict_fair_control_complementary_and_not():
    rng = np.random.default_rng(3)
    n = 500

    def build(source_noise):
        cells = []
        for k in k1.TARGET_FOLDS:
            y = (rng.random(n) < 0.2).astype(int)
            shared = {"P": rng.normal(size=n), "A": rng.normal(size=n)}          # nhiễu theo NGUỒN, chung giữa khởi tạo
            for s in k1.SEEDS:
                sc = {}
                for K in k1.K_VALUES:
                    for arm in ("P", "A", "P2", "A2"):
                        src = arm[0]
                        sc[k1.col(arm, K)] = y * 1.0 + source_noise * shared[src] + 0.3 * rng.normal(size=n)
                cells.append({"k": k, "s": s, "y": y, "ids": np.array([f"{k}_{i}" for i in range(n)]), "photometric": np.array([""] * n), "scores": sc,
                              "meta": {"loss_ok": {}}})
        return cells
    for noise, expect in ((1.5, "DRR và X-quang thật bổ sung"), (0.0, "không")):
        cells = build(noise)
        k3.add_ensembles_fair(cells)
        d = {"PP": k1.paired_delta(cells, "EPA_20", "EPP2_20", n_boot=200), "AA": k1.paired_delta(cells, "EPA_20", "EAA2_20", n_boot=200)}
        assert k3.verdict_k3a(d)["label"].startswith(expect)
