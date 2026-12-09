import numpy as np
import pytest

from drr_pipeline import b0 as B
from drr_pipeline import m1_diag as D


def _data(n=1500, seed=0, signal=1.0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    meta = np.column_stack([rng.normal(size=n) + 0.5 * y, rng.normal(size=n)])
    meta[:20, 0] = np.nan
    s_m1 = 1 / (1 + np.exp(-(signal * (y - 0.3) + rng.normal(size=n))))      # tín hiệu độc lập với metadata
    folds = np.arange(n) % 5
    return y, meta, s_m1, folds


def test_stack_adds_information_and_control_does_not():
    y, X, s, f = _data()
    base = B.b0_crossfit(X, y, f)
    st = [D.stack_scores(X, y, f, s, B.b0_crossfit)]
    rng = np.random.default_rng(1)
    ctrl = [D.stack_scores(X, y, f, rng.permutation(s), B.b0_crossfit)]
    res = D.stack_pair_summary(y, base, st, ctrl, n_boot=100)
    assert res["n_runs"] == 1 and res["paired_ci"]["lo"] > 0.02                  # M1 có thông tin độc lập -> Δ dương rõ
    assert abs(res["control"]["mean"]) < 0.02 and res["control"]["paired_ci"]["lo"] <= 0.0 <= res["control"]["paired_ci"]["hi"] + 0.01
    assert res["stack_mean"] == pytest.approx(res["b0"] + res["paired_ci"]["point"], abs=1e-9)
    md = D.stack_markdown(res, "b0_meta")
    assert "bổ sung" in md and "Đối chứng" in md


def test_stack_no_signal_gives_no_gain():
    y, X, s, f = _data(signal=0.0)
    base = B.b0_crossfit(X, y, f)
    res = D.stack_pair_summary(y, base, [D.stack_scores(X, y, f, s, B.b0_crossfit)], n_boot=100)
    assert abs(res["paired_ci"]["point"]) < 0.02


def test_stack_empty_and_logit_clip():
    assert D.stack_pair_summary(np.array([0, 1]), np.array([0.1, 0.9]), [])["n_runs"] == 0
    assert "không có run" in D.stack_markdown({"n_runs": 0})
    assert np.isfinite(D._logit([0.0, 1.0, 0.5])).all()
