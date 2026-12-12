import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import age_gap as G  # noqa: E402

spec = importlib.util.spec_from_file_location("prep_nih_adults", ROOT / "scripts/prep_nih_adults.py")
PA = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT / "scripts"))
spec.loader.exec_module(PA)


def _rows(rng, n_per_bin=120, gap=True):
    rows = []
    pid = 0
    for name, lo, hi in G.AGE_BINS:
        for k in range(n_per_bin):
            pid += 1
            y = int(k % 3 == 0)
            rows.append({"image": f"{pid}_0.png", "patient_id": str(pid), "age": float(rng.uniform(lo, min(hi, lo + 12))), "sex": "F" if k % 2 else "M",
                         "view": "PA" if k % 4 else "AP", "consolidation": "positive" if y else "negative"})
    return G.join_rows(rows, "consolidation")


def _scores(rows, rng, slope):
    """Tín hiệu mạnh dần theo tầng tuổi: slope > 0 -> gradient dương."""
    order = {n: i for i, (n, lo, hi) in enumerate(G.AGE_BINS)}
    out = []
    for _ in range(3):
        s = []
        for r in rows:
            b = [n for n, lo, hi in G.AGE_BINS if lo <= r["age"] < hi][0]
            s.append(slope * order[b] * 0.25 * (r["y"] - 0.3) + rng.normal())
        out.append(np.array(s))
    return out


def test_gradient_and_contrast_detect_age_effect():
    rng = np.random.default_rng(0)
    rows = _rows(rng)
    S = _scores(rows, rng, slope=1.0)
    tab = G.age_table(rows, S, None, n_boot=60)
    pa = [r for r in tab if r["mode"] == "PA"]
    assert all(not r["few"] for r in pa) and pa[0]["m1_avg"] < pa[-1]["m1_avg"]
    gr = G.gradient(rows, S)
    assert gr["n_bins"] == 5 and gr["bins"][0] == "<18" and gr["rho"] > 0.8
    c = G.adult_vs_peds(rows, S, n_boot=100)
    assert c["delta"] > 0.05 and c["lo"] > 0 and len(c["per_run"]) == 3
    v = G.verdict(c, gr, 0.51, 0.0)          # sửa đổi 1: cần probe (Δ_probe = 0 < Δ_M1)
    assert v["label"].startswith("ủng hộ") and all(v["conditions"].values())
    assert G.verdict(c, gr, 0.7)["label"].startswith("không đọc")
    md = G.markdown(tab, c, gr, v, 3, 0, float("nan"), float("nan"))
    assert "Kết luận theo quy tắc đăng ký" in md and "GIÁN TIẾP" in md


def test_no_age_effect_is_rejected_or_inconclusive_never_supported():
    rng = np.random.default_rng(1)
    rows = _rows(rng)
    S = _scores(rows, rng, slope=0.0)
    tab = G.age_table(rows, S, None, n_boot=60)
    c = G.adult_vs_peds(rows, S, n_boot=100)
    v = G.verdict(c, G.gradient(rows, S), 0.5)
    assert not v["label"].startswith("ủng hộ")
    assert abs(c["delta"]) < 0.06


def test_few_positive_patients_flagged_and_verdict_inconclusive():
    rng = np.random.default_rng(2)
    rows = _rows(rng, n_per_bin=40)                       # ~10 dương PA/tầng < 30
    S = _scores(rows, rng, slope=1.0)
    tab = G.age_table(rows, S, None, n_boot=30)
    assert all(r["few"] for r in tab if r["mode"] == "PA")
    assert np.isnan(G.gradient(rows, S)["rho"])
    v = G.verdict(G.adult_vs_peds(rows, S, n_boot=30), G.gradient(rows, S), 0.5)
    assert v["label"].startswith("không kết luận")


def test_meta_oof_by_patient_and_sampling():
    rng = np.random.default_rng(3)
    rows = _rows(rng)
    m = G.meta_oof(rows)
    assert m.shape == (len(rows),) and np.isfinite(m).all()
    raw = []
    for p in range(1, 801):
        age = 20 + p % 70
        for i in range(5):
            raw.append({"image": f"{p}_{i}.png", "labels": "Consolidation" if p % 4 == 0 else "No Finding", "patient_id": str(p), "age": age, "sex": "M", "view": "PA"})
    raw.append({"image": "kid.png", "labels": "No Finding", "patient_id": "9999", "age": 5, "sex": "M", "view": "PA"})
    ch = PA.sample_adults(raw, 18, pos_per_bin=10, neg_per_pos=3, max_images=2, seed=0)
    assert ch and all(r["age"] >= 18 for r in ch)
    per = {}
    for r in ch:
        per[r["image"].split("_")[0]] = per.get(r["image"].split("_")[0], 0) + 1
    assert max(per.values()) <= 2
    ch2 = PA.sample_adults(raw, 18, pos_per_bin=10, neg_per_pos=3, max_images=2, seed=0)
    assert [r["image"] for r in ch] == [r["image"] for r in ch2]            # cố định theo seed
    bins = {}
    for r in ch:
        b = [n for n, lo, hi in G.AGE_BINS if lo <= r["age"] < hi][0]
        bins.setdefault(b, set()).add(r["patient_id"])
    assert set(bins) <= {"18-29", "30-44", "45-59", ">=60"}
