import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drr_pipeline import age_gap as G  # noqa: E402

spec = importlib.util.spec_from_file_location("prep_nih_adults", ROOT / "scripts/prep_nih_adults.py")
PA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PA)
spec2 = importlib.util.spec_from_file_location("summarize_r1", ROOT / "scripts/summarize_r1.py")
SR = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(SR)


def _rows():
    rows, k = [], 0
    for pid in range(400):
        age = 10 + pid % 70
        lab = "Consolidation" if pid % 5 == 0 else ("No Finding" if pid % 5 in (1, 2, 3) else "Effusion")
        for v in range(3):
            k += 1
            # bệnh nhân dương có thêm một ảnh No Finding ở lần khám khác: không được thành âm
            lb = "No Finding" if (lab == "Consolidation" and v == 2) else lab
            rows.append({"image": f"{pid:08d}_{v:03d}.png", "labels": lb, "patient_id": str(pid), "age": age + v * 3, "sex": "F", "view": "PA" if v else "AP"})
    return rows


def test_sample_r1_rules():
    rows = _rows()
    excl = PA.peds_patients(rows)
    out = PA.sample_r1(rows, 18, 3, 0, 4, excl)
    pids = [r["patient_id"] for r in out]
    assert len(pids) == len(set(pids))                                # 1 ảnh / bệnh nhân
    assert not set(pids) & excl                                       # không chung bệnh nhân với nhi
    man = PA.r1_manifest(out)
    pos = [m for m in man if m["consolidation"] == "positive"]
    neg = [m for m in man if m["consolidation"] == "negative"]
    pos_pids = {r["patient_id"] for r in rows if "Consolidation" in r["labels"]}
    assert all(m["patient_id"] in pos_pids for m in pos)
    assert not {m["patient_id"] for m in neg} & pos_pids              # bệnh nhân dương không làm âm
    assert len(neg) == min(3 * len(pos), len(neg))
    assert {m["fold"] for m in man} == {0, 1, 2, 3}
    assert all(m["age"] >= 18 for m in man)
    assert out == PA.sample_r1(rows, 18, 3, 0, 4, excl)               # cố định theo seed


def test_sample_adults_excludes_peds_and_positive_patients_from_negatives():
    rows = _rows()
    excl = PA.peds_patients(rows)
    out = PA.sample_adults(rows, 18, 10, 3, 3, 0, excl)
    assert not {r["patient_id"] for r in out} & excl
    pos_pids = {r["patient_id"] for r in rows if "Consolidation" in r["labels"]}
    neg = [r for r in out if PA.P.sign_group(r["labels"], "Consolidation") == "negative"]
    assert not {r["patient_id"] for r in neg} & pos_pids


def _grp_rows(rng, n=400):
    rows = []
    for i in range(n):
        adult = i % 2 == 0
        rows.append({"patient_id": str(i), "age": 40.0 if adult else 10.0, "view": "PA", "y": int(i % 4 < 2 and rng.random() < 0.6), "fold": i % 5})
    return rows


def test_probe_delta_detects_easier_group():
    rng = np.random.default_rng(0)
    rows = _grp_rows(rng)
    y = np.array([r["y"] for r in rows]); ad = np.array([r["age"] >= 18 for r in rows])
    F = rng.normal(size=(len(rows), 8))
    F[:, 0] += y * np.where(ad, 3.0, 0.3)                              # người lớn dễ hơn hẳn
    p = G.probe_delta(rows, F)
    assert p["adult"] > p["peds"] + 0.2 and p["delta"] > 0.2


def test_verdict_condition_f():
    contrast = {"delta": 0.10, "lo": 0.04, "hi": 0.16, "pos_patients": {"adult": 100, "peds": 48}}
    grad = {"rho": 0.9, "n_bins": 5}
    assert G.verdict(contrast, grad, 0.52, 0.02)["label"] == "ủng hộ giả thuyết khoảng cách tuổi"
    assert G.verdict(contrast, grad, 0.52, 0.12)["label"].startswith("khác biệt về độ khó")
    assert G.verdict(contrast, grad, 0.52)["label"].startswith("không kết luận (chưa có probe")
    assert G.verdict(contrast, grad, 0.70, 0.0)["label"].startswith("không đọc")


def test_r1_verdict_rules():
    assert SR.verdict(0.0, -0.02, 0.02, 0.62, 0.75, 0.5)[0] == "tương đương"
    q1, q2, comb = SR.verdict(0.0, -0.02, 0.02, 0.62, 0.75, 0.5)
    assert "không vượt" in q2 and "nút thắt chính không phải" in comb
    q1, q2, comb = SR.verdict(0.10, 0.05, 0.15, 0.72, 0.75, 0.5)
    assert q1.startswith("X-quang") and "vượt" in q2 and comb.startswith("độ thật")
    assert SR.verdict(0.10, 0.05, 0.15, 0.72, 0.65, 0.5)[0].startswith("không đọc")
    assert SR.verdict(0.10, 0.05, 0.15, 0.72, 0.75, 0.65)[0].startswith("không đọc")
    assert SR.verdict(-0.05, -0.08, -0.01, 0.55, 0.75, 0.5)[0] == "DRR tốt hơn"
    assert SR.verdict(0.02, -0.04, 0.06, 0.6, 0.75, 0.5)[0] == "không kết luận"
