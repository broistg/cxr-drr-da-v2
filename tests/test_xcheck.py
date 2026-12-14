import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import xcheck as X  # noqa: E402


def _rows(n=1200, seed=0, signal=1.0):
    """Ảnh giả NIH nhi: 1 bệnh nhân = 1-2 ảnh, tư thế lệch theo nhãn (đường tắt), tuổi/giới ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    rows, lg = [], []
    pid = 0
    while len(rows) < n:
        pid += 1
        pos = rng.random() < 0.25
        for _ in range(int(rng.integers(1, 3))):
            ap = rng.random() < (0.7 if pos else 0.3)
            rows.append({"image": f"im{len(rows)}.png", "patient_id": f"p{pid}", "age": float(rng.uniform(1, 17)), "sex": "F" if rng.random() < 0.5 else "M",
                         "view": "AP" if ap else "PA", "fold": pid % 4, "pleural_effusion": "positive" if pos else "negative", "consolidation": "negative"})
            lg.append(signal * (1.5 if pos else 0.0) + rng.normal())
    return rows, np.array(lg)


def test_pose_auroc_ignores_pure_pose_score():
    rows, _ = _rows()
    y = np.array([r["pleural_effusion"] == "positive" for r in rows]).astype(int)
    views = np.array([r["view"] for r in rows])
    s = (views == "AP").astype(float)                                   # chỉ đoán theo tư thế
    assert 0.4 < X.pose_auroc(y, s, views) < 0.6                       # trọng số tư thế khử đường tắt
    assert X.pose_auroc(y, y + 0.0, views) == 1.0


def test_crossfit_uses_only_other_folds():
    rng = np.random.default_rng(0)
    n = 400
    folds = np.arange(n) % 4
    X_ = rng.normal(size=(n, 3)); y = (X_[:, 0] > 0).astype(int)
    s = X.crossfit(X_, y, folds)
    from drr_pipeline import metrics as Mx
    assert Mx.auroc(y, s) > 0.9
    y2 = rng.integers(0, 2, n)                                          # nhãn ngẫu nhiên: ngoài-fold phải ~ 0,5 (không rò rỉ)
    assert abs(Mx.auroc(y2, X.crossfit(X_, y2, folds)) - 0.5) < 0.12


def test_x1a_m1_adds_over_metadata_and_permutation_control():
    rows, lg = _rows(signal=1.0)
    res = X.controls_x1a(rows, "pleural_effusion", lg, None, n_boot=150, seed=0)
    d = res["delta"]
    assert d["STACK − META"]["delta"] > 0.1 and d["STACK − META"]["lo"] > 0
    assert abs(d["STACK_perm − META"]["delta"]) < X.EQ
    assert res["verdict"]["label"] == "M1 bổ sung cho metadata"
    rows0, lg0 = _rows(seed=3, signal=0.0)
    res0 = X.controls_x1a(rows0, "pleural_effusion", lg0, None, n_boot=150, seed=0)
    assert res0["verdict"]["label"] in ("M1 không bổ sung cho metadata", "không kết luận")
    assert res0["delta"]["STACK − META"]["lo"] <= 0 or res0["verdict"]["label"] != "M1 bổ sung cho metadata"


def test_x1a_probe_columns_and_reading():
    rows, lg = _rows()
    rng = np.random.default_rng(1)
    y = np.array([r["pleural_effusion"] == "positive" for r in rows]).astype(int)
    feats = rng.normal(size=(len(rows), 8)); feats[:, 0] += 1.5 * y
    res = X.controls_x1a(rows, "pleural_effusion", lg, feats, n_boot=100, seed=0)
    assert {"PROBE", "PROBE+META"} <= set(res["auroc"]) and "M1 − PROBE" in res["delta"]
    assert res["verdict"]["probe"] is not None


def _spec_rows(n=900, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        g = ["a", "b", "n"][i % 3]
        ap = rng.random() < 0.5
        rows.append({"image": f"i{i}", "patient_id": f"p{i}", "age": 8.0, "sex": "F", "view": "AP" if ap else "PA", "fold": i % 4,
                     "pleural_effusion": "positive" if g == "a" else "negative", "consolidation": "positive" if g == "b" else "negative"})
    return rows


def test_specificity_specific_vs_nonspecific_models():
    rows = _spec_rows()
    rng = np.random.default_rng(0)
    ga = np.array([r["pleural_effusion"] == "positive" for r in rows]); gb = np.array([r["consolidation"] == "positive" for r in rows])
    specific = {"pleural_effusion": 2.0 * ga + rng.normal(size=len(rows)), "consolidation": 2.0 * gb + rng.normal(size=len(rows))}
    mat = X.specificity_matrix(rows, specific, "pleural_effusion", "consolidation", n_boot=120)
    assert mat["patients"]["A_only"] == 300 and mat["patients"]["normal"] == 300
    assert X.verdict_x1b(mat, "pleural_effusion", "consolidation")["label"] == "đặc hiệu theo dấu hiệu (cả hai hướng)"
    sick = (ga | gb) * 2.0 + rng.normal(size=len(rows))                  # chỉ phân biệt bệnh/không bệnh
    mat2 = X.specificity_matrix(rows, {"pleural_effusion": sick, "consolidation": sick + rng.normal(size=len(rows)) * 0.1}, "pleural_effusion", "consolidation", n_boot=120)
    assert X.verdict_x1b(mat2, "pleural_effusion", "consolidation")["label"].startswith("không đặc hiệu")
    small = _spec_rows(60)
    ms = X.specificity_matrix(small, {"pleural_effusion": rng.normal(size=60), "consolidation": rng.normal(size=60)}, "pleural_effusion", "consolidation", n_boot=30)
    assert X.verdict_x1b(ms, "pleural_effusion", "consolidation")["label"].startswith("không kết luận")


def _occ(diff, lo, n_images=80):
    return {"box_occlusion": {"n_images": n_images, "true_vs_swapped": {"mean_paired_difference": diff, "ci95": [lo, diff + 0.1]},
                              "true_vs_random": {"mean_paired_difference": diff + 0.1, "ci95": [lo, diff + 0.2]}},
            "region_masking": {"auroc_original": 0.62, "auroc_bottom_masked": 0.55, "auroc_top_masked": 0.60}}


def test_occlusion_aggregate_rules():
    on = [_occ(0.3, 0.1) for _ in range(12)]
    off = [_occ(0.0, -0.1) for _ in range(12)]
    assert X.occlusion_aggregate(on, off)["label"] == "điểm dựa vào vùng tổn thương"
    assert X.occlusion_aggregate(off, off)["label"].startswith("điểm không dựa")
    assert X.occlusion_aggregate(on, on)["label"] == "không kết luận"          # null cũng thoả: đường tắt, không đọc là dựa vào tổn thương
    assert X.occlusion_aggregate(on[:5], off)["label"].startswith("không áp dụng luật")
    assert X.occlusion_aggregate(on + on[:8], off)["label"].startswith("không áp dụng luật")      # 20 run: không dùng ngưỡng 9/12 cho 20 run
    mixed = on[:6] + off[:6]
    assert X.occlusion_aggregate(mixed, off)["label"] == "không kết luận"
    assert X.occlusion_aggregate(on, off)["real"]["n_pass"] == 12


def test_x1_union_rows_selects_union_and_normals():
    base = {"age": 8.0}
    rows = [{**base, "pleural_effusion": "positive", "consolidation": "other"}, {**base, "pleural_effusion": "other", "consolidation": "positive"},
            {**base, "pleural_effusion": "negative", "consolidation": "negative"}, {**base, "pleural_effusion": "other", "consolidation": "negative"},
            {"age": 30.0, "pleural_effusion": "positive", "consolidation": "negative"}]
    assert len(X.x1_union_rows(rows)) == 3
