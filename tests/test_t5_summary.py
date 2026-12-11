import json

import numpy as np

from drr_pipeline import t5_summary as S


def _write(root, arm, fold, seed, hits, auroc, centre=0.2, chance=0.15, ids=None, enrich=None, dense=False):
    ids = ids or [f"i{k}" for k in range(len(hits))]
    d = root / f"{arm}{'_dense' if dense else ''}_f{fold}_s{seed}"
    d.mkdir(parents=True)
    args = {"arm": arm, "val_fold": fold, "seed": seed} | ({"dense_hu": -300.0} if dense else {})
    (d / "metrics.json").write_text(json.dumps({"run": d.name, "args": args, "test": {"auroc": auroc}}))
    rows = ["image_id,hit,hit_center,chance,iou,peak_x,peak_y,n_boxes"] + [f"{i},{h},{int(k % 5 == 0)},{chance},0.3,1,1,1" for k, (i, h) in enumerate(zip(ids, hits))]
    if enrich is not None:                                            # thêm hai cột enrichment (đăng ký 2026-12-01)
        rows = [rows[0] + ",enrichment,enrichment_center"] + [r + f",{enrich},1.0" for r in rows[1:]]
    (d / "localization_per_image.csv").write_text("\n".join(rows) + "\n")


def test_verdicts(tmp_path):
    r = np.random.default_rng(0)
    n = 200
    for f in range(4):
        for s in range(3):
            _write(tmp_path, "s", f, s, (r.random(n) < 0.7).astype(int), 0.70)
            _write(tmp_path, "null_s", f, s, (r.random(n) < 0.2).astype(int), 0.5)
            _write(tmp_path, "j", f, s, (r.random(n) < 0.78).astype(int), 0.76)
    seg = S.load_seg_runs(tmp_path)
    cls = [{"arm": "c", "fold": f, "seed": s, "auroc": 0.70, "per": {}, "run": "c"} for f in range(4) for s in range(3)]
    v = S.verdicts(seg, cls, n_boot=300)
    assert v["n_runs"] == {"s": 12, "j": 12, "null_s": 12}
    assert v["Q1_S_chi_vung_ton_thuong"] is True and v["s_minus_null"]["diff"] > 0.4
    assert "CAM" in v["Q1_phan_vung_hon_CAM"]                         # chưa có C-CAM -> ghi rõ chưa đánh giá
    assert v["Q2"] == "da_nhiem_co_ich"                              # j: +0,06 AUROC và +0,08 pointing, không tụt chiều nào
    assert v["j_minus_c_auroc"]["n_pairs"] == 12


def test_verdict_s_not_better_than_baselines(tmp_path):
    r = np.random.default_rng(1)
    for f in range(4):
        for s in range(3):
            _write(tmp_path, "s", f, s, (r.random(150) < 0.18).astype(int), 0.5, centre=0.2, chance=0.17)
            _write(tmp_path, "null_s", f, s, (r.random(150) < 0.18).astype(int), 0.5)
    v = S.verdicts(S.load_seg_runs(tmp_path), [], n_boot=300)
    assert v["Q1_S_chi_vung_ton_thuong"] is False


def test_cam_rule_and_missing(tmp_path):
    r = np.random.default_rng(2)
    ids = [f"i{k}" for k in range(150)]
    for f in range(4):
        for s in range(3):
            _write(tmp_path, "s", f, s, (r.random(150) < 0.8).astype(int), 0.7, ids=ids)
            _write(tmp_path, "null_s", f, s, (r.random(150) < 0.2).astype(int), 0.5, ids=ids)
    cam = {i: 0.45 for i in ids}                                       # CAM kém xa: s - cam ~ +0,35
    v = S.verdicts(S.load_seg_runs(tmp_path), [], cam, n_boot=300)
    assert v["Q1_phan_vung_hon_CAM"] is True and v["s_minus_cam"]["diff"] > 0.3
    assert S.verdicts([], [], n_boot=10)["n_runs"] == {"s": 0, "j": 0, "null_s": 0}


def test_enrichment_descriptive_and_backward_compatible(tmp_path):
    for arm, e in (("s", 3.0), ("null_s", 0.8), ("j", 4.0)):
        _write(tmp_path, arm, 0, 0, [1, 0, 1, 0, 1], 0.6, enrich=e)
    v = S.verdicts(S.load_seg_runs(tmp_path), [], n_boot=100)
    assert v["enrichment"]["s"]["median"] == 3.0 and v["enrichment"]["null_s"]["share_gt1"] == 0.0 and v["enrichment"]["center_blob"]["median"] == 1.0
    old = tmp_path / "old"
    old.mkdir()
    _write(old, "s", 0, 0, [1, 0, 1], 0.6)                              # CSV cũ không có cột enrichment: vẫn đọc được, bỏ qua chỉ số phụ
    assert "enrichment" not in S.verdicts(S.load_seg_runs(old), [], n_boot=100)


def test_s_dense_is_separate_from_s(tmp_path):
    """S-dense (arm s + dense_hu) không được lẫn vào S; báo ghép cặp S-dense - S và S-dense - Null-S như mô tả."""
    r = np.random.default_rng(3)
    ids = [f"i{k}" for k in range(150)]
    for f in range(4):
        for s in range(3):
            _write(tmp_path, "s", f, s, (r.random(150) < 0.5).astype(int), 0.6, ids=ids, enrich=1.5)
            _write(tmp_path, "s", f, s, (r.random(150) < 0.2).astype(int), 0.6, ids=ids, enrich=1.1, dense=True)
            _write(tmp_path, "null_s", f, s, (r.random(150) < 0.1).astype(int), 0.5, ids=ids, enrich=1.0)
    seg = S.load_seg_runs(tmp_path)
    assert sorted({r["arm"] for r in seg}) == ["null_s", "s", "s_dense"]
    v = S.verdicts(seg, [], n_boot=200)
    assert v["n_runs"] == {"s": 12, "j": 0, "null_s": 12, "s_dense": 12}
    assert v["pointing"]["s"][0] > 0.4                                  # S không bị kéo xuống bởi S-dense (0,2)
    assert v["s_dense_minus_s"]["diff"] < -0.2 and v["s_dense_khac_s"] is True
    assert v["s_dense_minus_null"]["diff"] > 0.05
    assert abs(v["enrichment"]["s_dense"]["median"] - 1.1) < 1e-6 and abs(v["enrichment"]["s"]["median"] - 1.5) < 1e-6
    assert "s_dense" not in S.verdicts([], [], n_boot=10)["n_runs"]


def test_reads_true_false_hit_columns(tmp_path):
    """localization_per_image.csv thật ghi hit và hit_center là True/False (không phải 0/1)."""
    _write(tmp_path, "s", 0, 0, [1, 0, 1], 0.6)
    f = tmp_path / "s_f0_s0" / "localization_per_image.csv"
    f.write_text(f.read_text().replace(",1,", ",True,").replace(",0,", ",False,"))
    r = S.load_seg_runs(tmp_path)[0]
    assert r["per"]["i0"]["hit"] == 1.0 and r["per"]["i1"]["hit"] == 0.0
    assert S._f("True") == 1.0 and S._f("False") == 0.0 and np.isnan(S._f("")) and S._f("0.5") == 0.5
