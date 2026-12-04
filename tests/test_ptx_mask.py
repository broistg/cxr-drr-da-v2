"""Mask giả tràn khí trên phantom tổng hợp (không cần dữ liệu thật hay GPU).

Phantom: cơ thể elip, vòng sườn có khe xoay theo z, cột sống, trung thất có khí quản, hai phổi -850 HU có mạch máu,
tràn khí phải (trước-ngoài) sát sườn, cộng các bẫy phải bị loại: khí ruột dưới phổi trong vòng sườn, khí dưới da ngoài sườn,
bóng khí giữa phổi trái không chạm thành ngực. Chỉ kiểm logic hình học; không nói gì về độ chính xác trên CT thật.
"""
import copy

import numpy as np
import pytest

from drr_pipeline.masks import pneumothorax as P
from drr_pipeline.masks import validate as V

SP = (2.0, 2.0, 2.0)
SHAPE = (128, 100, 80)


def params():
    p = copy.deepcopy(P.load_config())
    p["work_spacing_mm"] = 2.0            # khớp lưới phantom cho test nhanh
    return p


def phantom(ptx=True, seed=0):
    rng = np.random.default_rng(seed)
    nx, ny, nz = SHAPE
    x = (np.arange(nx) + 0.5)[:, None, None] * SP[0]
    y = (np.arange(ny) + 0.5)[None, :, None] * SP[1]
    z = (np.arange(nz) + 0.5)[None, None, :] * SP[2]
    cx, cy = nx * SP[0] / 2, ny * SP[1] / 2
    dx, dy = x - cx, y - cy
    hu = np.full(SHAPE, -1000.0)
    body = (dx / 120) ** 2 + (dy / 90) ** 2 < 1
    hu[np.broadcast_to(body, SHAPE)] = 40
    ring_r = np.sqrt((dx / 100) ** 2 + (dy / 75) ** 2)          # 1 = mặt ngoài sườn
    th = np.arctan2(dy, dx)
    rib_z = (z > 20) & (z < 150)
    gaps = ((th / (2 * np.pi) * 12 + z / 25.0) % 1.0) < 0.65
    rib = (ring_r > 0.94) & (ring_r < 1.0) & gaps & rib_z
    hu[rib] = 700
    spine = ((dx / 15) ** 2 + ((dy - 50) / 15) ** 2 < 1) & rib_z
    hu[np.broadcast_to(spine, SHAPE)] = 400
    lung_z = (z > 40) & (z < 140)
    lung = (ring_r < 0.86) & (np.abs(dx) > 24) & lung_z & ~np.broadcast_to(spine, SHAPE)
    hu[lung] = -850 + rng.normal(0, 15, lung.sum())
    vessels = lung & (rng.random(SHAPE) < 0.02)
    hu[vessels] = 40
    trachea = ((dx / 8) ** 2 + ((dy + 20) / 8) ** 2 < 1) & (z > 100)
    hu[np.broadcast_to(trachea, SHAPE)] = -1000
    truth = np.zeros(SHAPE, bool)
    if ptx:
        truth = (ring_r > 0.80) & (ring_r < 0.94) & (dx < -24) & (dy < 0) & (z > 70) & (z < 130)
        hu[truth] = -1000 + rng.normal(0, 15, truth.sum())
    bowel = ((dx - 40) / 15) ** 2 + ((dy + 10) / 15) ** 2 + ((z - 29) / 7) ** 2 < 1
    hu[bowel] = -1000
    subq = ((dx + 110) / 6) ** 2 + (dy / 6) ** 2 + ((z - 90) / 6) ** 2 < 1
    hu[subq] = -1000
    bulla = ((dx - 55) / 10) ** 2 + ((dy - 5) / 10) ** 2 + ((z - 90) / 10) ** 2 < 1
    hu[bulla] = -1000
    traps = {"bowel": bowel, "subq": subq, "bulla": bulla, "trachea": np.broadcast_to(trachea, SHAPE)}
    return hu.astype(np.int16), truth, traps


def test_config_has_all_keys():
    p = P.load_config()
    for k in ("work_spacing_mm", "body", "cage", "mediastinum", "thoracic_air", "candidate", "lung", "components", "output"):
        assert k in p


def test_right_ptx_found_and_traps_rejected():
    hu, truth, traps = phantom()
    lab, diag = P.segment(hu, SP, params())
    m = V.compare(lab, truth, SP)
    assert m["sensitivity"] >= 0.5, (m, diag)
    assert m["ppv"] >= 0.9, (m, diag)
    assert diag["left_ml"] == 0
    for name, t in traps.items():
        assert not (lab[t] > 0).any(), name
    assert (lab[truth & (lab > 0)] == 1).all()                 # bên phải
    assert any(c["rejected"] == "no_wall_contact" for c in diag["components"])   # bóng khí


def test_no_ptx_gives_empty_mask():
    hu, _, _ = phantom(ptx=False, seed=1)
    lab, diag = P.segment(hu, SP, params())
    assert lab.sum() == 0, diag


def test_mirrored_case_is_left():
    hu, truth, _ = phantom(seed=2)
    lab, diag = P.segment(hu[::-1].copy(), SP, params())
    assert diag["right_ml"] == 0 and diag["left_ml"] > 0
    m = V.compare(lab, truth[::-1], SP)
    assert m["sensitivity"] >= 0.5


def test_resampled_grid_returns_native_shape():
    hu, truth, _ = phantom(seed=3)
    p = params()
    p["work_spacing_mm"] = 3.0
    lab, diag = P.segment(hu, SP, p)
    assert lab.shape == hu.shape and lab.dtype == np.uint8
    assert V.compare(lab, truth, SP)["sensitivity"] >= 0.3


def test_totalseg_source_requires_masks():
    hu, _, _ = phantom(seed=4)
    p = params()
    p["lung"]["source"] = "totalseg"
    with pytest.raises(ValueError):
        P.segment(hu, SP, p, organs={})


def test_totalseg_lung_and_excluded_organ():
    hu, truth, traps = phantom(seed=5)
    p = params()
    p["lung"]["source"] = "totalseg"
    lung = (hu > -900) & (hu < -500)                           # "TotalSegmentator" giả: nhu mô, không có khí tràn
    organs = {n: lung for n in p["lung"]["totalseg_lung"]}
    organs["stomach"] = traps["bowel"]
    lab, diag = P.segment(hu, SP, p, organs=organs)
    assert "stomach" in diag["excluded_organs"]
    assert V.compare(lab, truth, SP)["sensitivity"] >= 0.5


def test_resample_roundtrip_shapes():
    a = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    b = P.resample(a, (10, 3, 7))
    assert b.shape == (10, 3, 7)
    lab = np.zeros((4, 4, 4), np.uint8)
    lab[1, 2, 3] = 2
    up = P.upsample_labels(lab, (8, 8, 8))
    assert up.shape == (8, 8, 8) and up[2:4, 4:6, 6:8].min() == 2 and up.sum() == 2 * 8


def test_compare_metrics():
    pred = np.zeros((10, 10, 10), np.uint8)
    ref = np.zeros((10, 10, 10), bool)
    pred[2:4, 2:4, 2:4] = 1
    ref[2:4, 2:4, 2:5] = True
    ref[7, 7, 7] = True
    m = V.compare(pred, ref, (1, 1, 1))
    assert m["tp_ml"] == 0.008 and m["sensitivity"] == round(8 / 13, 4) and m["ppv"] == 1.0
    assert m["ref_components"] == 2 and m["ref_components_hit"] == 1
    assert V.compare(pred, None, (1, 1, 1)) == {"pred_ml": 0.008, "pred_right_ml": 0.008, "pred_left_ml": 0.0}


def test_cage_slices_without_ribs_are_bridged():
    """Lát không có xương giữa lồng sườn (khe liên sườn chéo) không được cắt phổi thành khối rời (lỗi ở ca thật đầu tiên)."""
    hu, truth, traps = phantom(seed=6)
    z = (np.arange(SHAPE[2]) + 0.5) * SP[2]
    gap = (z > 84) & (z < 96)
    sl = hu[:, :, gap]
    sl[sl > 200] = 40                                       # bỏ xương ở các lát này
    hu[:, :, gap] = sl
    p = params()
    lab, diag = P.segment(hu, SP, p)
    assert V.compare(lab, truth, SP)["sensitivity"] >= 0.5, diag
    p["cage"]["fill_z_gaps"] = False
    lab2, diag2 = P.segment(hu, SP, p)
    assert diag2["cavity_ml"] < diag["cavity_ml"]


def test_costophrenic_ptx_below_full_rib_ring():
    """Đáy lồng ngực chỉ còn sườn sau (phủ < 50% góc): tràn khí ở góc sườn hoành sau vẫn phải nằm trong khoang
    (lỗi ở 2 ca ReX 2g thật); tắt kéo dài thì mất."""
    hu, _, traps = phantom(ptx=False, seed=8)
    nx, ny, nz = SHAPE
    x = (np.arange(nx) + 0.5)[:, None, None] * SP[0]
    y = (np.arange(ny) + 0.5)[None, :, None] * SP[1]
    z = (np.arange(nz) + 0.5)[None, None, :] * SP[2]
    dx, dy = x - nx * SP[0] / 2, y - ny * SP[1] / 2
    ring_r = np.sqrt((dx / 100) ** 2 + (dy / 75) ** 2)
    low = np.broadcast_to(z < 56, SHAPE)
    front_bone = (hu > 200) & np.broadcast_to(dy < 0, SHAPE) & low
    hu[front_bone] = 40                                         # phía trước đáy ngực: không còn sườn
    rng = np.random.default_rng(8)
    truth = (ring_r > 0.80) & (ring_r < 0.94) & (dx < -24) & (dy > 0) & (z > 32) & (z < 52)
    hu[truth] = -1000 + rng.normal(0, 15, truth.sum())
    p = params()
    lab, diag = P.segment(hu, SP, p)
    assert diag["cage_extended_slices"] > 0, diag
    m = V.compare(lab, truth, SP)
    assert m["sensitivity"] >= 0.5 and m["ppv"] >= 0.8, (m, diag)
    assert (lab[truth & (lab > 0)] == 1).all()
    for name, t in traps.items():
        assert not (lab[t] > 0).any(), name
    p["cage"]["extend_min_coverage"] = None
    lab2, diag2 = P.segment(hu, SP, p)
    assert diag2["cage_extended_slices"] == 0
    assert V.compare(lab2, truth, SP)["sensitivity"] < m["sensitivity"]


def test_ts_envelope_keeps_ptx_inside_totalseg_lung():
    """Phổi TotalSegmentator thật phủ cả khoang tràn khí: nguồn totalseg mất tràn khí, ts_envelope thì không."""
    hu, truth, traps = phantom(seed=7)
    p = params()
    lungish = ((hu > -900) & (hu < -500)) | truth           # giống ca thật: 95,7% ReX nằm trong phổi TS
    organs = {n: lungish for n in p["lung"]["totalseg_lung"]}
    organs["stomach"] = traps["bowel"]
    p["lung"]["source"] = "totalseg"
    lab, _ = P.segment(hu, SP, p, organs=organs)
    assert V.compare(lab, truth, SP)["sensitivity"] < 0.1
    p["lung"]["source"] = "ts_envelope"
    lab, diag = P.segment(hu, SP, p, organs=organs)
    m = V.compare(lab, truth, SP)
    assert m["sensitivity"] >= 0.5 and m["ppv"] >= 0.9, (m, diag)
    for name, t in traps.items():
        assert not (lab[t] > 0).any(), name
