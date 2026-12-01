import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mask_density", ROOT / "scripts/diag/mask_density.py")
MD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MD)


def _pose(lesion_hu, h=48):
    yy, xx = np.mgrid[:h, :h]
    M = np.zeros((3, h, h)); R = np.zeros((3, h, h))
    M[0] = 200.0 + 2.0 * xx; R[0] = 0.5 * M[0]                          # nền có gradient (thang xám không suy biến)
    M[2, 10:30, 10:30] = 40.0
    R[2] = M[2] * (lesion_hu + 1000.0) / 1000.0
    return M, R


def test_hu_recovered_and_gray_change():
    M, R = _pose(20.0)                                                  # tổn thương đặc (HU 20)
    s = MD.pose_density(M, R, (1, 1, 1), 0.0, 25)
    assert abs(np.median(s["hu"]) - 20.0) < 1e-6
    assert np.median(s["gray"]) > 0                                     # đặc hơn phổi chứa khí: ảnh sáng hơn khi có tổn thương
    M, R = _pose(-800.0)                                                # tổn thương cũng như phổi chứa khí
    s = MD.pose_density(M, R, (1, 1, 1), 0.0, 25)
    assert abs(np.median(s["gray"])) < 1e-6


def test_dropped_and_summary():
    M, R = _pose(20.0)
    assert MD.pose_density(M, R, (1, 1, 1), 0.0, 10_000) is None
    sm = MD.summarize([MD.pose_density(*_pose(20.0), (1, 1, 1), 0.0, 25), MD.pose_density(*_pose(-700.0), (1, 1, 1), 0.0, 25)])
    assert sm["n_poses"] == 2 and 0.0 < sm["pixel_share_hu"]["<-500"] < 1.0
    assert MD.summarize([]) == {"n_poses": 0}


def test_per_case_shape_via_summarize_inputs():
    a = MD.pose_density(*_pose(20.0), (1, 1, 1), 0.0, 25); a["case"] = "c1"
    b = MD.pose_density(*_pose(-700.0), (1, 1, 1), 0.0, 25); b["case"] = "c2"
    assert MD.summarize([a, b])["n_poses"] == 2 and a["case"] != b["case"]
