import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("mask_check", ROOT / "scripts/diag/mask_check.py")
MC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MC)


def _pose(h=64):
    yy, xx = np.mgrid[:h, :h]
    M = np.zeros((3, h, h), np.float32)
    R = np.zeros((3, h, h), np.float32)
    M[1] = 100.0 * ((xx > 8) & (xx < 56) & (yy > 8) & (yy < 56))     # phổi: 100 mm
    R[1] = 0.1 * M[1]
    M[0] = 20.0 + 0 * M[1]
    R[0] = 0.5 * M[0]
    M[2, 20:40, 20:40] = 60.0                                           # lõi tổn thương dày: pi2 lớn
    M[2, 20:40, 40:44] = 1.0                                            # rìa mỏng: tia chỉ chạm 1 mm tổn thương (pi2 nhỏ)
    R[2] = 0.6 * M[2]
    return M, R


def test_pose_stats_faint_and_visibility():
    M, R = _pose()
    s = MC.pose_stats(M, R, (1, 1, 1), 0.0, 25)
    assert s is not None and s["n_mask"] == 20 * 20 + 20 * 4
    assert abs(s["faint"]["pi2<0.05"] - 80 / 480) < 1e-9              # 80 pixel rìa mỏng có pi2 < 0,05
    assert s["n_pi2_ge_0.2"] == 400
    assert MC.pose_stats(M, R, (1, 1, 1), 0.0, 10_000) is None         # không đủ pixel -> bị loại
    s2 = MC.pose_stats(M, R, (1, 1, 1), 0.05, 25)                      # T2 = 0,05 bỏ phần rìa mỏng
    assert s2["n_mask"] == 400


def test_footprint_without_lung_mask():
    M, R = _pose()
    body = M[1] > 0
    M[1] = 0; R[1] = 0                                                  # kiểu ReX: không có phổi
    xx = np.mgrid[:64, :64][1]
    R[0] = np.where(body, 10.0 + 0.5 * xx, 0.0)                         # thân sáng có gradient (ảnh phẳng sẽ bị chuẩn hóa về 0), nền tối
    M[0] = np.where(body, 20.0, 0.0)
    s = MC.pose_stats(M, R, (1, 1, 1), 0.0, 25)
    assert s is not None and s["mask_frac_of_foot"] < 0.5               # footprint là thân, không chỉ tia qua tổn thương
