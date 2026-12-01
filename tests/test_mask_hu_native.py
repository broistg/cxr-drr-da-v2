import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mhn", ROOT / "scripts/diag/mask_hu_native.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def _vol():
    hu = np.full((40, 40, 40), -850, np.int16)                           # phổi chứa khí
    hu[5:15, 5:15, 5:15] = 30                                            # tổn thương đặc ở một góc
    lab = np.zeros(hu.shape, np.uint8)
    lab[4:16, 4:16, 4:16] = 1                                            # mask thô, rộng hơn tổn thương 1 voxel mỗi phía
    return hu, lab


def test_erode_and_core_denser_than_mask():
    hu, lab = _vol()
    assert M.erode(lab, 2).sum() == 8 ** 3                              # khối 12^3 co 2 voxel -> 8^3
    r = M.analyze_case(hu, lab, 2)
    assert r["core_erode2"]["median"] > r["mask"]["median"] - 1e-9 and r["core_erode2"]["median"] == 30
    assert r["flip_x"]["median"] == -850                                # mask lật rơi vào phổi chứa khí


def test_shape_mismatch_and_empty():
    hu, lab = _vol()
    try:
        M.analyze_case(hu, lab[:-1])
        assert False
    except ValueError:
        pass
    assert M.hu_stats(hu, np.zeros_like(lab)) == {"n_voxels": 0}
