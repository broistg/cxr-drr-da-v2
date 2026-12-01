import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mvt", ROOT / "scripts/diag/mask_vis_vs_thick.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def _poses(vis, share):
    return [{"visibility_all": v, "n_mask": 100 + i, "faint": {"pi2<0.05": 1 - s}} for i, (v, s) in enumerate(zip(vis, share))]


def test_thickness_explains_visibility():
    share = np.linspace(0.0, 1.0, 20)
    r = M.analyze(_poses(share * 2, share))
    assert r["spearman_visibility_vs_share_pi2_ge_0.05"] > 0.99
    assert r["median_visibility_thick_half"] > r["median_visibility_thin_half"]


def test_nan_and_small():
    assert "note" in M.analyze(_poses([float("nan")] * 5, [0.1] * 5))
