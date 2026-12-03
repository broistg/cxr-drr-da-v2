import importlib.util
from pathlib import Path

import numpy as np
import pytest

sk = pytest.importorskip("sklearn")
spec = importlib.util.spec_from_file_location("nsc", Path(__file__).resolve().parents[1] / "scripts" / "nih_shortcut_check.py")
nsc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nsc)


def _rows(n=600, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        pos = rng.random() < 0.3
        ap = rng.random() < (0.8 if pos else 0.4)          # tư thế là đường tắt: dương nhiều AP hơn
        rows.append({"patient_id": f"p{i // 2}", "age": 8.0, "age2": 64.0, "female": float(rng.random() < 0.5), "ap": float(ap),
                     "view": "AP" if ap else "PA", "fold": i % 3, "sex": "F", "pleural_effusion": "positive" if pos else "negative"})
    return rows


def test_pose_only_predictor_is_chance_when_weighted_but_not_unweighted():
    rows = _rows()
    unw = nsc.analyse(rows, "pleural_effusion", ["ap"], 30)[0]
    w = nsc.analyse_weighted(rows, "pleural_effusion", ["ap"], 30)[0]
    assert unw > 0.6 and abs(w - 0.5) < 0.03
