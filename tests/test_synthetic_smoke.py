"""Dữ liệu giả (synthetic.py) đọc được bởi các lớp dữ liệu thật; chạy thử M1/M5/M5c khi có torch."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import signs as SG  # noqa: E402
from drr_pipeline import synthetic as SY  # noqa: E402
from drr_pipeline import target_crossfit as TC  # noqa: E402
from drr_pipeline import target_data as TD  # noqa: E402
from drr_pipeline import sign_labels as SL  # noqa: E402
from drr_pipeline import train_data as T  # noqa: E402


def test_synthetic_world_is_readable_by_real_loaders(tmp_path):
    SY.build(tmp_path, box_class="Consolidation", n_pos=4, n_neg=4, poses=3, size=32, n_img=40)
    sp = tmp_path / "source_splits.yaml"
    roles = T.load_roles(sp)
    val, tr = T.split_cases(sp, 0)
    mk = T.sign_source_kwargs(SG.load_sign("consolidation"))
    ds = T.SourceDRR(tmp_path / "drr", "moderate", ["ap"], tr, case_roles=roles, **mk)
    y = ds.labels()
    assert len(ds) == 6 * 3 and 0 < y.sum() < len(y) and ds.dropped == 0     # CT dương: chỉ tư thế dương; CT âm: chỉ tư thế thường
    img, lab = ds.get(int(np.argmax(y)), np.random.default_rng(0))
    assert img.dtype == np.uint8 and img.shape == (32, 32) and lab == 1
    rows = TD.read_manifest(tmp_path / "target")
    by = SL.classes_by_image(tmp_path / "target" / "annotations_train.csv")
    cf = TC.split_for_fold(rows, TC.read_folds(tmp_path / "target" / "crossfit.csv"), by, ["Consolidation"], 0)
    ev = {r["image_id"] for r in cf["eval"]}
    assert ev and not ev & {r["image_id"] for r in cf["pool"]}
    x, yy, _, _ = TD.load_png_split(tmp_path / "target", cf["eval"], TD.MAIN)
    assert x.shape[1:] == (32, 32) and set(yy.tolist()) <= {0, 1}


def _torch_ok() -> bool:
    try:                                                    # import thật: bản cài hỏng (lỗi DLL) cũng phải bỏ qua
        import torch, torchvision  # noqa: F401,E401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _torch_ok(), reason="cần torch + torchvision import được")
def test_m1_m5_m5c_run_end_to_end(tmp_path):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, str(ROOT / "scripts/make_synthetic_smoke.py"), "--out", str(tmp_path), "--run",
                        "--epochs", "3", "--warmup-epochs", "1"], capture_output=True, text=True, encoding="utf8", errors="replace", env=env)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
