import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qc_drr_rex", ROOT / "scripts/qc_drr_rex.py")
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)
H = W = 32


def _kind(rng, n, lesion):
    M = np.zeros((n, 3, H, W), np.float32)
    yy, xx = np.mgrid[:H, :W]
    body = (((yy - 16) / 14.0) ** 2 + ((xx - 16) / 12.0) ** 2) < 1
    M[:, 0] = body * rng.uniform(80, 100, (n, 1, 1))
    if lesion:
        M[:, 2] = ((((yy - 14) / 4.0) ** 2 + ((xx - 10) / 4.0) ** 2) < 1) * 5.0
    R = M * (0.3 + 0.4 * xx / W + 0.2 * yy / H)                                    # mật độ thay đổi theo vị trí (ảnh không phẳng)
    return M, R, rng.normal(0, 5, (n, 3)).astype(np.float32), rng.normal(0, 20, (n, 3)).astype(np.float32)


def _save(root, case, rng, lesion_pos=True, lesion_neg_normal=False, nan=False):
    f = root / "cache/moderate/ap" / f"{case}.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    d = {}
    for kind, les in (("normal", lesion_neg_normal), ("positive", lesion_pos)):
        M, R, rot, tr = _kind(rng, 4, les)
        if nan and kind == "positive":
            M[0, 0, 0, 0] = np.nan
        d.update({f"M_{kind}": M, f"R_{kind}": R, f"rot_{kind}": rot, f"trans_{kind}": tr})
    np.savez(f, **d)


def _setup(tmp_path, n=6):
    rng = np.random.default_rng(0)
    roles = {**{f"p{i}": "positive" for i in range(n)}, **{f"n{i}": "negative" for i in range(n)}}
    folds = {0: [f"p{i}" for i in range(n // 2)] + [f"n{i}" for i in range(n // 2)], 1: [f"p{i}" for i in range(n // 2, n)] + [f"n{i}" for i in range(n // 2, n)]}
    y = tmp_path / "s.yaml"
    y.write_text(yaml.safe_dump({"sign": "consolidation", "folds": folds, "roles": roles, "pairs": {f"p{i}": f"n{i}" for i in range(n)}}))
    root = tmp_path / "drr"
    for c, r in roles.items():
        _save(root, c, rng, lesion_pos=(r == "positive"))
    return y, root, rng


def _run(tmp_path, y, root, extra=()):
    out = tmp_path / "out"
    code = Q.main(["check", "--sign", "consolidation", "--splits", str(y), "--drr-out", str(root), "--out-dir", str(out), "--no-sheet", *extra])
    f = out / (f"consolidation_{y.stem}" + ("_sample" if "--sample" in extra else "") + ".json")
    return code, json.loads(f.read_text(encoding="utf8"))


def test_good_dataset_passes(tmp_path):
    y, root, _ = _setup(tmp_path)
    code, res = _run(tmp_path, y, root)
    assert code == 0 and res["errors"] == [] and res["n_ok"] == 12 and res["pos_kept_frac_median"] == 1.0


def test_errors(tmp_path):
    y, root, rng = _setup(tmp_path)
    (root / "cache/moderate/ap/p0.npz").unlink()                                   # thiếu cache
    _save(root, "n1", rng, lesion_pos=False, lesion_neg_normal=True)               # CT âm có nhãn
    _save(root, "p2", rng, lesion_pos=False)                                       # CT dương không có tổn thương
    _save(root, "p3", rng, nan=True)                                               # NaN
    code, res = _run(tmp_path, y, root)
    txt = "\n".join(res["errors"])
    assert code == 1
    for key in ("p0: THIẾU", "n1: CT ÂM có nhãn", "p3: M_positive có NaN"):
        assert key in txt, (key, txt)
    assert "p2" in res["unusable_positive"] and any("CT dương không có pose nào" in e for e in res["errors"])   # 1/5 > 2%: lỗi


def test_shortcut_warning_and_sample(tmp_path):
    y, root, rng = _setup(tmp_path, n=10)
    for i in range(10):                                                            # CT dương dày hơn hẳn: đặc trưng ray_len phân tách
        f = root / "cache/moderate/ap" / f"p{i}.npz"
        z = {k: v for k, v in np.load(f).items()}
        for kind in ("normal", "positive"):
            z[f"M_{kind}"][:, 0] *= 1.5
        np.savez(f, **z)
    code, res = _run(tmp_path, y, root)
    assert res["shortcut_auroc"]["ray_len"] > 0.9 and any("ray_len" in w for w in res["warnings"])
    code, res = _run(tmp_path, y, root, ["--sample", "8"])
    assert res["n_checked"] == 8


def test_compare_and_sheet(tmp_path):
    y, root, rng = _setup(tmp_path)
    other = tmp_path / "drr2"
    import shutil
    shutil.copytree(root, other)
    base = ["compare", "--a", str(tmp_path), "--b", str(tmp_path), "--sign", "x"]
    (tmp_path / "A/consolidation").mkdir(parents=True)
    shutil.copytree(root, tmp_path / "A/consolidation", dirs_exist_ok=True)
    shutil.copytree(other, tmp_path / "B/consolidation", dirs_exist_ok=True)
    args = ["compare", "--a", str(tmp_path / "A"), "--b", str(tmp_path / "B"), "--sign", "consolidation"]
    assert Q.main(args) == 0
    f = tmp_path / "B/consolidation/cache/moderate/ap/p1.npz"
    z = {k: v for k, v in np.load(f).items()}
    good = {k: v.copy() for k, v in z.items()}
    z["M_positive"] = z["M_positive"] + 1.0
    np.savez(f, **z)
    assert Q.main(args) == 1
    # nhiễu GPU nhỏ (1e-5 thang): lệch từng phần tử nhưng dưới ngưỡng thang và nhãn -> qua
    noisy = {k: (v * (1 + 1e-5 * rng.standard_normal(v.shape))).astype(v.dtype) if k[:2] in ("M_", "R_") else v   # nhân: tia không qua voxel nào vẫn bằng 0
             for k, v in good.items()}
    np.savez(f, **noisy)
    assert Q.main(args) == 0
    from pathlib import Path as P
    per, errs = Q.check_cases(root, "moderate", "ap", ["p0", "n0"], {"p0": "positive", "n0": "negative"}, [1.0, 1.0, 1.0], 0.0, 25)
    Q.contact_sheet(per, tmp_path / "s.png", n_each=2)
    assert (tmp_path / "s.png").stat().st_size > 1000


def test_unusable_positive_below_threshold_is_warning(tmp_path):
    y, root, rng = _setup(tmp_path, n=6)
    _save(root, "p2", rng, lesion_pos=False)
    code, res = _run(tmp_path, y, root, ["--max-unusable-frac", "0.5"])
    assert code == 0 and "p2" in res["unusable_positive"] and any("không có pose nào" in w for w in res["warnings"])


def test_orientation_note():
    rng = np.random.default_rng(0)
    consistent = rng.normal(5, 1, 100)                       # ảnh thật: 100% dấu dương
    noise = rng.normal(0, 1, 100)                            # đặc trưng nhiễu: ~50/50
    assert Q.orientation_note(consistent, consistent)["warning"] is None
    assert Q.orientation_note(-consistent, consistent)["warning"] and "lật" in Q.orientation_note(-consistent, consistent)["warning"]
    mixed = np.concatenate([consistent[:70], -consistent[:30]])
    assert "không đồng nhất" in Q.orientation_note(mixed, consistent)["warning"]
    n = Q.orientation_note(consistent, noise)                # ảnh thật không nhất quán: bỏ qua
    assert n["warning"] is None and "KHÔNG phân biệt" in n["note"]
    assert Q.orientation_note(consistent, None)["warning"] is None
