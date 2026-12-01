"""Tách nguyên nhân mask mờ trên DRR: mật độ tổn thương (HU) và mức ảnh đổi nếu bỏ tổn thương.

Đọc cache DRR (chỉ M_positive, R_positive) và với mỗi pose dương qua luật của dấu hiệu, trên pixel của mask (pi2 > T2) đo:
  - HU trung bình dọc tia qua tổn thương: HU = 1000 * R2 / M2 - 1000 (R2 và M2 là phép chiếu mật độ và độ dài của loại 2; công thức
    ngược của hu_to_rho trong render.py, đúng khi HU nằm trong [-1000, 3000]);
  - phản thực tế: ảnh p đổi bao nhiêu mức xám 8-bit nếu thay tổn thương bằng mô phổi chứa khí. ASSUMPTION: HU_AIR = -800
    (đặt cứng, tham số --hu-air); thang xám lấy từ phân vị 1 và 99 của chính ảnh p (như dataset.to_uint8).
Chỉ mô tả; không đổi nhãn. Cách đọc: HU trung vị gần -800 hoặc mức đổi nhỏ (vài mức xám) nghĩa là tổn thương ít khác phổi chứa khí (kính mờ,
xẹp bán phần) hoặc mask ReX lấn vào vùng chưa đặc: mask khó học từ ảnh dù đúng chỗ; HU gần 0 mà mức đổi vẫn nhỏ: do độ dày.

    python scripts/diag/mask_density.py --sign consolidation --splits data/processed/source_splits/consolidation_Rm.yaml --drr-out data/processed/drr/consolidation --n-cases 80
Đầu ra: outputs/qc/mask_density_<dấu hiệu>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import dataset as D  # noqa: E402
from drr_pipeline import signs as SG  # noqa: E402
from drr_pipeline import train_data as T  # noqa: E402
from drr_pipeline.weighted import weighted_from_projections  # noqa: E402

GRAY_STEPS = (2, 5, 10)
HU_BINS = (-500.0, -100.0)


def pose_density(M, R, w, T2: float, min_px: int, hu_air: float = -800.0):
    """None nếu pose bị loại theo luật; ngược lại HU trên pixel mask và mức đổi xám của phản thực tế."""
    p, _, pi2, _ = weighted_from_projections(M, R, tuple(w), 0.0, T2)
    mask = pi2 > T2
    if int(mask.sum()) < max(min_px, 1):
        return None
    M = np.asarray(M, np.float64)
    R = np.asarray(R, np.float64)
    hu = 1000.0 * R[2][mask] / np.maximum(M[2][mask], 1e-9) - 1000.0
    R_cf = R.copy()
    R_cf[2] = M[2] * (hu_air + 1000.0) / 1000.0
    p_cf, _, _, _ = weighted_from_projections(M, R_cf, tuple(w), 0.0, T2)
    pos = p[p > 0]
    lo, hi = np.percentile(pos, [1.0, 99.0]) if pos.size else (0.0, 1.0)
    gray = (p - p_cf)[mask] / (hi - lo + 1e-12) * 255.0
    return {"hu": hu, "gray": gray}


def summarize(per_pose):
    if not per_pose:
        return {"n_poses": 0}
    hu = np.concatenate([s["hu"] for s in per_pose])
    gr = np.concatenate([s["gray"] for s in per_pose])
    pose_med_hu = np.array([np.median(s["hu"]) for s in per_pose])
    pose_med_gray = np.array([np.median(s["gray"]) for s in per_pose])
    return {"n_poses": len(per_pose), "n_mask_pixels": int(hu.size),
            "pose_median_hu": {"p10": float(np.percentile(pose_med_hu, 10)), "median": float(np.median(pose_med_hu)), "p90": float(np.percentile(pose_med_hu, 90))},
            "pixel_share_hu": {f"<{HU_BINS[0]:g}": float((hu < HU_BINS[0]).mean()), f"{HU_BINS[0]:g}..{HU_BINS[1]:g}": float(((hu >= HU_BINS[0]) & (hu < HU_BINS[1])).mean()),
                               f">={HU_BINS[1]:g}": float((hu >= HU_BINS[1]).mean())},
            "pose_median_gray_change": {"p10": float(np.percentile(pose_med_gray, 10)), "median": float(np.median(pose_med_gray)), "p90": float(np.percentile(pose_med_gray, 90))},
            "pixel_share_gray_change_ge": {str(g): float((gr >= g).mean()) for g in GRAY_STEPS}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--drr-out", type=Path, required=True)
    ap.add_argument("--profile", default="moderate")
    ap.add_argument("--view", default="ap")
    ap.add_argument("--n-cases", type=int, default=80)
    ap.add_argument("--poses-per-case", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hu-air", type=float, default=-800.0)
    ap.add_argument("--cases", nargs="+", default=None, help="chỉ đo các ca này (tên volume không .nii.gz), để so từng ca với mask_hu_native.py")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/qc")
    a = ap.parse_args(argv)
    sg = SG.load_sign(a.sign)
    mk = T.sign_source_kwargs(sg)
    w, T2, min_px = mk["weights"][0], mk["thresholds"][0], mk["min_px"]
    roles = T.load_roles(a.splits) or {}
    folds = T.load_splits(a.splits)
    cases = [c for f in folds.values() for c in f if roles.get(c, "positive") == "positive" and D.cache_path(a.drr_out, a.profile, a.view, c).exists()]
    if not cases:
        sys.exit("không có CT dương có cache trong " + str(a.drr_out))
    rng = np.random.default_rng(a.seed)
    if a.cases:
        miss = [c for c in a.cases if c not in cases]
        if miss:
            print("bỏ qua (không phải CT dương có cache):", miss)
        cases = [c for c in a.cases if c in cases]
        if not cases:
            sys.exit("không ca nào trong --cases có cache")
    else:
        cases = sorted(rng.choice(cases, min(a.n_cases, len(cases)), replace=False).tolist())
    per_pose, dropped = [], 0
    for c in cases:
        z = D.load_cache(D.cache_path(a.drr_out, a.profile, a.view, c))
        for i in rng.choice(len(z["M_positive"]), min(a.poses_per_case, len(z["M_positive"])), replace=False):
            s = pose_density(z["M_positive"][i], z["R_positive"][i], w, T2, min_px, a.hu_air)
            if s is None:
                dropped += 1
            else:
                s["case"] = c
                per_pose.append(s)
    per_case = {}
    for c in sorted({s["case"] for s in per_pose}):
        ps = [s for s in per_pose if s["case"] == c]
        per_case[c] = {"n_poses": len(ps), "median_of_pose_median_hu": float(np.median([np.median(s["hu"]) for s in ps])),
                       "median_of_pose_median_gray_change": float(np.median([np.median(s["gray"]) for s in ps]))}
    res = {"sign": a.sign, "weights": w, "T2": T2, "min_mask_px": min_px, "hu_air_assumed": a.hu_air, "n_cases": len(cases), "n_poses_dropped_by_rule": dropped, **summarize(per_pose), "per_case": per_case}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"mask_density_{a.sign}.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
