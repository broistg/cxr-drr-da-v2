"""Tách nguyên nhân mask mờ trên DRR: độ dày (pi2) hay mật độ/chất lượng mask.

Đọc JSON của mask_check.py (outputs/qc/mask_<dấu hiệu>.json) và so độ nhìn thấy của mask (visibility_all)
với số pixel mask và tỉ lệ pixel có pi2 >= 0,05 theo từng pose.
  - visibility tăng rõ khi tỉ lệ pixel dày tăng: nguyên nhân là độ dày -> biến thể T2 cao hơn có lý.
  - visibility vẫn thấp ở nhóm pose dày: nguyên nhân là mật độ hoặc mask ReX thô -> đổi T2 không cứu được.
Cách chạy: python scripts/diag/mask_vis_vs_thick.py outputs/qc/mask_consolidation.json
"""
import json
import sys
from pathlib import Path

import numpy as np


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def analyze(poses):
    vis = np.array([p["visibility_all"] for p in poses], float)
    n = np.array([p["n_mask"] for p in poses], float)
    thick = np.array([1 - p["faint"]["pi2<0.05"] for p in poses], float)
    ok = ~np.isnan(vis)
    out = {"n_poses": int(len(poses)), "n_poses_with_visibility": int(ok.sum())}
    if ok.sum() < 6:
        out["note"] = "quá ít pose có visibility để đọc"
        return out
    for name, x in (("n_mask", n), ("share_pi2_ge_0.05", thick)):
        out[f"spearman_visibility_vs_{name}"] = round(float(np.corrcoef(_rank(x[ok]), _rank(vis[ok]))[0, 1]), 3)
    hi = ok & (thick >= np.nanmedian(thick[ok]))
    lo = ok & ~hi
    out["median_visibility_thick_half"] = round(float(np.median(vis[hi])), 3)
    out["median_visibility_thin_half"] = round(float(np.median(vis[lo])), 3)
    return out


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 1:
        sys.exit(__doc__)
    res = analyze(json.loads(Path(a[0]).read_text(encoding="utf8"))["poses"])
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
