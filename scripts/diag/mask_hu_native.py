"""HU bên trong mask ReX ngay trên CT gốc (trước DiffDRR): tách lỗi mask ReX khỏi lỗi bộ sinh DRR.

mask_density.py đo HU trung bình dọc tia từ cache DRR (đã qua DiffDRR, resample, chiếu). Script này đo HU của CHÍNH các voxel trong mask trên CT đã chuẩn hóa
(`prepare_ctrate_case.py` ghi ra data/processed/oriented/<dấu hiệu>/ct và labels), không qua DiffDRR:
  - lõi: mask co lại k voxel (mặc định 2) để loại hiệu ứng rìa (thể tích từng phần, mask ReX thô);
  - đối chứng: mask lật theo từng trục (x, y, z) trong cùng khối. CHỈ lật x (trái–phải) diễn giải được: mask đúng bên phải đặc hơn bản lật. Lật y (trước–sau) và z
    (đầu–chân) đưa mask vào xương, tim, gan nên HU cao là bình thường, không dùng để kết luận.
Cách đọc (so với kết quả mask_density: trung vị HU dọc tia −350):
  - HU trên CT gốc cũng thấp (trung vị cỡ −300 đến −400, lõi vẫn thấp), mask lật không khác nhiều: nội dung mask ReX vốn lẫn khí/kính mờ hoặc mask không bám chính xác; lỗi không do bộ sinh DRR.
  - HU trên CT gốc cao (≈ mô mềm, > −100) và mask thật đặc hơn hẳn mask lật, nhưng HU dọc tia DRR vẫn thấp: nghi bước resample/căn chỉnh/chiếu của DRR.
  - Mask thật không đặc hơn bản lật x: nghi mask lật trái–phải so với CT (kiểm laterality).
Chỉ mô tả, trên vài ca: không đủ để kết luận thống kê. CT-RATE/ReX là dữ liệu phái sinh: không chia sẻ ngoài nhóm.

    python scripts/diag/mask_hu_native.py --oriented data/processed/oriented/consolidation
Đầu ra: outputs/qc/mask_hu_native_<tên thư mục>.json. Cần nibabel.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HU_BINS = (-500.0, -100.0)


def erode(mask: np.ndarray, k: int) -> np.ndarray:
    """Co mask k voxel theo láng giềng 6 (không cần scipy); biên khối được coi là ngoài mask."""
    m = mask.astype(bool)
    for _ in range(k):
        p = np.pad(m, 1, constant_values=False)
        m = (m & p[2:, 1:-1, 1:-1] & p[:-2, 1:-1, 1:-1] & p[1:-1, 2:, 1:-1] & p[1:-1, :-2, 1:-1] & p[1:-1, 1:-1, 2:] & p[1:-1, 1:-1, :-2])
    return m


def hu_stats(hu: np.ndarray, mask: np.ndarray) -> dict:
    v = hu[mask.astype(bool)].astype(np.float64)
    if v.size == 0:
        return {"n_voxels": 0}
    return {"n_voxels": int(v.size), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            f"share<{HU_BINS[0]:g}": float((v < HU_BINS[0]).mean()), f"share{HU_BINS[0]:g}..{HU_BINS[1]:g}": float(((v >= HU_BINS[0]) & (v < HU_BINS[1])).mean()),
            f"share>={HU_BINS[1]:g}": float((v >= HU_BINS[1]).mean())}


def analyze_case(hu: np.ndarray, lab: np.ndarray, erode_k: int = 2) -> dict:
    mask = lab > 0
    if hu.shape != mask.shape:
        raise ValueError(f"CT {hu.shape} khác nhãn {mask.shape}")
    out = {"mask": hu_stats(hu, mask), f"core_erode{erode_k}": hu_stats(hu, erode(mask, erode_k))}
    for ax, name in enumerate("xyz"):
        out[f"flip_{name}"] = hu_stats(hu, np.flip(mask, axis=ax))
    return out


def pooled(per_case: dict, key: str) -> float:
    vals = [c[key]["median"] for c in per_case.values() if c[key].get("n_voxels", 0) > 0]
    return float(np.median(vals)) if vals else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oriented", type=Path, required=True, help="thư mục có ct/ và labels/ (data/processed/oriented/<dấu hiệu>)")
    ap.add_argument("--erode", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/qc"))
    a = ap.parse_args(argv)
    import nibabel as nib
    files = sorted((a.oriented / "labels").glob("*.nii.gz"))
    if not files:
        sys.exit(f"không có nhãn trong {a.oriented / 'labels'}")
    per_case = {}
    for f in files:
        ct = a.oriented / "ct" / f.name
        if not ct.exists():
            print("bỏ qua (thiếu CT):", f.name)
            continue
        hu = np.asarray(nib.load(str(ct)).dataobj)
        lab = np.asarray(nib.load(str(f)).dataobj)
        if not (lab > 0).any():
            print("bỏ qua (nhãn rỗng):", f.name)
            continue
        per_case[f.name.removesuffix(".nii.gz")] = analyze_case(hu, lab, a.erode)
    keys = ["mask", f"core_erode{a.erode}", "flip_x", "flip_y", "flip_z"]
    res = {"n_cases": len(per_case), "median_of_case_median_hu": {k: pooled(per_case, k) for k in keys}, "cases": per_case}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"mask_hu_native_{a.oriented.name}.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps({"n_cases": res["n_cases"], "median_of_case_median_hu": res["median_of_case_median_hu"]}, indent=1))
    for n, c in per_case.items():
        print(n, "| mask", round(c["mask"]["median"]), "| lõi", round(c[keys[1]].get("median", float("nan"))), "| lật x/y/z",
              *[round(c[k].get("median", float("nan"))) for k in ("flip_x", "flip_y", "flip_z")])
    return res


if __name__ == "__main__":
    main()
