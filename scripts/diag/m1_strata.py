"""Chẩn đoán M1 (việc 6): AUROC của M1 trên VinDr-PCXR theo tầng thiết bị (MONOCHROME1) và tuổi, cạnh B0 metadata ngoài-fold trên CÙNG ảnh.

  python scripts/diagnose.py m1-strata --out-root outputs/p1_t1 --out outputs/p1_t1/_diag_m1_strata.md

Điểm M1 lấy từ predictions_test.csv của các run `--target-fold all` (ảnh dương/âm). B0 metadata = tuổi, MONOCHROME1, kích thước ảnh gốc (+ cột chỉ báo thiếu)
bằng hồi quy logistic ngoài-fold theo crossfit.csv (b0.b0_crossfit); `--image-stats` thêm B0 đầy đủ (cần PNG tiền xử lý). B0 khớp trên TOÀN tập rồi chấm trong
từng tầng (không khớp lại theo tầng). SAU KHI thấy số: mô tả, không đổi cổng 0,688. Cần manifest.csv và crossfit.csv của VinDr-PCXR (DUA: chạy trên máy đã ký).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import b0 as B  # noqa: E402
from drr_pipeline import m1_diag as D  # noqa: E402
from drr_pipeline import m1b_summary as M  # noqa: E402
from drr_pipeline import p1_summary as S  # noqa: E402
from drr_pipeline import target_crossfit as TC  # noqa: E402
from drr_pipeline import target_data as TD  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--sign", default="", help="mặc định suy từ --variant (m1/m1_onepose: consolidation; m1_w113: consolidation_w113; m1_vis*: consolidation_vis)")
    ap.add_argument("--variant", default="m1", help="m1 = M1 gốc; hoặc m1_w113 | m1_vis | m1_onepose | m1_vis_onepose (P1-M1b; chọn theo args)")
    ap.add_argument("--match", default="", help="(tùy chọn) chuỗi con của tên run; M1 N tất cả được chọn theo args (không có max_train_cases), không theo tên")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--crossfit", type=Path, default=ROOT / "data/processed/vindr_pcxr/crossfit.csv")
    ap.add_argument("--image-stats", action="store_true", help="thêm B0 đầy đủ (7 yếu tố, đọc PNG)")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.sign = a.sign or M.SIGN_OF_VARIANT.get(a.variant, "consolidation")
    runs = [r for r in S.discover(a.out_root, a.sign) if not r["null"] and r["n"] == "all" and a.match in r["run"]
            and M.variant_of(D.load_json(r["dir"] / "metrics.json").get("args", {})) == a.variant]
    if not runs:
        sys.exit("không có run a0 thật khớp --match")
    ids0, y, _ = S.load_vindr(runs[0]["dir"])
    scores = []
    for r in runs:
        ids, yy, s = S.load_vindr(r["dir"])
        if not np.array_equal(ids, ids0):
            sys.exit(f"run {r['run']} chấm tập ảnh khác")
        scores.append(s)
    by_id = {m["image_id"]: m for m in TD.read_manifest(a.vindr_dir)}
    rows = [by_id[i] for i in ids0]
    folds = TC.read_folds(a.crossfit)
    keep = np.array([i in folds for i in ids0])
    if not keep.all():
        print(f"bỏ {int((~keep).sum())} ảnh không có trong crossfit.csv (khác tập chấm của split_all)")
    rows = [r for r, k in zip(rows, keep) if k]
    ids, y, scores = ids0[keep], y[keep], [s[keep] for s in scores]
    fold_ids = np.array([folds[i] for i in ids])
    age = TD.age_months(rows)
    X = np.full((len(rows), 3), np.nan)
    for k, m in enumerate(rows):
        X[k, 0] = B._num(m.get("age_months"))
        X[k, 1] = 1.0 if str(m.get("photometric", "")).upper().endswith("1") else 0.0
        r_, c_ = B._num(m.get("rows")), B._num(m.get("cols"))
        X[k, 2] = float(np.log(r_ * c_)) if r_ > 0 and c_ > 0 else np.nan
    extra = {"b0_meta": B.b0_crossfit(X, y, fold_ids)}
    names = ["b0_meta"]
    if a.image_stats:
        extra["b0_full"] = B.b0_crossfit(B.factor_matrix(rows, a.vindr_dir), y, fold_ids)
        names.append("b0_full")
    masks = D.strata_masks([m.get("photometric", "") for m in rows], age)
    tab = D.strata_table(y, scores, masks, extra, n_boot=a.n_boot)
    md = D.strata_markdown(tab, names)
    md += f"\n{len(runs)} run M1 (N tất cả), {len(y)} ảnh, {int(y.sum())} dương. Cột b0_*: AUROC của B0 ngoài-fold trên cùng ảnh trong tầng.\n"
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf8")
        print("đã ghi:", a.out)


if __name__ == "__main__":
    main()
