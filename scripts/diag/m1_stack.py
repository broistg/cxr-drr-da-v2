"""Chẩn đoán M1 (việc 1b): M1 có BỔ SUNG thông tin cho B0 metadata không? (SAU KHI thấy số; không đổi cổng 0,688)

  python scripts/diagnose.py m1-stack --out-root outputs/p1_t1 --out outputs/p1_t1/_diag_m1_stack.md [--image-stats]

Với mỗi run M1 (N tất cả, chọn theo args như m1-strata): hồi quy logistic ngoài-fold (cùng crossfit.csv) trên [metadata, logit(điểm M1)], so với metadata một mình,
Δ AUROC ghép cặp theo ảnh. Kèm đối chứng: cột M1 bị hoán vị ngẫu nhiên (Δ phải ~0) và bảng theo tầng thiết bị/tuổi (AUROC của B0 và của B0+M1 trên cùng ảnh).
Cần manifest.csv và crossfit.csv của VinDr-PCXR (DUA: chạy trên máy đã ký). Không cần GPU.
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
    ap.add_argument("--sign", default="")
    ap.add_argument("--variant", default="m1", help="m1 = M1 gốc hoặc một biến thể P1-M1b (chọn theo args)")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--crossfit", type=Path, default=ROOT / "data/processed/vindr_pcxr/crossfit.csv")
    ap.add_argument("--image-stats", action="store_true", help="dùng B0 đầy đủ (7 yếu tố, đọc PNG) thay cho metadata 3 yếu tố")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.sign = a.sign or M.SIGN_OF_VARIANT.get(a.variant, "consolidation")
    runs = [r for r in S.discover(a.out_root, a.sign) if not r["null"] and r["n"] == "all"
            and M.variant_of(D.load_json(r["dir"] / "metrics.json").get("args", {})) == a.variant]
    if not runs:
        sys.exit("không có run a0 thật (N tất cả) khớp --variant")
    ids0, y, _ = S.load_vindr(runs[0]["dir"])
    scores = []
    for r in runs:
        ids, yy, s = S.load_vindr(r["dir"])
        if not np.array_equal(ids, ids0):
            sys.exit(f"run {r['run']} chấm tập ảnh khác")
        scores.append(s)
    by_id = {m["image_id"]: m for m in TD.read_manifest(a.vindr_dir)}
    folds = TC.read_folds(a.crossfit)
    keep = np.array([i in folds for i in ids0])
    rows = [by_id[i] for i, k in zip(ids0, keep) if k]
    ids, y, scores = ids0[keep], y[keep], [s[keep] for s in scores]
    fold_ids = np.array([folds[i] for i in ids])
    if a.image_stats:
        X, name = B.factor_matrix(rows, a.vindr_dir), "b0_full"
    else:
        X = np.full((len(rows), 3), np.nan)
        for k, m in enumerate(rows):
            X[k, 0] = B._num(m.get("age_months"))
            X[k, 1] = 1.0 if str(m.get("photometric", "")).upper().endswith("1") else 0.0
            r_, c_ = B._num(m.get("rows")), B._num(m.get("cols"))
            X[k, 2] = float(np.log(r_ * c_)) if r_ > 0 and c_ > 0 else np.nan
        name = "b0_meta"
    base = B.b0_crossfit(X, y, fold_ids)
    stacks = [D.stack_scores(X, y, fold_ids, s, B.b0_crossfit) for s in scores]
    rng = np.random.default_rng(a.seed)
    controls = [D.stack_scores(X, y, fold_ids, rng.permutation(s), B.b0_crossfit) for s in scores]
    res = D.stack_pair_summary(y, base, stacks, controls, n_boot=a.n_boot, seed=a.seed)
    md = D.stack_markdown(res, name)
    masks = D.strata_masks([m.get("photometric", "") for m in rows], TD.age_months(rows))
    tab = D.strata_table(y, scores, masks, {name: base, f"{name}+M1": np.mean(np.stack(stacks), axis=0)}, n_boot=a.n_boot, seed=a.seed)
    md += "\n## Theo tầng (mô tả)\n\n" + D.strata_markdown(tab, [name, f"{name}+M1"]).split("\n", 3)[3]
    md += f"\n{len(runs)} run ({a.variant}), {len(y)} ảnh, {int(y.sum())} dương. Cột {name}+M1: TB điểm ghép của các run.\n"
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf8")
        print("đã ghi:", a.out)


if __name__ == "__main__":
    main()
