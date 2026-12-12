"""P1-T6: AUROC của M1 theo tầng tuổi trên NIH nhi + NIH người lớn, và đối chiếu chính người lớn − nhi (PA).

  python scripts/diagnose.py m1-nih-age --out-root outputs/p1_t1 --out outputs/p1_t1/_diag_m1_nih_age.md

Cần điểm NIH của CÙNG các run M1 (N tất cả) trên cả hai tập: nhi (`eval_nih.py --sign consolidation --all --out-root outputs/p1_t1`, mặc định ghi outputs/nih/consolidation)
và người lớn (`eval_nih.py ... --manifest data/processed/nih_adults/manifest.csv --cache data/processed/nih_adults/x256.npz --min-age 18 --max-age 200
--label "NIH người lớn" --out outputs/nih_adults`). Chỉ dùng run có điểm ở cả hai tập. Không cần GPU và không cần VinDr.
Quy tắc đọc: docs/specs/P1-T6-age-gap.md mục 5 (age_gap.verdict). Mô tả, không đổi cổng 0,688 của T1.
Sửa đổi 1 (probe tham chiếu, điều kiện (f)): cần đặc trưng ImageNet của cả hai tập (`scripts/extract_nih_feats.py`, mặc định outputs/nih_feats/resnet18_in_{peds,adults}.npz);
thiếu thì kết luận không bao giờ là "ủng hộ".
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import age_gap as G  # noqa: E402
from drr_pipeline import m1_diag as D  # noqa: E402
from drr_pipeline import m1b_summary as M  # noqa: E402
from drr_pipeline import nih_eval as N  # noqa: E402
from drr_pipeline import p1_summary as S  # noqa: E402


def collect(runs, peds_dir: Path, adult_dir: Path):
    """{run: (điểm nhi, điểm người lớn)} cho run có file predictions ở cả hai thư mục."""
    out, miss = {}, []
    for r in runs:
        pp, pa = peds_dir / f"{r['run']}_predictions.csv", adult_dir / f"{r['run']}_predictions.csv"
        if pp.exists() and pa.exists():
            out[r["run"]] = (G.read_predictions(pp), G.read_predictions(pa))
        else:
            miss.append(r["run"])
    return out, miss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--variant", default="m1")
    ap.add_argument("--peds-dir", type=Path, default=Path("outputs/nih/consolidation"))
    ap.add_argument("--adult-dir", type=Path, default=Path("outputs/nih_adults/consolidation"))
    ap.add_argument("--peds-manifest", type=Path, default=Path("data/processed/nih_peds/manifest.csv"))
    ap.add_argument("--adult-manifest", type=Path, default=Path("data/processed/nih_adults/manifest.csv"))
    ap.add_argument("--probe-feats", type=Path, nargs=2, default=[Path("outputs/nih_feats/resnet18_in_peds.npz"), Path("outputs/nih_feats/resnet18_in_adults.npz")],
                    help="đặc trưng ImageNet (nhi, người lớn) cho probe tham chiếu (sửa đổi 1)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    runs = [r for r in S.discover(a.out_root, a.sign) if r["n"] == "all" and M.variant_of(D.load_json(r["dir"] / "metrics.json").get("args", {})) == a.variant]
    real, null = [r for r in runs if not r["null"]], [r for r in runs if r["null"]]
    sc_real, miss_real = collect(real, a.peds_dir, a.adult_dir)
    sc_null, miss_null = collect(null, a.peds_dir, a.adult_dir)
    if not sc_real:
        sys.exit("không có run M1 thật (N tất cả) nào có điểm ở cả hai tập NIH: chạy eval_nih.py cho nhi và người lớn trước (xem đầu file)")
    if miss_real:
        print(f"cảnh báo: bỏ {len(miss_real)} run thật thiếu điểm ở một tập: {miss_real[:3]}...")
    rows = (N.select(N.read_manifest(a.peds_manifest), a.sign, G.ADULT_AGE) + N.select(N.read_manifest(a.adult_manifest), a.sign, None, G.ADULT_AGE))
    rows = G.join_rows(rows, a.sign)
    names = [r["image"] for r in rows]

    def mat(sc):
        out = []
        for pe, ad in sc.values():
            d = {**pe, **ad}
            miss = [n for n in names if n not in d]
            if miss:
                sys.exit(f"thiếu điểm cho {len(miss)} ảnh (vd {miss[:3]}): manifest và điểm không khớp")
            out.append(np.array([d[n] for n in names]))
        return out

    S_real = mat(sc_real)
    meta = G.meta_oof(rows)
    table = G.age_table(rows, S_real, meta, a.n_boot, a.seed)
    contrast = G.adult_vs_peds(rows, S_real, a.n_boot, a.seed, "PA")
    grad = G.gradient(rows, S_real)
    y = np.array([r["y"] for r in rows]); views = np.array([r["view"] for r in rows]); ad = np.array([r["age"] for r in rows]) >= G.ADULT_AGE
    if sc_null:
        sn = np.mean(np.stack(mat(sc_null)), axis=0)
        null_ad, null_pe = G._auroc(y[ad], sn[ad], views[ad], "PA"), G._auroc(y[~ad], sn[~ad], views[~ad], "PA")
    else:
        null_ad = null_pe = float("nan")
    probe = None
    if all(p.exists() for p in a.probe_feats):
        fd = {}
        for p in a.probe_feats:
            z = np.load(p, allow_pickle=False)
            fd.update(zip(z["names"].tolist(), z["F"]))
        miss = [n for n in names if n not in fd]
        if miss:
            sys.exit(f"thiếu đặc trưng probe cho {len(miss)} ảnh (vd {miss[:3]})")
        probe = G.probe_delta(rows, np.stack([fd[n] for n in names]))
    else:
        print("cảnh báo: chưa có đặc trưng probe (extract_nih_feats.py): điều kiện (f) không đạt, không thể 'ủng hộ'")
    ver = G.verdict(contrast, grad, null_ad, probe["delta"] if probe else float("nan"))
    md = G.markdown(table, contrast, grad, ver, len(sc_real), len(sc_null), null_ad, null_pe, probe)
    if not sc_null:
        md += "\nCHƯA có run null N tất cả với điểm ở cả hai tập NIH: điều kiện null chưa đạt, kết luận phải đọc là không đầy đủ.\n"
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf8")
        print("đã ghi:", a.out)


if __name__ == "__main__":
    main()
