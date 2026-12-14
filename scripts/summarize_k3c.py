"""P1-K3c: tổng hợp nguồn trộn (NIH thật + DRR) so với R1 và M1 theo luật đăng ký (docs/specs/P1-K3c-mixed-source.md mục 4). Không cần torch.

  python scripts/summarize_k3c.py --mx-root outputs/p1_k3c --r1-root outputs/p1_r1 --m1-root outputs/p1_t1
Ghi <mx-root>/_summary_k3c.md và .json. MX = 12 run (4 fold x seed 0-2, không xáo nhãn); MX-null = 4 run (seed 0). R1 và M1 như summarize_r1.py.
Δ = TB AUROC(MX) − TB AUROC(R1 hoặc M1) trên VinDr-PCXR mọi ảnh; CI 95% bootstrap theo ảnh (cùng chỉ số mẫu cho mọi nhánh).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drr_pipeline import metrics as Mx  # noqa: E402
from drr_pipeline import mixsrc as MXS  # noqa: E402
from drr_pipeline import p1_summary as S  # noqa: E402
import summarize_r1 as SR1  # noqa: E402


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def mx_runs(root: Path, sign: str):
    out = []
    for mp in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(mp.read_text(encoding="utf8"))
        a = m.get("args", {})
        if a.get("sign") == sign and a.get("mix_nih") and (mp.parent / "predictions_test.csv").exists():
            out.append({"run": mp.parent.name, "dir": mp.parent, "fold": int(a["val_fold"]), "seed": int(a["seed"]), "null": bool(a.get("shuffle_labels")), "m": m})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mx-root", type=Path, default=Path("outputs/p1_k3c"))
    ap.add_argument("--r1-root", type=Path, default=Path("outputs/p1_r1"))
    ap.add_argument("--m1-root", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = mx_runs(a.mx_root, a.sign)
    mx, mxn = [r for r in runs if not r["null"] and r["seed"] in (0, 1, 2)], [r for r in runs if r["null"]]
    r1 = [r for r in SR1.r1_runs(a.r1_root) if not r["null"]]
    for r in r1:
        r["fold"], r["seed"] = int(r["m"]["args"]["val_fold"]), int(r["m"]["args"]["seed"])
    m1 = [r for r in S.discover(a.m1_root, a.sign) if r["n"] == "all" and not r["null"] and r["seed"] in (0, 1, 2)]
    if not (mx and r1 and m1):
        sys.exit(f"thiếu run: MX {len(mx)}, R1 {len(r1)}, M1 {len(m1)}")
    ids, y, _ = S.load_vindr(mx[0]["dir"])

    def scores(rs):
        out = []
        for r in rs:
            i2, y2, s = S.load_vindr(r["dir"])
            if not np.array_equal(i2, ids):
                sys.exit(f"{r['run']} chấm tập ảnh VinDr khác")
            out.append(s)
        return np.stack(out)
    SX, SR, SM = scores(mx), scores(r1), scores(m1)
    SN = scores(mxn) if mxn else None
    au = lambda Sx, i=slice(None): np.array([Mx.auroc(y[i], s[i]) for s in Sx])   # noqa: E731
    aX, aR, aM = au(SX), au(SR), au(SM)
    b_r1 = S.bootstrap(lambda i: au(SX, i).mean() - au(SR, i).mean(), len(y), a.n_boot, a.seed)
    b_m1 = S.bootstrap(lambda i: au(SX, i).mean() - au(SM, i).mean(), len(y), a.n_boot, a.seed)
    b_mx = S.bootstrap(lambda i: au(SX, i).mean(), len(y), a.n_boot, a.seed)

    def by_fold(rs, A):
        return {f: float(np.mean([v for r, v in zip(rs, A) if r["fold"] == f])) for f in sorted({r["fold"] for r in rs})}
    fX, fR, fM = by_fold(mx, aX), by_fold(r1, aR), by_fold(m1, aM)
    ge = lambda fo: int(sum(fX[f] - fo[f] >= MXS.EQ for f in fX if f in fo))   # noqa: E731
    src_pa = float(np.mean([r["m"]["mix_heldout_auroc_PA"] for r in mx]))
    src_all = float(np.mean([r["m"]["mix_heldout_auroc"] for r in mx]))
    null_mean = float(au(SN).mean()) if SN is not None else float("nan")
    complete = len(mx) == 12 and len(mxn) == 4 and len(r1) >= 12 and len(m1) == 12
    ver = MXS.verdict_k3c({"delta": b_r1["point"], "lo": b_r1["lo"], "hi": b_r1["hi"]}, {"delta": b_m1["point"], "lo": b_m1["lo"], "hi": b_m1["hi"]},
                          b_mx["lo"], null_mean, src_pa, ge(fR), ge(fM), complete)
    L = ["# P1-K3c: nguồn trộn (NIH thật + DRR, 1:1) so với R1 và M1; đông đặc, đích VinDr-PCXR", "",
         f"MX {len(mx)} run, MX-null {len(mxn)} run, R1 {len(r1)} run, M1 (T1 gốc, N = tất cả) {len(m1)} run; {len(y)} ảnh VinDr ({int(y.sum())} dương). "
         f"CI 95% bootstrap theo ảnh ({a.n_boot} lần).", "",
         "| nhánh | AUROC VinDr TB ± SD | theo fold nguồn |", "|---|---|---|"]
    for nm, A, fo in (("MX (trộn)", aX, fX), ("R1 (NIH thật)", aR, fR), ("M1 (DRR)", aM, fM)):
        L.append(f"| {nm} | {A.mean():.3f} ± {np.std(A, ddof=1):.3f} | " + ", ".join(f"f{k} {v:.3f}" for k, v in fo.items()) + " |")
    if SN is not None:
        L.append(f"| MX-null | {au(SN).mean():.3f} | |")
    L += ["", f"- Δ MX − R1 = **{b_r1['point']:+.3f} [{b_r1['lo']:+.3f}, {b_r1['hi']:+.3f}]**, fold nguồn Δ ≥ +0,03: {ge(fR)}/{len(fX)}",
          f"- Δ MX − M1 = **{b_m1['point']:+.3f} [{b_m1['lo']:+.3f}, {b_m1['hi']:+.3f}]**, fold nguồn Δ ≥ +0,03: {ge(fM)}/{len(fX)}",
          f"- MX: TB {b_mx['point']:.3f}, CI95 [{b_mx['lo']:.3f}, {b_mx['hi']:.3f}] (cổng B0: cận dưới > {MXS.GATE})",
          f"- Điều kiện đọc: AUROC NIH giữ ra chỉ PA (MX, TB) **{f3(src_pa)}** (cần ≥ 0,70; toàn bộ {f3(src_all)}, mô tả); MX-null trên VinDr **{f3(null_mean)}** (cần ≤ 0,60).",
          "", f"## Kết luận theo luật đăng ký: **{ver['label']}**", ""]
    L += [f"- {'ĐẠT' if v else 'chưa đạt'}: {k}" for k, v in ver["conditions"].items()]
    L += ["", "Giới hạn: nhãn NIH do máy rút từ báo cáo; nhãn VinDr là hộp của một bác sĩ; MX thấy nhiều ảnh hơn R1 và M1 (tổng hai nguồn), nên 'trộn hơn' chưa tách được "
          "'DRR có ích' khỏi 'nhiều ảnh hơn'; số bước/epoch của MX gấp đôi R1 (batch 16 NIH + 16 DRR, epoch = một lượt qua NIH). CI chỉ phản ánh lấy mẫu tập chấm. "
          "Chọn thí nghiệm sau khi thấy số K1/K2."]
    md = "\n".join(L) + "\n"
    (a.mx_root / "_summary_k3c.md").write_text(md, encoding="utf8")
    (a.mx_root / "_summary_k3c.json").write_text(json.dumps({"mx": aX.tolist(), "r1": aR.tolist(), "m1": aM.tolist(), "delta_r1": b_r1, "delta_m1": b_m1, "mx_ci": b_mx,
                                                              "verdict": ver, "complete": complete}, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
