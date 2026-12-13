"""P1-R1: tổng hợp theo luật đăng ký (spec mục 4-5). Không cần torch.

  python scripts/summarize_r1.py --r1-root outputs/p1_r1 --m1-root outputs/p1_t1
Ghi <r1-root>/_summary_r1.md và .json. M1 = 12 run N = tất cả của T1 GỐC (seed 0-2, không xáo nhãn), như spec mục 4.
Δ = TB AUROC(R1) − TB AUROC(M1) trên VinDr-PCXR mọi ảnh; CI 95% bootstrap theo ảnh (cùng chỉ số mẫu cho hai nhánh; mỗi lần tính TB theo run rồi lấy hiệu).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import b0 as B  # noqa: E402
from drr_pipeline import metrics as Mx  # noqa: E402
from drr_pipeline import nih_eval as N  # noqa: E402
from drr_pipeline import p1_summary as S  # noqa: E402
from drr_pipeline import target_data as TD  # noqa: E402

READ_SRC_MIN, READ_NULL_MAX, EQ, GATE = 0.70, 0.60, 0.03, 0.688
AGE_BINS = (("<6 tháng", 0, 6), ("6-12", 6, 12), ("12-24", 12, 24), (">=24", 24, 1e9))


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def r1_runs(root: Path):
    out = []
    for mp in sorted(Path(root).glob("r1_*/metrics.json")):
        m = json.loads(mp.read_text(encoding="utf8"))
        if (mp.parent / "predictions_test.csv").exists() and not m["args"].get("max_train"):
            out.append({"run": mp.parent.name, "dir": mp.parent, "null": bool(m["args"].get("shuffle_labels")), "m": m})
    return out


def verdict(d, lo, hi, r1_mean, src_mean, null_mean):
    if not (np.isfinite(src_mean) and src_mean >= READ_SRC_MIN) or not (np.isfinite(null_mean) and null_mean <= READ_NULL_MAX):
        return "không đọc (điều kiện đọc không đạt)", "-", "-"
    if d >= EQ and lo > 0:
        q1 = "X-quang người lớn thật tốt hơn DRR"
    elif lo > -EQ and hi < EQ:
        q1 = "tương đương"
    elif d <= -EQ and hi < 0:
        q1 = "DRR tốt hơn"
    else:
        q1 = "không kết luận"
    q2 = "R1 vượt đường tắt (> 0,688)" if r1_mean > GATE else "R1 cũng không vượt B0 (≤ 0,688)"
    if r1_mean <= GATE and q1 in ("tương đương", "DRR tốt hơn"):
        comb = "nút thắt chính không phải độ thật của DRR mà là khoảng cách người lớn → trẻ nhỏ / bộ dữ liệu / nhãn VinDr; DRR ngang X-quang người lớn thật như nguồn"
    elif r1_mean > GATE and q1 == "X-quang người lớn thật tốt hơn DRR":
        comb = "độ thật của DRR là nút thắt chính"
    else:
        comb = "tổ hợp khác: báo như trên, không thêm diễn giải (spec mục 5)"
    return q1, q2, comb


def source_meta_baseline(manifest: Path, sign: str):
    """Mốc mô tả: logistic [tuổi, tuổi², giới, AP] ngoài-fold (cùng fold R1) trên nguồn NIH người lớn: phần AUROC nguồn mà metadata/tư thế tự giải thích."""
    rows = N.read_manifest(manifest)
    X = np.array([[r["age"], r["age"] ** 2, 1.0 if r["sex"] == "F" else 0.0, 1.0 if r["view"] == "AP" else 0.0] for r in rows])
    y = np.array([1 if r[sign] == "positive" else 0 for r in rows])
    f = np.array([r["fold"] for r in rows])
    s = B.b0_crossfit(X, y, f)
    pa = np.array([r["view"] == "PA" for r in rows])
    return Mx.auroc(y, s), Mx.auroc(y[pa], s[pa])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r1-root", type=Path, default=Path("outputs/p1_r1"))
    ap.add_argument("--m1-root", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/processed/nih_r1/manifest.csv")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = r1_runs(a.r1_root)
    real, null = [r for r in runs if not r["null"]], [r for r in runs if r["null"]]
    m1 = [r for r in S.discover(a.m1_root, a.sign) if r["n"] == "all" and not r["null"] and r["seed"] in (0, 1, 2)]
    if not real or not m1:
        sys.exit(f"thiếu run: R1 {len(real)}, M1 {len(m1)}")
    ids, y, _ = S.load_vindr(real[0]["dir"])

    def scores(rs):
        out = []
        for r in rs:
            i2, y2, s = S.load_vindr(r["dir"])
            if not np.array_equal(i2, ids):
                sys.exit(f"{r['run']} chấm tập ảnh VinDr khác")
            out.append(s)
        return np.stack(out)
    SR, SM = scores(real), scores(m1)
    SN = scores(null) if null else None
    au = lambda Sx, i=slice(None): np.array([Mx.auroc(y[i], s[i]) for s in Sx])   # noqa: E731
    aR, aM = au(SR), au(SM)
    stat = lambda i: au(SR, i).mean() - au(SM, i).mean()                          # noqa: E731
    b = S.bootstrap(stat, len(y), a.n_boot, a.seed)
    src = np.array([r["m"]["heldout_auroc"] for r in real])
    src_pa = np.array([r["m"]["heldout_auroc_PA"] for r in real])
    null_mean = float(au(SN).mean()) if SN is not None else float("nan")
    q1, q2, comb = verdict(b["point"], b["lo"], b["hi"], aR.mean(), src_pa.mean(), null_mean)      # sửa đổi 1 (2026-12-13): điều kiện đọc theo AUROC giữ ra chỉ PA
    complete = len(real) == 12 and len(null) == 4 and len(m1) == 12
    meta_all, meta_pa = source_meta_baseline(a.manifest, a.sign) if a.manifest.exists() else (float("nan"), float("nan"))

    L = ["# P1-R1: nguồn X-quang người lớn thật (NIH) so với nguồn DRR (M1, T1), đông đặc, đích VinDr-PCXR", "",
         f"R1 {len(real)} run, Null-R1 {len(null)} run, M1 (T1 gốc, N = tất cả, seed 0-2) {len(m1)} run; {len(y)} ảnh VinDr ({int(y.sum())} dương). "
         f"CI 95% bootstrap theo ảnh ({a.n_boot} lần).", "",
         "| nhánh | AUROC VinDr TB ± SD | AP TB | độ nhạy @ đặc hiệu 90 % (ngưỡng val) |", "|---|---|---|---|"]
    for nm, rs, A in (("R1", real, aR), ("M1 (T1)", m1, aM), ("Null-R1", null, au(SN) if SN is not None else np.array([]))):
        if len(A):
            ms = [json.loads((Path(r["dir"]) / "metrics.json").read_text(encoding="utf8"))["test"] for r in rs]
            L.append(f"| {nm} | {A.mean():.3f} ± {np.std(A, ddof=1) if len(A) > 1 else float('nan'):.3f} | {np.mean([m['average_precision'] for m in ms]):.3f} | "
                     f"{np.mean([m['sensitivity_at_that_threshold'] for m in ms]):.3f} |")
    L += ["", f"- Điều kiện đọc (sửa đổi 1): AUROC NIH người lớn giữ ra **chỉ PA** (R1, TB) **{src_pa.mean():.3f}** (cần ≥ 0,70; toàn bộ {src.mean():.3f}, mô tả); "
          f"Null-R1 trên VinDr **{f3(null_mean)}** (cần ≤ 0,60).",
          f"- Mốc mô tả: logistic [tuổi, tuổi², giới, AP] ngoài-fold trên nguồn NIH: AUROC {f3(meta_all)} (chỉ PA {f3(meta_pa)}). "
          "Nếu AUROC giữ ra của R1 gần mốc này thì R1 học chủ yếu tư thế/bệnh cảnh, không phải tổn thương.",
          f"- Δ = R1 − M1 = **{b['point']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]**.", "",
          f"## Kết luận theo luật đăng ký{'' if complete else ' (CHƯA HOÀN TẤT: chỉ mô tả)'}", "",
          f"- Q1: **{q1}**", f"- Q2: **{q2}**", f"- Cách đọc chung: {comb}"]
    # tầng (mô tả)
    man = {r["image_id"]: r for r in TD.read_manifest(a.vindr_dir)}
    phot = np.array([man[i].get("photometric", "") for i in ids])
    age = TD.age_months([man[i] for i in ids])
    L += ["", "## Theo tầng VinDr (mô tả)", "", "| tầng | dương / âm | R1 | M1 |", "|---|---|---|---|"]
    strata = [("MONOCHROME1", phot == "MONOCHROME1"), ("MONOCHROME2", phot == "MONOCHROME2")] + [(f"tuổi {n}", (age >= lo) & (age < hi)) for n, lo, hi in AGE_BINS]
    for nm, m in strata:
        if y[m].sum() and (1 - y[m]).sum():
            L.append(f"| {nm} | {int(y[m].sum())} / {int((1 - y[m]).sum())} | {au(SR, m).mean():.3f} | {au(SM, m).mean():.3f} |")
    nih = [r["m"].get("nih_peds") for r in real if r["m"].get("nih_peds")]
    if nih:
        g = lambda k: np.mean([x["point"][k] for x in nih])   # noqa: E731
        L += ["", f"NIH nhi (mô tả; cùng bệnh viện/cách rút nhãn với nguồn R1 nên R1 có lợi thế, không so với M1): gộp {g('auroc'):.3f}, trọng số tư thế "
              f"{g('auroc_weighted'):.3f}, PA {g('auroc_PA'):.3f}, AP {g('auroc_AP'):.3f} ({len(nih)} run)."]
    L += ["", "Giới hạn: nhãn NIH do máy rút từ báo cáo (Consolidation lẫn Infiltration/Pneumonia); nhãn VinDr là hộp của một bác sĩ; nguồn có lệch tư thế "
          "(dương AP nhiều hơn âm). Số ảnh dương nguồn khác M1; R1 là mốc 'dữ liệu thật công khai sẵn có', không phải so sánh cùng cỡ."]
    md = "\n".join(L) + "\n"
    (a.r1_root / "_summary_r1.md").write_text(md, encoding="utf8")
    (a.r1_root / "_summary_r1.json").write_text(json.dumps({"r1": aR.tolist(), "m1": aM.tolist(), "null": au(SN).tolist() if SN is not None else [],
                                                            "delta": b, "heldout": src.tolist(), "q1": q1, "q2": q2, "complete": complete},
                                                           ensure_ascii=False, indent=1), encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
