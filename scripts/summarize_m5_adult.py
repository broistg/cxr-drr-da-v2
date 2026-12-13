"""P1-M5A: tổng hợp theo luật đăng ký (docs/specs/P1-M5A-lmmd-adult.md). Không cần torch, không cần VinDr.

  python scripts/summarize_m5_adult.py          # đọc outputs/p1_m5_adult, ghi _summary.md và _summary.json vào đó
Chạy được sau mỗi bước: thiếu nhánh thì in kết luận tới bước đó. Một nhánh chỉ được đọc khi đủ 15 ô (5 fold đích x 3 seed).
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
from drr_pipeline import m5_adult as A  # noqa: E402
from drr_pipeline import nih_eval as N  # noqa: E402

PAIRS = (("M1-B0", "M1", "B0"), ("M5-M1", "M5", "M1"), ("M5c-M1", "M5c", "M1"), ("M5-M5c", "M5", "M5c"), ("M5-nullM5", "M5", "nullM5"))
EPOCHS = 30


def read_scores(path):
    with open(path, encoding="utf8", newline="") as f:
        return {r["image_id"]: float(r["score"]) for r in csv.DictReader(f)}


def collect(root: Path, rows, pred: str):
    """(ô theo nhánh, metrics theo nhánh)."""
    names = {t: [r["image"] for r in rows if r["fold"] == t] for t in A.T_FOLDS}
    cells, mets = {}, {}
    for mp in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(mp.read_text(encoding="utf8"))
        a = m["args"]
        v = A.variant_of(a)
        if not a.get("nih_target") or v not in A.VARIANTS:
            continue
        if m["epochs"] != EPOCHS or m["epochs_run"] != EPOCHS:
            sys.exit(f"{mp.parent.name}: {m['epochs_run']}/{m['epochs']} epoch, spec yêu cầu đúng {EPOCHS}")
        d, s, vf = read_scores(mp.parent / pred), int(a["seed"]), int(a["val_fold"])
        for t in ([t for t in A.T_FOLDS if t % A.S_FOLDS == vf] if v == "M1" else [int(a["target_fold"])]):
            if t % A.S_FOLDS != vf or (t, s) in cells.get(v, {}):
                sys.exit(f"{mp.parent.name}: ghép fold sai hoặc trùng ô {(t, s)}")
            cells.setdefault(v, {})[(t, s)] = np.array([d[n] for n in names[t]])
        mets.setdefault(v, []).append(m)
    return cells, mets


def f3(d):
    return f"{d['point']:+.3f} [{d['lo']:+.3f}; {d['hi']:+.3f}]"


def analyse(rows, sign, cells, n_boot, mode="PA"):
    y = np.array([float(r[sign] == "positive") for r in rows])
    X = np.array([[r["age"], r["age"] ** 2, r["sex"] == "F", r["view"] == "AP"] for r in rows], float)
    fold = np.array([r["fold"] for r in rows])
    b0 = B.b0_crossfit(X, y, fold)
    full = {v: c for v, c in cells.items() if A.complete(cells, v)}
    full["B0"] = {(t, 0): b0[fold == t] for t in A.T_FOLDS}
    C = A.Cells(rows, sign, full, mode)
    out = {"mode": mode, "mean": {v: C.ci(lambda p, v=v: C.mean(v, p), n_boot) for v in full},
           "sd": {v: float(np.std(list(C.table(v, C.full()).values()), ddof=1)) for v in full if v != "B0"}}
    for k, a, b in PAIRS:
        if a in full and b in full:
            out[k] = C.delta(a, b, n_boot)
    if "M1" not in full:
        out["verdict"] = "chưa đủ M1 (12 run): chưa đọc"
        return out
    out["gate1"] = A.gate1(out["mean"]["M1"]["point"], out["M1-B0"])
    if "M5-M1" in out:
        out["per_source_fold"] = C.per_source_fold("M5", "M1")
        null = out["mean"]["nullM5"]["point"] if "nullM5" in full else float("nan")
        out["verdict"] = A.verdict(out["gate1"], out["M5-M1"], out["per_source_fold"], out.get("M5-nullM5"), null, out.get("M5-M5c"))
    else:
        out["verdict"] = "cổng bước 1 ĐẠT: chạy bước 2 (M5)" if out["gate1"] else A.verdict(False, None, None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("outputs/p1_m5_adult"))
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/nih_adults/manifest.csv"))
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    rows = N.select(N.read_manifest(a.manifest), a.sign)
    last, mets = collect(a.root, rows, "predictions_test_last.csv")
    best, _ = collect(a.root, rows, "predictions_test.csv")
    res = {"primary": analyse(rows, a.sign, last, a.n_boot), "weighted": analyse(rows, a.sign, last, a.n_boot, "weighted"),
           "source_val": analyse(rows, a.sign, best, a.n_boot)}
    L = ["# P1-M5A: LMMD DRR -> X-quang người lớn (NIH), đông đặc", "",
         "Số ô đã có (cần 15 mỗi nhánh; 12 run M1 cho 15 ô): " + ", ".join(f"{v} {len(last.get(v, {}))}" for v in A.VARIANTS) + ". Nhánh thiếu ô không được đọc.", "",
         f"## Kết luận theo luật đăng ký (chỉ PA, epoch cuối): **{res['primary']['verdict']}**"]
    for title, key in (("Chính: chỉ PA, epoch cuối", "primary"), ("Phụ: gộp, trọng số tư thế, epoch cuối", "weighted"), ("Phụ: chỉ PA, checkpoint source_val", "source_val")):
        r = res[key]
        L += ["", f"## {title}", "", "| nhánh | AUROC [CI 95%] | SD giữa ô |", "|---|---|---|"]
        L += [f"| {v} | {m['point']:.3f} [{m['lo']:.3f}; {m['hi']:.3f}] | " + (f"{r['sd'][v]:.3f}" if v in r["sd"] else "-") + " |" for v, m in r["mean"].items()]
        L += [""] + [f"- {k}: {f3(r[k])}" for k, _, _ in PAIRS if k in r]
        if "per_source_fold" in r:
            L.append("- Δ(M5 − M1) theo fold CT nguồn: " + ", ".join(f"{g}: {d:+.3f}" for g, d in r["per_source_fold"].items()))
    for v in ("M5", "nullM5"):
        p = [m["history"][-1]["target_pseudo_pos_rate"] for m in mets.get(v, [])]
        if p:
            bad = sum(not A.COLLAPSE[0] <= q <= A.COLLAPSE[1] for q in p)
            L += ["", f"Nhãn giả dương của {v} ở epoch cuối: TB {np.mean(p):.3f}, từ {min(p):.3f} đến {max(p):.3f}; {bad}/{len(p)} run bị sụp (< 0,02 hoặc > 0,98)."]
    md = "\n".join(L) + "\n"
    (a.root / "_summary.md").write_text(md, encoding="utf8")
    (a.root / "_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
