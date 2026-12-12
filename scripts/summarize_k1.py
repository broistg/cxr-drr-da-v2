"""P1-K1: tổng hợp 15 ô (5 fold đích x 3 seed) theo luật đăng ký (spec mục 5). Không cần torch, không cần GPU.

  python scripts/summarize_k1.py --root outputs/p1_k1 [--n-boot 1000]
Ghi <root>/_summary_k1.md và _summary_k1.json. Đọc kèm <root>/_neardup.md (kiểm gần trùng, `diagnose.py k1-neardup`).
Luật ở K = 20; đường cong theo K, PL-K, tầng MONOCHROME1 và NIH nhi chỉ là mô tả.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import k1  # noqa: E402
from drr_pipeline import metrics as Mx  # noqa: E402


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def nih_block(root: Path) -> list:
    from drr_pipeline import nih_eval as N
    per = {}
    for p in sorted(root.glob("cell_k*_s*/nih_peds_predictions.csv")):
        with open(p, encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        for c in [c for c in rows[0] if c not in ("image", "patient_id", "view", "label")]:
            y = np.array([int(r["label"]) for r in rows]); s = np.array([float(r[c]) for r in rows]); v = np.array([r["view"] for r in rows])
            m = N._metrics(y, s, v)
            per.setdefault(c, []).append(m)
    if not per:
        return []
    L = ["", "## NIH nhi (mô tả, mô hình K = 20; không ngưỡng)", "", "| cột | n ô | AUROC trọng số tư thế (TB) | AUROC PA (TB) |", "|---|---|---|---|"]
    for c, ms in per.items():
        L.append(f"| {c} | {len(ms)} | {f3(np.mean([m['auroc_weighted'] for m in ms]))} | {f3(np.mean([m['auroc_PA'] for m in ms]))} |")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("outputs/p1_k1"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cells = k1.load_cells(a.root)
    if not cells:
        sys.exit(f"không có ô nào trong {a.root} (cell_k*_s*/metrics.json)")
    want = {(k, s) for k in k1.TARGET_FOLDS for s in k1.SEEDS}
    have = {(c["k"], c["s"]) for c in cells}
    complete = have >= want
    arms = list(k1.FINETUNE_ARMS + k1.PROBE_ARMS)
    table = k1.arm_table(cells, arms, k1.K_VALUES)
    deltas = {x: k1.paired_delta(cells, k1.col("P", k1.K_MAIN), k1.col(x, k1.K_MAIN), a.n_boot, a.seed) for x in k1.COMPARE}
    curve = {k1.k_label(K): k1.paired_delta(cells, k1.col("P", K), k1.col("T", K), a.n_boot, a.seed) for K in k1.K_VALUES}
    loss_ok_all = [v for c in cells for kk, v in c["meta"].get("loss_ok", {}).items() if kk[0] in ("P", "T")]
    losses_ok = bool(loss_ok_all) and all(loss_ok_all)
    ver = k1.verdict(deltas, table, losses_ok)
    if not complete:
        ver["label"] = f"CHƯA HOÀN TẤT ({len(have & want)}/15 ô): chỉ mô tả, không đọc theo luật (spec: thí nghiệm không đủ thì ghi 'chưa hoàn tất')"

    inits = sorted({Path(c["meta"].get("init", {}).get("P", {}).get("dir", "?")).parent.as_posix() for c in cells})
    L = ["# P1-K1: tiền huấn luyện DRR rồi tinh chỉnh với K nhãn đích (VinDr-PCXR, đông đặc)", "",
         f"{len(cells)} ô (fold đích × seed); mỗi ô chấm ~1.250 ảnh của fold đích (~42 dương). Checkpoint khởi tạo từ: {', '.join(inits)}. "
         f"CI 95% bootstrap theo ảnh chấm ({a.n_boot} lần, lấy mẫu lại trong từng fold đích, cùng chỉ số cho mọi nhánh và seed).", "",
         "## AUROC theo nhánh và K (TB các ô ± SD giữa ô)", "", "| nhánh | " + " | ".join(f"K = {k1.k_label(K)}" for K in k1.K_VALUES) + " |",
         "|---|" + "---|" * len(k1.K_VALUES)]
    for arm in arms:
        cells_txt = []
        for K in k1.K_VALUES:
            t = table.get((arm, k1.k_label(K)))
            cells_txt.append(f"{f3(t['auroc'])} ± {f3(t['sd'])}" if t else "-")
        L.append(f"| {k1.ARM_NAMES[arm]} | " + " | ".join(cells_txt) + " |")
    init_cols = [c for c in ("M1_init", "NULL_init") if all(c in cl["scores"] for cl in cells)]
    for c in init_cols:
        au = [Mx.auroc(cl["y"], cl["scores"][c]) for cl in cells]
        L.append(f"| {c} (chưa tinh chỉnh, mô tả) | {f3(np.mean(au))} ± {f3(np.std(au, ddof=1) if len(au) > 1 else np.nan)} | | | |")
    L += ["", f"## Phép so ở K = {k1.K_MAIN} (Δ = P-K − X-K, ghép cặp theo ô)", "",
          "| X | Δ TB [CI95] | SD giữa ô | Δ theo fold đích (TB 3 seed) | fold Δ ≥ +0,03 | ô Δ > 0 |", "|---|---|---|---|---|---|"]
    for x, d in deltas.items():
        if d.get("n"):
            L.append(f"| {k1.ARM_NAMES[x]} | {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {f3(d['sd_cells'])} | "
                     + ", ".join(f"k{kk} {v:+.3f}" for kk, v in d["by_fold"].items()) + f" | {d['n_folds_ge']}/{len(d['by_fold'])} | {d['n_pos_cells']}/{d['n']} |")
    L += ["", f"## Kết luận theo luật đăng ký (K = {k1.K_MAIN}): **{ver['label']}**", ""]
    L += [f"- {'ĐẠT' if v else 'chưa đạt'}: {kk}" for kk, v in ver["conditions"].items()]
    L += [f"- Điều kiện đọc: T-K ở K = tất cả {f3(ver['t_all'])}, L-K ở K = tất cả {f3(ver['l_all'])} (không đọc nếu cả hai < 0,60); "
          f"loss P-K/T-K giảm ở {sum(loss_ok_all)}/{len(loss_ok_all)} run."]
    L += ["", "## Đường cong theo K: P-K − T-K (mô tả)", "", "| K | Δ [CI95] | fold Δ ≥ +0,03 |", "|---|---|---|"]
    for kl, d in curve.items():
        if d.get("n"):
            L.append(f"| {kl} | {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {d['n_folds_ge']}/{len(d['by_fold'])} |")
    # tầng MONOCHROME1 (mô tả)
    L += ["", f"## Tầng MONOCHROME1 (mô tả, K = {k1.K_MAIN}; đường tắt thiết bị)", "", "| nhánh | AUROC chỉ MONOCHROME1 (TB ô) |", "|---|---|"]
    for arm in arms:
        c = k1.col(arm, k1.K_MAIN)
        v = [Mx.auroc(cl["y"][cl["photometric"] == "MONOCHROME1"], cl["scores"][c][cl["photometric"] == "MONOCHROME1"]) for cl in cells if c in cl["scores"]]
        if v:
            L.append(f"| {k1.ARM_NAMES[arm]} | {f3(np.nanmean(v))} |")
    L += nih_block(a.root)
    nd = a.root / "_neardup.md"
    if nd.exists():
        line = next((ln for ln in nd.read_text(encoding="utf8").splitlines() if "fold khác" in ln and "**" in ln), "")
        L += ["", "## Kiểm gần trùng (spec mục 2)", "", line or f"xem `{nd.name}`"]
    else:
        L += ["", "Chưa có `_neardup.md` (chạy `python scripts/diagnose.py k1-neardup`) : spec bắt buộc trước khi đọc."]
    L += ["", "Giới hạn: ~42 ảnh dương mỗi fold đích nên AUROC từng ô dao động lớn (SD giữa ô ở bảng); nhãn một bác sĩ; VinDr chưa có patient_id. "
          "Các mục ghi 'mô tả' không dùng để kết luận."]
    md = "\n".join(L) + "\n"
    (a.root / "_summary_k1.md").write_text(md, encoding="utf8")
    js = {"n_cells": len(cells), "complete": complete, "verdict": ver, "table": {f"{x}_{kk}": v for (x, kk), v in table.items()},
          "deltas_K20": deltas, "curve_P_minus_T": curve}
    (a.root / "_summary_k1.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
