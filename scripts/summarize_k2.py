"""P1-K2: tổng hợp nhánh A (khởi tạo R1 thật) so với P/T/N của K1, ghép cặp theo ô, theo luật đăng ký (spec K2 mục 4). Không cần torch.

  python scripts/summarize_k2.py --k1-root outputs/p1_k1 --root outputs/p1_k2 [--n-boot 1000]
Ghi <root>/_summary_k2.md và _summary_k2.json. Kiểm: mỗi ô K2 phải có CÙNG ảnh chấm và CÙNG danh sách ảnh có nhãn (labeled_ids) với ô K1 tương ứng (nếu không, dừng).
"""
import argparse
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


def merge_cells(c1, c2):
    """Ghép ô K1 và ô K2 cùng (k, s) thành một ô có cột của cả hai; dừng nếu ảnh chấm hoặc bộ nhãn khác nhau."""
    by1 = {(c["k"], c["s"]): c for c in c1}
    out = []
    for c in c2:
        key = (c["k"], c["s"])
        if key not in by1:
            raise ValueError(f"ô K2 k{key[0]} s{key[1]} không có ô K1 tương ứng")
        b = by1[key]
        if not np.array_equal(b["ids"], c["ids"]):
            raise ValueError(f"ô k{key[0]} s{key[1]}: K1 và K2 chấm tập ảnh khác nhau")
        l1, l2 = b["meta"].get("labeled_ids", {}), c["meta"].get("labeled_ids", {})
        for kl in set(l1) & set(l2):
            if list(l1[kl]) != list(l2[kl]):
                raise ValueError(f"ô k{key[0]} s{key[1]} K={kl}: bộ ảnh có nhãn của K1 và K2 khác nhau (không ghép cặp được)")
        if not (set(l1) & set(l2)):
            raise ValueError(f"ô k{key[0]} s{key[1]}: không có K chung để kiểm bộ nhãn")
        loss_ok = {**b["meta"].get("loss_ok", {}), **c["meta"].get("loss_ok", {})}
        out.append({"k": c["k"], "s": c["s"], "ids": c["ids"], "y": c["y"], "photometric": c["photometric"], "scores": {**b["scores"], **c["scores"]},
                    "meta": {**b["meta"], "loss_ok": loss_ok}})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k1-root", type=Path, default=Path("outputs/p1_k1"))
    ap.add_argument("--root", type=Path, default=Path("outputs/p1_k2"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    c1, c2 = k1.load_cells(a.k1_root), k1.load_cells(a.root)
    if not c1 or not c2:
        sys.exit(f"thiếu ô: K1 {len(c1)} ({a.k1_root}), K2 {len(c2)} ({a.root})")
    cells = merge_cells(c1, c2)
    want = {(k, s) for k in k1.TARGET_FOLDS for s in k1.SEEDS}
    have = {(c["k"], c["s"]) for c in cells}
    complete = have >= want
    arms = ["A", "P", "T", "N"]
    table = k1.arm_table(cells, arms, k1.K_VALUES)
    d = {x: k1.paired_delta(cells, k1.col("A", k1.K_MAIN), k1.col(x, k1.K_MAIN), a.n_boot, a.seed) for x in k1.K2_COMPARE}
    curve = {k1.k_label(K): k1.paired_delta(cells, k1.col("A", K), k1.col("P", K), a.n_boot, a.seed) for K in k1.K_VALUES}
    loss_ok_all = [v for c in cells for kk, v in c["meta"].get("loss_ok", {}).items() if kk[0] in ("A", "T", "P")]
    ver = k1.verdict_k2(d, bool(loss_ok_all) and all(loss_ok_all), table.get(("T", "all"), {}).get("auroc", np.nan))
    if not complete:
        ver["label"] = f"CHƯA HOÀN TẤT ({len(have & want)}/15 ô): chỉ mô tả, không đọc theo luật"
    L = ["# P1-K2: khởi tạo từ nguồn X-quang thật (R1) so với DRR (P-K), ImageNet (T-K), DRR nhãn xáo (N-K); VinDr-PCXR, đông đặc", "",
         f"{len(cells)} ô ghép cặp với K1 (cùng ảnh chấm, cùng bộ K nhãn). CI 95% bootstrap theo ảnh chấm ({a.n_boot} lần).", "",
         "## AUROC theo nhánh và K (TB ô ± SD giữa ô)", "", "| nhánh | " + " | ".join(f"K = {k1.k_label(K)}" for K in k1.K_VALUES) + " |", "|---|" + "---|" * len(k1.K_VALUES)]
    for arm in arms:
        row = []
        for K in k1.K_VALUES:
            t = table.get((arm, k1.k_label(K)))
            row.append(f"{f3(t['auroc'])} ± {f3(t['sd'])}" if t else "-")
        L.append(f"| {k1.ARM_NAMES[arm]} | " + " | ".join(row) + " |")
    if all("R1_init" in c["scores"] for c in cells):
        au = [Mx.auroc(c["y"], c["scores"]["R1_init"]) for c in cells]
        L.append(f"| R1_init (chưa tinh chỉnh, mô tả) | {f3(np.mean(au))} ± {f3(np.std(au, ddof=1) if len(au) > 1 else np.nan)} | | | |")
    L += ["", f"## Phép so ở K = {k1.K_MAIN} (Δ = A-K − X-K, ghép cặp theo ô)", "", "| X | Δ TB [CI95] | SD giữa ô | Δ theo fold đích | fold Δ ≥ +0,03 | ô Δ > 0 |", "|---|---|---|---|---|---|"]
    for x, v in d.items():
        if v.get("n"):
            L.append(f"| {k1.ARM_NAMES[x]} | {v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {f3(v['sd_cells'])} | "
                     + ", ".join(f"k{kk} {u:+.3f}" for kk, u in v["by_fold"].items()) + f" | {v['n_folds_ge']}/{len(v['by_fold'])} | {v['n_pos_cells']}/{v['n']} |")
    L += ["", f"## Kết luận theo luật đăng ký (K = {k1.K_MAIN}): **{ver['label']}**", ""]
    L += [f"- {'ĐẠT' if v else 'chưa đạt'}: {kk}" for kk, v in ver["conditions"].items()]
    L += [f"- Điều kiện đọc: T-K ở K = tất cả {f3(ver['t_all'])} (không đọc nếu < 0,60); loss A/P/T giảm ở {sum(loss_ok_all)}/{len(loss_ok_all)} run.",
          f"- Tiền điều kiện mô tả: A-K − T-K ở K = 20 = {d['T']['delta']:+.3f} (≤ 0: khởi tạo R1 chưa hữu ích hơn ImageNet)." if d.get("T", {}).get("n") else "",
          "", "## Đường cong theo K: A-K − P-K (mô tả)", "", "| K | Δ [CI95] | fold Δ ≥ +0,03 |", "|---|---|---|"]
    for kl, v in curve.items():
        if v.get("n"):
            L.append(f"| {kl} | {v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['n_folds_ge']}/{len(v['by_fold'])} |")
    L += ["", f"## Tầng MONOCHROME1 (mô tả, K = {k1.K_MAIN})", "", "| nhánh | AUROC chỉ MONOCHROME1 (TB ô) |", "|---|---|"]
    for arm in arms:
        c = k1.col(arm, k1.K_MAIN)
        v = [Mx.auroc(cl["y"][cl["photometric"] == "MONOCHROME1"], cl["scores"][c][cl["photometric"] == "MONOCHROME1"]) for cl in cells if c in cl["scores"]]
        if v:
            L.append(f"| {k1.ARM_NAMES[arm]} | {f3(np.nanmean(v))} |")
    L += ["", "Giới hạn: như K1 (khoảng 42 ảnh dương mỗi fold đích; thiếu patient_id; nhãn một bác sĩ). R1 và M1 khác số ca dương và loại nhãn (nhãn máy so với hộp bác sĩ); "
          "'thật hơn DRR' chỉ cho đông đặc, VinDr-PCXR, nguồn NIH người lớn."]
    md = "\n".join(x for x in L) + "\n"
    (a.root / "_summary_k2.md").write_text(md, encoding="utf8")
    (a.root / "_summary_k2.json").write_text(json.dumps({"n_cells": len(cells), "complete": complete, "verdict": ver, "deltas_K20": d, "curve_A_minus_P": curve,
                                                          "table": {f"{x}_{kk}": v for (x, kk), v in table.items()}}, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
