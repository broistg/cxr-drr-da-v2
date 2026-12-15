"""P1-K3: tổng hợp K3a (ensemble P-K + A-K) hoặc K3b (khởi tạo Null-R1), theo luật đăng ký (docs/specs/P1-K3-complementarity-nullinit.md). Không cần torch/GPU.

  python scripts/summarize_k3.py --part a [--k1-root outputs/p1_k1] [--k2-root outputs/p1_k2]            # K3a: chỉ đọc predictions.csv có sẵn
  python scripts/summarize_k3.py --part a2 [--k3a2-root outputs/p1_k3a2]                                  # K3a2: đối chứng công bằng (cần chạy suite p1_k3a2)
  python scripts/summarize_k3.py --part b [--k1-root ...] [--k2-root ...] [--k3b-root outputs/p1_k3b]    # K3b: cần 15 ô chạy xong
Ghi <root>/_summary_k3a.md|json hoặc _summary_k3b.md|json (root = --k2-root cho a, --k3b-root cho b).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import k1  # noqa: E402
from drr_pipeline import k3  # noqa: E402
from drr_pipeline import metrics as Mx  # noqa: E402


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def delta_rows(L, d, names):
    L += ["| phép so | Δ TB [CI95] | SD giữa ô | Δ theo fold đích | ô Δ > 0 |", "|---|---|---|---|---|"]
    for key, label in names.items():
        v = d.get(key, {})
        if v.get("n"):
            L.append(f"| {label} | {v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {f3(v['sd_cells'])} | "
                     + ", ".join(f"k{kk} {u:+.3f}" for kk, u in v["by_fold"].items()) + f" | {v['n_pos_cells']}/{v['n']} |")


def part_a(a):
    cells = k3.merge_all(k1.load_cells(a.k1_root), k1.load_cells(a.k2_root))
    k3.add_ensembles(cells)
    want = {(k, s) for k in k1.TARGET_FOLDS for s in k1.SEEDS}
    have = {(c["k"], c["s"]) for c in cells}
    complete = have >= want
    K = k1.K_MAIN
    pairs = {"PP": ("EPA", "EPP"), "AA": ("EPA", "EAA"), "A": ("EPA", "A"), "P": ("EPA", "P")}
    d = {n: k1.paired_delta(cells, k1.col(x, K), k1.col(y, K), a.n_boot, a.seed) for n, (x, y) in pairs.items()}
    curve = {k1.k_label(KK): {n: k1.paired_delta(cells, k1.col(x, KK), k1.col(y, KK), a.n_boot, a.seed) for n, (x, y) in pairs.items()} for KK in k1.K_VALUES}
    loss_ok = [v for c in cells for kk, v in c["meta"].get("loss_ok", {}).items() if kk[0] in ("A", "P")]
    ver = k3.verdict_k3a(d, bool(loss_ok) and all(loss_ok))
    if not complete:
        ver["label"] = f"CHƯA HOÀN TẤT ({len(have & want)}/15 ô): chỉ mô tả, không đọc theo luật"
    table = k1.arm_table(cells, ["P", "A", "EPA", "EPP", "EAA"], k1.K_VALUES)
    rc = [k3.rank_corr(c["scores"][k1.col("P", K)], c["scores"][k1.col("A", K)]) for c in cells if k1.col("A", K) in c["scores"] and k1.col("P", K) in c["scores"]]
    names = {"P": "P-K", "A": "A-K", "EPA": "E_PA (P+A)", "EPP": "E_PP (P hai seed)", "EAA": "E_AA (A hai seed)"}
    L = ["# P1-K3a: ensemble P-K + A-K (bổ sung DRR và X-quang thật); VinDr-PCXR, đông đặc", "",
         f"{len(cells)} ô, chỉ dùng predictions.csv của K1 và K2 (không huấn luyện thêm). Trộn = trung bình hạng trong từng ô. CI95 bootstrap theo ảnh chấm ({a.n_boot} lần).", "",
         "## AUROC theo K (TB ô ± SD giữa ô)", "", "| mô hình | " + " | ".join(f"K = {k1.k_label(KK)}" for KK in k1.K_VALUES) + " |", "|---|" + "---|" * len(k1.K_VALUES)]
    for arm, nm in names.items():
        L.append(f"| {nm} | " + " | ".join((f"{f3(table[(arm, k1.k_label(KK))]['auroc'])} ± {f3(table[(arm, k1.k_label(KK))]['sd'])}" if (arm, k1.k_label(KK)) in table else "-")
                                           for KK in k1.K_VALUES) + " |")
    L += ["", f"Tương quan hạng giữa P-K và A-K ở K = {K} (TB ô, mô tả): {f3(np.mean(rc)) if rc else '-'}", "",
          f"## Phép so ở K = {K}", ""]
    delta_rows(L, d, {"PP": "E_PA − E_PP (ĐĂNG KÝ)", "AA": "E_PA − E_AA (ĐĂNG KÝ)", "A": "E_PA − A-K (mô tả)", "P": "E_PA − P-K (mô tả)"})
    L += ["", f"## Kết luận theo luật đăng ký (K = {K}): **{ver['label']}**", ""]
    L += [f"- {'ĐẠT' if v else 'chưa đạt'}: {kk}" for kk, v in ver["conditions"].items()]
    L += ["", "## Đường cong theo K: E_PA − E_PP và E_PA − E_AA (mô tả)", "", "| K | E_PA − E_PP | E_PA − E_AA |", "|---|---|---|"]
    for kl, v in curve.items():
        L.append(f"| {kl} | " + " | ".join((f"{v[n]['delta']:+.3f} [{v[n]['lo']:+.3f}, {v[n]['hi']:+.3f}]" if v[n].get("n") else "-") for n in ("PP", "AA")) + " |")
    L += ["", "Giới hạn: E_PA dùng 2 mạng (P-K và A-K cùng seed, nên cùng bộ K nhãn đích); ensemble cùng nguồn cũng 2 mạng nhưng hai seed khác nhau, "
          "nên khác cả checkpoint khởi tạo (M1 hoặc R1 seed s) lẫn bộ K nhãn: E_PP/E_AA có thể đa dạng hơn E_PA ở khía cạnh nhãn đích, tức phép so này bất lợi cho E_PA (thận trọng). "
          "Chỉ đông đặc, VinDr-PCXR; ~42 ảnh dương mỗi fold đích."]
    out = a.k2_root
    md = "\n".join(L) + "\n"
    (out / "_summary_k3a.md").write_text(md, encoding="utf8")
    (out / "_summary_k3a.json").write_text(json.dumps({"n_cells": len(cells), "complete": complete, "verdict": ver, "deltas_K20": d, "table": {f"{x}_{kk}": v for (x, kk), v in table.items()}},
                                                      ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


def part_a2(a):
    c1, c2, c3 = k1.load_cells(a.k1_root), k1.load_cells(a.k2_root), k1.load_cells(a.k3a2_root)
    if not (c1 and c2 and c3):
        sys.exit(f"thiếu ô: K1 {len(c1)}, K2 {len(c2)}, K3a2 {len(c3)}")
    cells = k3.merge_all(c1, c2, c3)
    k3.add_ensembles_fair(cells)
    want = {(k, s) for k in k1.TARGET_FOLDS for s in k1.SEEDS}
    have = {(c["k"], c["s"]) for c in cells}
    complete = have >= want
    K = k1.K_MAIN
    pairs = {"PP": ("EPA", "EPP2"), "AA": ("EPA", "EAA2"), "A": ("EPA", "A"), "P": ("EPA", "P"), "P2P": ("P2", "P"), "A2A": ("A2", "A"), "PP2P": ("EPP2", "P"), "AA2A": ("EAA2", "A")}
    d = {n: k1.paired_delta(cells, k1.col(x, K), k1.col(y, K), a.n_boot, a.seed) for n, (x, y) in pairs.items()}
    curve = {k1.k_label(KK): {n: k1.paired_delta(cells, k1.col(x, KK), k1.col(y, KK), a.n_boot, a.seed) for n, (x, y) in list(pairs.items())[:2]} for KK in k1.K_VALUES}
    loss_ok = [v for c in cells for kk, v in c["meta"].get("loss_ok", {}).items() if kk.startswith(("P_", "A_", "P2_", "A2_"))]
    ver = k3.verdict_k3a(d, bool(loss_ok) and all(loss_ok))
    ver["conditions"] = {kk.replace("E_PA − E_PP:", "E_PA − E_PP2:").replace("E_PA − E_AA:", "E_PA − E_AA2:"): v for kk, v in ver["conditions"].items()}
    if not complete:
        ver["label"] = f"CHƯA HOÀN TẤT ({len(have & want)}/15 ô): chỉ mô tả, không đọc theo luật"
    table = k1.arm_table(cells, ["P", "P2", "A", "A2", "EPA", "EPP2", "EAA2"], k1.K_VALUES)
    names = {"P": "P-K", "P2": "P2-K (M1 seed khác)", "A": "A-K", "A2": "A2-K (R1 seed khác)", "EPA": "E_PA (P+A)", "EPP2": "E_PP2 (P+P2)", "EAA2": "E_AA2 (A+A2)"}
    L = ["# P1-K3a2: ensemble P-K + A-K, đối chứng CÔNG BẰNG (cùng bộ K nhãn); VinDr-PCXR, đông đặc", "",
         f"{len(cells)} ô; P2/A2 khởi tạo M1/R1 seed (s+1) mod 3, cùng bộ K nhãn và chuỗi batch với P/A. Trộn = trung bình hạng. CI95 bootstrap theo ảnh chấm ({a.n_boot} lần).", "",
         "## AUROC theo K (TB ô ± SD giữa ô)", "", "| mô hình | " + " | ".join(f"K = {k1.k_label(KK)}" for KK in k1.K_VALUES) + " |", "|---|" + "---|" * len(k1.K_VALUES)]
    for arm, nm in names.items():
        L.append(f"| {nm} | " + " | ".join((f"{f3(table[(arm, k1.k_label(KK))]['auroc'])} ± {f3(table[(arm, k1.k_label(KK))]['sd'])}" if (arm, k1.k_label(KK)) in table else "-")
                                           for KK in k1.K_VALUES) + " |")
    L += ["", f"## Phép so ở K = {K}", ""]
    delta_rows(L, d, {"PP": "E_PA − E_PP2 (ĐĂNG KÝ)", "AA": "E_PA − E_AA2 (ĐĂNG KÝ)", "A": "E_PA − A-K (mô tả)", "P": "E_PA − P-K (mô tả)",
                      "P2P": "P2-K − P-K (mô tả: lệch do khởi tạo)", "A2A": "A2-K − A-K (mô tả)", "PP2P": "E_PP2 − P-K (mô tả: lợi ích ensemble cùng nguồn)", "AA2A": "E_AA2 − A-K (mô tả)"})
    L += ["", f"## Kết luận theo luật đăng ký (K = {K}): **{ver['label']}**", ""]
    L += [f"- {'ĐẠT' if v else 'chưa đạt'}: {kk}" for kk, v in ver["conditions"].items()]
    L += ["", "## Đường cong theo K (mô tả)", "", "| K | E_PA − E_PP2 | E_PA − E_AA2 |", "|---|---|---|"]
    for kl, v in curve.items():
        L.append(f"| {kl} | " + " | ".join((f"{v[n]['delta']:+.3f} [{v[n]['lo']:+.3f}, {v[n]['hi']:+.3f}]" if v[n].get("n") else "-") for n in ("PP", "AA")) + " |")
    L += ["", "Giới hạn: đa dạng của ensemble cùng nguồn chỉ đến từ khởi tạo (M1/R1 seed khác), không từ bộ nhãn, nên đo đúng 'đa dạng nguồn có hơn đa dạng khởi tạo không'. "
          "Mỗi fold nguồn chỉ có 3 seed; cùng một bộ K nhãn nên 3 seed của một fold đích không độc lập. Chỉ đông đặc, VinDr-PCXR, ~42 ảnh dương mỗi fold đích. "
          "Thiết kế lại SAU khi thấy kết quả K3a gốc (đối chứng gốc cho ensemble cùng nguồn thấy gấp đôi nhãn)."]
    out = a.k3a2_root
    md = "\n".join(L) + "\n"
    (out / "_summary_k3a2.md").write_text(md, encoding="utf8")
    (out / "_summary_k3a2.json").write_text(json.dumps({"n_cells": len(cells), "complete": complete, "verdict": ver, "deltas_K20": d,
                                                       "table": {f"{x}_{kk}": v for (x, kk), v in table.items()}}, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


def part_b(a):
    c1, c2, c3 = k1.load_cells(a.k1_root), k1.load_cells(a.k2_root), k1.load_cells(a.k3b_root)
    if not (c1 and c2 and c3):
        sys.exit(f"thiếu ô: K1 {len(c1)}, K2 {len(c2)}, K3b {len(c3)}")
    cells = k3.merge_all(c3, c1, c2)
    want = {(k, s) for k in k1.TARGET_FOLDS for s in k1.SEEDS}
    have = {(c["k"], c["s"]) for c in cells}
    complete = have >= want
    K = k1.K_MAIN
    pairs = {"A_AN": ("A", "AN"), "AN_T": ("AN", "T"), "AN_N": ("AN", "N"), "AN_P": ("AN", "P")}
    d = {n: k1.paired_delta(cells, k1.col(x, K), k1.col(y, K), a.n_boot, a.seed) for n, (x, y) in pairs.items()}
    curve = {k1.k_label(KK): k1.paired_delta(cells, k1.col("A", KK), k1.col("AN", KK), a.n_boot, a.seed) for KK in k1.K_VALUES}
    table = k1.arm_table(cells, ["AN", "A", "P", "N", "T"], k1.K_VALUES)
    loss_ok = [v for c in cells for kk, v in c["meta"].get("loss_ok", {}).items() if kk.startswith(("AN", "A_", "T_"))]
    ver = k3.verdict_k3b(d, bool(loss_ok) and all(loss_ok), table.get(("T", "all"), {}).get("auroc", np.nan))
    if not complete:
        ver["label"] = f"CHƯA HOÀN TẤT ({len(have & want)}/15 ô): chỉ mô tả, không đọc theo luật"
    L = ["# P1-K3b: khởi tạo Null-R1 (nhãn NIH xáo) rồi tinh chỉnh; VinDr-PCXR, đông đặc", "",
         f"{len(cells)} ô ghép cặp với K1/K2 (cùng ảnh chấm, cùng bộ K nhãn). CI95 bootstrap theo ảnh chấm ({a.n_boot} lần).", "",
         "## AUROC theo nhánh và K (TB ô ± SD giữa ô)", "", "| nhánh | " + " | ".join(f"K = {k1.k_label(KK)}" for KK in k1.K_VALUES) + " |", "|---|" + "---|" * len(k1.K_VALUES)]
    for arm in ["AN", "A", "P", "N", "T"]:
        L.append(f"| {k1.ARM_NAMES[arm]} | " + " | ".join((f"{f3(table[(arm, k1.k_label(KK))]['auroc'])} ± {f3(table[(arm, k1.k_label(KK))]['sd'])}" if (arm, k1.k_label(KK)) in table else "-")
                                                           for KK in k1.K_VALUES) + " |")
    if all("NULLR1_init" in c["scores"] for c in cells):
        au = [Mx.auroc(c["y"], c["scores"]["NULLR1_init"]) for c in cells]
        L.append(f"| NullR1_init (chưa tinh chỉnh, mô tả) | {f3(np.mean(au))} | | | |")
    L += ["", f"## Phép so ở K = {K}", ""]
    delta_rows(L, d, {"A_AN": "A-K − AN-K (ĐĂNG KÝ: nhãn R1 có ích?)", "AN_T": "AN-K − T-K (ĐĂNG KÝ: ảnh thật không nhãn có ích?)",
                      "AN_N": "AN-K − N-K (mô tả)", "AN_P": "AN-K − P-K (mô tả)"})
    L += ["", f"## Kết luận theo luật đăng ký (K = {K}): **{ver['label']}**", ""]
    L += [f"- {'ĐẠT' if v else 'chưa đạt'}: {kk}" for kk, v in ver["conditions"].items()]
    L += [f"- Điều kiện đọc: T-K ở K = tất cả {f3(ver['t_all'])} (không đọc nếu < 0,60).", "", "## Đường cong theo K: A-K − AN-K (mô tả)", "", "| K | Δ [CI95] |", "|---|---|"]
    for kl, v in curve.items():
        if v.get("n"):
            L.append(f"| {kl} | {v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] |")
    L += ["", "Giới hạn: chỉ có MỘT checkpoint Null-R1 mỗi fold (seed 0), dùng cho cả 3 seed của ô: 3 seed không độc lập về khởi tạo; SD giữa ô thấp hơn thực tế. "
          "Chỉ đông đặc, VinDr-PCXR, nguồn NIH người lớn."]
    md = "\n".join(L) + "\n"
    (a.k3b_root / "_summary_k3b.md").write_text(md, encoding="utf8")
    (a.k3b_root / "_summary_k3b.json").write_text(json.dumps({"n_cells": len(cells), "complete": complete, "verdict": ver, "deltas_K20": d, "curve_A_minus_AN": curve,
                                                              "table": {f"{x}_{kk}": v for (x, kk), v in table.items()}}, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["a", "a2", "b"], required=True)
    ap.add_argument("--k1-root", type=Path, default=Path("outputs/p1_k1"))
    ap.add_argument("--k2-root", type=Path, default=Path("outputs/p1_k2"))
    ap.add_argument("--k3a2-root", type=Path, default=Path("outputs/p1_k3a2"))
    ap.add_argument("--k3b-root", type=Path, default=Path("outputs/p1_k3b"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"a": part_a, "a2": part_a2, "b": part_b}[a.part](a)


if __name__ == "__main__":
    main()
