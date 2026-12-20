"""Sinh lại Hình 20 (p1_k1_k2_curve.pdf) với ký hiệu nhánh đồng nhất (bỏ hậu tố -K/-20).

Chạy: .venv/Scripts/python.exe report/scripts_fig/make_k1_k2_figure.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "Images" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

TXT, TXT2, GRID = "#191919", "#666666", "#e0e0e0"
BLUE = "#1f5aa6"
GREEN = "#1d7a46"
TEAL = "#0e746c"
ORANGE = "#c76b16"
PURPLE = "#7d4e9e"
GRAY = "#6b7280"
RED = "#9b2c2c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.edgecolor": TXT2,
    "axes.labelcolor": TXT,
    "xtick.color": TXT2,
    "ytick.color": TXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def fmt(val: float, signed: bool = False, decimals: int = 3) -> str:
    s = f"{val:+.{decimals}f}" if signed else f"{val:.{decimals}f}"
    return s.replace(".", ",").replace("-", "\u2212")


def make_k1_k2_figure():
    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(7.4, 7.6),
        gridspec_kw={"height_ratios": [1.0, 1.15]},
        constrained_layout=True,
    )

    # ---------------- Panel (a): K-curve ----------------
    x = np.arange(4)
    k_labels = ["10", "20\n(chính)", "40", "Tất cả"]

    ax1.axvspan(0.72, 1.28, color="#eaf2fb", alpha=0.85, zorder=0)

    r_vals = [0.796, 0.835, 0.858, 0.868]
    p_vals = [0.733, 0.755, 0.776, 0.823]
    a_vals = [0.721, 0.743, 0.767, 0.807]
    t_vals = [0.652, 0.687, 0.728, 0.789]
    n_vals = [0.633, 0.670, 0.718, 0.780]
    b0_vals = [0.579, 0.610, 0.629, 0.647]

    ax1.plot(x, r_vals, color=TEAL, marker="P", markersize=6, linestyle="-.", linewidth=2.0, label="R (Rad-DINO, mô tả, M8)")
    ax1.plot(x, p_vals, color=BLUE, marker="o", markersize=6, linestyle="-", linewidth=2.2, label="P (DRR, 522 CT)")
    ax1.plot(x, a_vals, color=GREEN, marker="s", markersize=5.5, linestyle="--", linewidth=1.9, label="A (NIH thật, 8.092 ảnh)")
    ax1.plot(x, t_vals, color=ORANGE, marker="^", markersize=5.5, linestyle="-", linewidth=1.7, label="T (ImageNet)")
    ax1.plot(x, n_vals, color=GRAY, marker="d", markersize=5, linestyle=":", linewidth=1.7, label="N (DRR xáo nhãn)")
    ax1.plot(x, b0_vals, color=RED, marker="v", markersize=5, linestyle="-.", linewidth=1.5, label="B0 (Đường tắt cùng K)")
    ax1.scatter([1], [0.657], color=PURPLE, marker="X", s=65, zorder=5, label="AN (Null-R1, K3b)")

    ax1.text(1, 0.844, "0,835", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)
    ax1.text(3, 0.876, "0,868", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)
    ax1.text(1, 0.764, "0,755", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=BLUE)
    ax1.text(3, 0.831, "0,823", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=BLUE)
    ax1.text(1.06, 0.735, "0,743", ha="left", va="top", fontsize=8.4, fontweight="bold", color=GREEN)
    ax1.text(0.95, 0.695, "0,687", ha="right", va="bottom", fontsize=8.4, fontweight="bold", color=ORANGE)
    ax1.text(0.92, 0.654, "0,657", ha="right", va="center", fontsize=8.4, fontweight="bold", color=PURPLE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(k_labels, fontsize=8.4)
    ax1.set_ylim(0.55, 0.91)
    yticks = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    ax1.set_yticks(yticks)
    ax1.set_yticklabels([fmt(v, decimals=2) for v in yticks], fontsize=8.3)
    ax1.set_xlabel("Số ảnh dương có nhãn K (thang phân loại)", fontsize=8.8, labelpad=5)
    ax1.set_ylabel("AUROC (VinDr-PCXR)", fontsize=8.8)
    ax1.set_title("(a) Đường cong tinh chỉnh trên VinDr-PCXR", fontsize=10.0, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.0, columnspacing=0.9, handletextpad=0.5)

    # ---------------- Panel (b): Forest plot at K=20 ----------------
    items = [
        # K3a2 (bottom)
        ("E_PA − E_PP2 (ghép − P+P2, K3a2)", +0.004, -0.007, +0.014, GRAY, "d"),
        ("E_PA − E_AA2 (ghép − A+A2, K3a2)", +0.012, +0.002, +0.022, GRAY, "d"),
        # K2 & K3b (middle)
        ("AN − T (Null-R1 − Img, K3b)", -0.031, -0.052, -0.012, PURPLE, "d"),
        ("A − P (thật − DRR, K2)", -0.012, -0.030, +0.007, GREEN, "s"),
        ("A − AN (nhãn thật, K3b)", +0.086, +0.067, +0.108, GREEN, "s"),
        # K1 (top)
        ("P − T (vs ImageNet)", +0.068, +0.048, +0.088, BLUE, "o"),
        ("P − N (vs DRR xáo nhãn)", +0.085, +0.062, +0.108, BLUE, "o"),
        ("P − S (vs logit + B0)", +0.096, +0.067, +0.128, BLUE, "o"),
        ("P − B0 (vs đường tắt)", +0.145, +0.111, +0.182, BLUE, "o"),
        ("P − L (vs đóng băng)", +0.152, +0.123, +0.181, BLUE, "o"),
    ]
    y_pos = np.array([0.0, 0.9, 2.35, 3.25, 4.15, 5.5, 6.4, 7.3, 8.2, 9.1])

    ax2.axvline(0.0, color=GRAY, linestyle=":", linewidth=1.2, zorder=1)
    ax2.axvline(0.01, color=GRAY, linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
    ax2.axvline(0.03, color=RED, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)

    ax2.axhline(1.68, color="#cbd5e1", linewidth=0.9, zorder=1)
    ax2.axhline(4.82, color="#cbd5e1", linewidth=0.9, zorder=1)

    ax2.text(0.006, 9.58, "+0,01", color=GRAY, fontsize=8.1, fontweight="bold", ha="right", va="bottom")
    ax2.text(0.033, 9.58, "+0,03", color=RED, fontsize=8.2, fontweight="bold", va="bottom")

    for yi, (label, est, lo, hi, color, marker) in zip(y_pos, items):
        ax2.errorbar(
            est, yi,
            xerr=[[est - lo], [hi - est]],
            fmt=marker, color=color, ecolor=color,
            elinewidth=1.8, capsize=3.6, capthick=1.35, markersize=5.4, zorder=4,
        )
        txt_str = f"{fmt(est, True)} [{fmt(lo, True)}; {fmt(hi, True)}]"
        bold = label.startswith("P − T") or label.startswith("A − AN") or label.startswith("A − P")
        ax2.text(
            hi + 0.008, yi, txt_str,
            va="center", ha="left", fontsize=8.0, color=color,
            fontweight="bold" if bold else "normal",
            bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88) if hi < 0.03 else None,
            zorder=5,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=8.3)
    ax2.set_ylim(-0.65, 10.1)
    ax2.set_xlim(-0.075, 0.305)
    xticks = [-0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25]
    ax2.set_xticks(xticks)
    ax2.set_xticklabels([fmt(v, v > 0, decimals=2) if v != 0 else "0,00" for v in xticks], fontsize=8.2)
    ax2.set_xlabel("Hiệu AUROC ghép cặp Δ và KTC 95%", fontsize=8.8, labelpad=5)
    ax2.set_title("(b) So sánh ghép cặp tại mốc chính K = 20", fontsize=10.0, fontweight="bold", pad=8)
    ax2.grid(axis="y", visible=False)

    out_pdf = OUT / "p1_k1_k2_curve.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_k1_k2_figure()
