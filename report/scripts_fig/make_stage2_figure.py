"""Sinh hình minh hoạ Chặng 2 (T6 gradient tuổi + Forest plot hiệu Δ AUROC).

Chạy: .venv/Scripts/python.exe report/scripts_fig/make_stage2_figure.py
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
ORANGE = "#c76b16"
PURPLE = "#7d4e9e"
TEAL = "#0e746c"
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
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def fmt(val: float, signed: bool = False) -> str:
    s = f"{val:+.3f}" if signed else f"{val:.3f}"
    return s.replace(".", ",").replace("-", "\u2212")


def make_stage2_figure():
    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(7.4, 6.6),
        gridspec_kw={"height_ratios": [1.35, 1.0]},
        constrained_layout=True,
    )

    # ---------------- Panel (a): Forest plot Stage 2 ----------------
    # Ordered bottom-to-top for bar/errorbar plotting
    items = [
        # Group 3: Post-hoc signal checks (bottom)
        ("X1a: M1 − PROBE (NIH đông đặc)", +0.032, -0.009, +0.072, GRAY, "D"),
        ("M1 + meta − meta (VinDr)", +0.045, +0.023, +0.070, TEAL, "o"),
        ("B0 + ens(m1_vis) − B0 (VinDr)", +0.092, +0.060, +0.125, TEAL, "o"),
        # Group 2: Age gap (middle)
        ("T6: Người lớn − Nhi (PA)", +0.070, -0.013, +0.157, PURPLE, "s"),
        # Group 1: Source & mixed source (top)
        ("MX − R1 (trộn − thật, K3c)", +0.011, -0.003, +0.025, GRAY, "o"),
        ("m1_vis − M1 (lọc nguồn, M1b*)", +0.035, +0.017, +0.053, ORANGE, "D"),
        ("R1 − M1 (thật − DRR, R1)", +0.069, +0.040, +0.097, GREEN, "s"),
        ("MX − M1 (trộn − DRR, K3c)", +0.080, +0.057, +0.103, BLUE, "o"),
    ]

    # Add slight vertical spacing between the 3 groups
    y_pos = np.array([0.0, 1.0, 2.0, 3.35, 4.7, 5.7, 6.7, 7.7])

    ax1.axvline(0.0, color=GRAY, linestyle=":", linewidth=1.1, zorder=1)
    ax1.axvline(0.03, color=RED, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)
    ax1.text(0.032, 8.15, "Ngưỡng +0,03", color=RED, fontsize=8.2, fontweight="bold", va="bottom")

    # Group separators
    ax1.axhline(2.68, color="#cbd5e1", linewidth=0.9, zorder=1)
    ax1.axhline(4.02, color="#cbd5e1", linewidth=0.9, zorder=1)

    for yi, (label, est, lo, hi, color, marker) in zip(y_pos, items):
        ax1.errorbar(
            est, yi,
            xerr=[[est - lo], [hi - est]],
            fmt=marker, color=color, ecolor=color,
            elinewidth=1.8, capsize=3.5, capthick=1.4, markersize=5.5, zorder=4,
        )
        txt_str = f"{fmt(est, True)} [{fmt(lo, True)}; {fmt(hi, True)}]"
        ax1.text(
            max(hi, 0.03) + 0.008, yi, txt_str,
            va="center", ha="left", fontsize=8.1, color=color,
            fontweight="bold" if lo > 0 and color != GRAY else "normal",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([it[0] for it in items], fontsize=8.3)
    ax1.set_ylim(-0.6, 8.6)
    ax1.set_xlim(-0.035, 0.295)
    xticks = [0.00, 0.05, 0.10, 0.15]
    ax1.set_xticks(xticks)
    ax1.set_xticklabels([f"{v:+.2f}".replace(".", ",") if v > 0 else "0,00" for v in xticks], fontsize=8.3)
    ax1.set_xlabel("Hiệu Δ AUROC và khoảng tin cậy", fontsize=8.8, labelpad=5)
    ax1.set_title("(a) Hiệu các chênh lệch chính", fontsize=10.0, fontweight="bold", pad=8)
    ax1.grid(axis="y", visible=False)

    # ---------------- Panel (b): T6 age gradient on NIH PA ----------------
    strata = ["<18\n(48 bệnh nhân)", "18–29\n(50 bệnh nhân)", "30–44\n(48 bệnh nhân)", "45–59\n(46 bệnh nhân)", "≥60\n(46 bệnh nhân)"]
    x = np.arange(len(strata))
    auroc_t6 = [0.746, 0.822, 0.868, 0.779, 0.799]

    ax2.axhline(0.686, color=GREEN, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)
    ax2.text(0.05, 0.694, "Probe người lớn (0,686)", color=GREEN, fontsize=8.1, va="bottom")

    ax2.axhline(0.571, color=GRAY, linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
    ax2.text(0.05, 0.579, "Xáo nhãn người lớn (0,571)", color=GRAY, fontsize=8.1, va="bottom")

    ax2.plot(x, auroc_t6, color=BLUE, marker="o", markersize=6, linewidth=2.0, zorder=4, label="M1 ensemble")
    for xi, yi in zip(x, auroc_t6):
        offset = 0.013 if xi != 3 else -0.025
        va = "bottom" if xi != 3 else "top"
        ax2.text(xi, yi + offset, fmt(yi), ha="center", va=va, fontsize=8.4, fontweight="bold", color=BLUE)

    ax2.text(
        0.97, 0.05,
        "Spearman ρ = 0,200 (< 0,60)",
        transform=ax2.transAxes,
        ha="right", va="bottom",
        fontsize=8.2, color=TXT,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f7fa", edgecolor="#d0d7de", linewidth=0.7),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(strata, fontsize=8.3)
    ax2.set_ylim(0.52, 0.92)
    ax2.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
    ax2.set_yticklabels([f"{v:.2f}".replace(".", ",") for v in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]], fontsize=8.3)
    ax2.set_xlabel("Nhóm tuổi (bệnh nhân dương PA)", fontsize=8.8, labelpad=5)
    ax2.set_ylabel("AUROC tầng PA (NIH)", fontsize=8.8)
    ax2.set_title("(b) AUROC theo nhóm tuổi trên NIH PA (T6)", fontsize=10.0, fontweight="bold", pad=8)

    out_pdf = OUT / "p1_stage2_diag.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_stage2_figure()
