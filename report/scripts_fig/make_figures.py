"""Sinh các hình minh hoạ cho báo cáo ĐACN (chạy: python scripts_fig/make_figures.py <đường dẫn repo cxr-drr-da-v2>).

Mọi số liệu trong các biểu đồ được chép từ tài liệu của repo (docs/DECISIONS.md, docs/RUNBOOK_P1_NEG.md,
docs/data_cards/*.md, docs/REX_DRR_DATASET_PLAN.md, archive/phase0/docs/PHASE0_FREEZE.md). Hình phantom dùng
trực tiếp hàm `weighted_from_projections` của repo trên một khối 3D tổng hợp (không dùng dữ liệu bệnh nhân).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "Images" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

C1, C2, C3 = "#257de0", "#f47230", "#00b894"   # 3 slot đầu của bảng màu tham chiếu (đạt kiểm tra CVD)
GRID, TXT, TXT2 = "#d9d9d9", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 1. phantom DRR
def phantom_figure(repo: Path):
    sys.path.insert(0, str(repo / "src"))
    from drr_pipeline.weighted import category_projections, weighted_from_projections  # noqa: E402

    D, H, W = 96, 160, 160                       # trục 0 = hướng tia (trước -> sau), (H, W) = mặt phẳng detector
    d, y, x = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    rho = np.zeros((D, H, W))
    m = np.zeros((D, H, W), np.int64)
    body = (((d - 48) / 40.0) ** 2 + ((x - 80) / 70.0) ** 2 < 1) & (y > 8) & (y < 156)
    rho[body] = 1.0
    lungR = (((d - 46) / 26.0) ** 2 + ((x - 50) / 24.0) ** 2 + ((y - 70) / 50.0) ** 2) < 1
    lungL = (((d - 46) / 26.0) ** 2 + ((x - 112) / 22.0) ** 2 + ((y - 70) / 50.0) ** 2) < 1
    heart = (((d - 40) / 20.0) ** 2 + ((x - 92) / 22.0) ** 2 + ((y - 100) / 26.0) ** 2) < 1
    lung = (lungR | lungL) & ~heart
    rho[lung] = 0.22
    rho[heart] = 1.06
    m[lung] = 1
    spine = (((d - 80) / 7.0) ** 2 + ((x - 80) / 7.0) ** 2 < 1) & (y > 8) & (y < 156)
    rho[spine] = 1.8
    for k in range(7):                           # xương sườn: vòng mỏng quanh lồng ngực
        yc = 30 + 16 * k
        ring = (np.abs(np.sqrt(((d - 48) / 38.0) ** 2 + ((x - 80) / 66.0) ** 2) - 0.97) < 0.035) & (np.abs(y - yc - 0.15 * (x - 80)) < 2.5)
        rho[ring & body] = 1.7
    lesion = (((d - 40) / 12.0) ** 2 + ((x - 46) / 13.0) ** 2 + ((y - 92) / 14.0) ** 2) < 1
    lesion &= lungR
    rho[lesion] = 0.95                           # đông đặc: phế nang chứa dịch, gần mật độ nước
    m[lesion] = 2

    M, R = category_projections(rho, m)
    p_plain, _, pi2_plain, _ = weighted_from_projections(M, R, (1.0, 1.0, 1.0), 0.0, 0.0)
    p_w, _, _, _ = weighted_from_projections(M, R, (1.0, 1.0, 6.0), 0.0, 0.0)
    label = (pi2_plain > 0).astype(float)

    def disp(p):                                 # X-quang: vùng suy giảm nhiều (xương) sáng
        q = p[p > 0]
        lo, hi = np.percentile(q, [1, 99])
        return np.clip((p - lo) / (hi - lo + 1e-9), 0, 1)

    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2))
    for a in ax:
        a.grid(False); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].imshow(disp(p_plain), cmap="gray"); ax[0].set_title("(a) DRR thường\n$w=(1,1,1)$", fontsize=8)
    ax[1].imshow(disp(p_w), cmap="gray"); ax[1].set_title("(b) DRR có trọng số\n$w=(1,1,6)$", fontsize=8)
    im = ax[2].imshow(pi2_plain, cmap="magma"); ax[2].set_title("(c) Tỉ lệ đóng góp\ncủa tổn thương $\\pi^2$", fontsize=8)
    ax[3].imshow(disp(p_plain), cmap="gray"); ax[3].imshow(np.ma.masked_where(label == 0, label), cmap="autumn", alpha=0.55)
    ax[3].set_title("(d) Nhãn chiếu 2D\n$\\pi^2>T_2=0$", fontsize=8)
    fig.colorbar(im, ax=ax[2], fraction=0.046, pad=0.02)
    save(fig, "phantom_drr")
    return int(label.sum())


# ---------------------------------------------------------------- 2. ReX cohort
def rex_cohort():
    signs = ["Đông đặc", "Xẹp phổi", "Tràn dịch\nmàng phổi", "Tràn khí\nmàng phổi", "Tim to\n(chỉ báo cáo)"]
    train = [514, 302, 150, 10, 57]
    val = [4, 5, 2, 0, 1]
    test = [4, 0, 2, 0, 3]
    y = np.arange(len(signs))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.barh(y, train, color=C1, height=0.6, label="train", edgecolor="white", linewidth=1)
    ax.barh(y, val, left=train, color=C2, height=0.6, label="val", edgecolor="white", linewidth=1)
    ax.barh(y, test, left=np.add(train, val), color=C3, height=0.6, label="test nội bộ", edgecolor="white", linewidth=1)
    for yi, t, v, s in zip(y, train, val, test):
        ax.text(t + v + s + 6, yi, f"{t} / {v} / {s}", va="center", fontsize=8, color=TXT)
    ax.set_yticks(y); ax.set_yticklabels(signs)
    ax.set_xlabel("Số CT có finding của dấu hiệu (sau lọc, revision đã khoá)")
    ax.set_xlim(0, 620); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=3)
    save(fig, "rex_cohort")


# ---------------------------------------------------------------- 3. cân bằng metadata
def balance():
    arms = ["R (ngẫu nhiên)", "N-strict", "N-relevant", "Rm (ghép cặp)", "N ghép cặp (+giới)"]
    cons = [0.633, 0.816, 0.796, 0.486, 0.439]
    eff = [0.750, 0.876, 0.859, 0.440, 0.410]
    y = np.arange(len(arms))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    ax.barh(y + 0.18, cons, height=0.34, color=C1, label="Đông đặc", edgecolor="white", linewidth=1)
    ax.barh(y - 0.18, eff, height=0.34, color=C2, label="Tràn dịch", edgecolor="white", linewidth=1)
    for yi, a, b in zip(y, cons, eff):
        ax.text(a + 0.008, yi + 0.18, f"{a:.3f}".replace(".", ","), va="center", fontsize=7.5)
        ax.text(b + 0.008, yi - 0.18, f"{b:.3f}".replace(".", ","), va="center", fontsize=7.5)
    ax.axvline(0.5, color=TXT2, lw=1, ls="-")
    ax.axvline(0.55, color=TXT2, lw=1, ls="--")
    ax.axvline(0.70, color=TXT2, lw=1, ls=":")
    ax.text(0.552, len(arms) - 0.55, "ngưỡng 0,55", fontsize=7, color=TXT2)
    ax.text(0.702, len(arms) - 0.55, "cảnh báo 0,70", fontsize=7, color=TXT2)
    ax.set_yticks(y); ax.set_yticklabels(arms)
    ax.set_xlim(0.35, 0.95); ax.set_ylim(-0.6, len(arms) - 0.25)
    ax.set_xlabel("AUROC đường tắt (hồi quy logistic chỉ trên metadata: tuổi, giới,\nđường kính tái tạo, khoảng cách điểm ảnh,\nkhoảng cách giữa các lát, số lát, hãng máy)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.50))
    save(fig, "cohort_balance")


# ---------------------------------------------------------------- 4. NIH nhi
def nih():
    groups = ["< 5", "5–9", "10–14", "15–17"]
    ptx = [1, 24, 108, 181]; eff = [3, 77, 185, 188]; cons = [11, 91, 103, 73]; nf = [188, 652, 1176, 1033]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(groups))
    w = 0.26
    ax[0].bar(x - w, cons, w, color=C1, label="Đông đặc", edgecolor="white", linewidth=1)
    ax[0].bar(x, eff, w, color=C2, label="Tràn dịch", edgecolor="white", linewidth=1)
    ax[0].bar(x + w, ptx, w, color=C3, label="Tràn khí", edgecolor="white", linewidth=1)
    ax[0].set_xticks(x); ax[0].set_xticklabels(groups); ax[0].set_xlabel("Nhóm tuổi (năm)")
    ax[0].set_ylabel("Số ảnh dương"); ax[0].grid(axis="x", visible=False)
    ax[0].legend(loc="upper left", fontsize=7.5)
    ax[0].set_title("(a) Ảnh dương theo tuổi (No Finding: " + " / ".join(f"{v:,}".replace(",", ".") for v in nf) + ")", fontsize=8)
    signs = ["Tràn khí", "Tràn dịch", "Đông đặc"]
    full = [0.600, 0.659, 0.672]; lo = [0.518, 0.619, 0.632]; hi = [0.701, 0.697, 0.708]
    agesex = [0.583, 0.512, 0.452]; age = [0.553, 0.499, 0.493]
    yy = np.arange(3)[::-1]
    ax[1].errorbar(full, yy, xerr=[np.subtract(full, lo), np.subtract(hi, full)], fmt="o", color=C2, ms=5, capsize=3,
                   label="tuổi + giới + tư thế")
    ax[1].plot(agesex, yy + 0.18, "s", color=C1, ms=5, label="tuổi + giới")
    ax[1].plot(age, yy - 0.18, "D", color=C3, ms=5, label="chỉ tuổi")
    ax[1].axvline(0.5, color=TXT2, lw=1)
    ax[1].set_yticks(yy); ax[1].set_yticklabels(signs); ax[1].set_xlim(0.40, 0.75)
    ax[1].set_xlabel("AUROC chỉ từ metadata (CI 95% theo bệnh nhân)")
    ax[1].set_title("(b) Đường tắt metadata trên NIH < 18 tuổi", fontsize=8)
    ax[1].legend(loc="upper center", fontsize=7, ncol=3, bbox_to_anchor=(0.45, -0.25), handletextpad=0.2, columnspacing=0.8)
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "nih_peds")


# ---------------------------------------------------------------- 5. bộ lọc báo cáo
def report_filter():
    versions = ["Luật nhánh R\n(ReX)", "CT-RATE\nlần 1", "CT-RATE\nlần 2", "CT-RATE\nlần 3"]
    eff = [5840, 225, 20, 18]; cons = [409, 39, 20, 14]
    x = np.arange(4); w = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    ax.bar(x - w / 2, cons, w, color=C1, label="Đông đặc", edgecolor="white", linewidth=1)
    ax.bar(x + w / 2, eff, w, color=C2, label="Tràn dịch", edgecolor="white", linewidth=1)
    for xi, a, b in zip(x, cons, eff):
        ax.text(xi - w / 2, a * 1.15, f"{a:,}".replace(",", "."), ha="center", fontsize=7.5)
        ax.text(xi + w / 2, b * 1.15, f"{b:,}".replace(",", "."), ha="center", fontsize=7.5)
    ax.set_yscale("log"); ax.set_ylim(8, 20000)
    ax.set_xticks(x); ax.set_xticklabels(versions)
    ax.set_ylabel("Số khối ảnh bị loại\n(trên 6.924 khối ảnh)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, "report_filter")


# ---------------------------------------------------------------- 6. giai đoạn 0
def phase0():
    labels = ["B0\n(yếu tố\nngoài tổn thương)", "M1\n(chỉ DRR)", "M4 AdaBN\n(fold 0)", "M7 zero-shot\nBiomedCLIP", "Trần\n(giám sát đích)"]
    adult = [0.797, 0.809, 0.820, 0.973, 0.985]
    ped = [0.684, 0.624, 0.649, 0.696, 0.824]
    x = np.arange(len(labels)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.bar(x - w / 2, adult, w, color=C1, label="Đích người lớn (COVID-19 Radiography)", edgecolor="white", linewidth=1)
    ax.bar(x + w / 2, ped, w, color=C2, label="Đích nhi (VinDr-PCXR)", edgecolor="white", linewidth=1)
    for xi, a, b in zip(x, adult, ped):
        ax.text(xi - w / 2, a + 0.01, f"{a:.3f}".replace(".", ","), ha="center", fontsize=7)
        ax.text(xi + w / 2, b + 0.01, f"{b:.3f}".replace(".", ","), ha="center", fontsize=7)
    ax.set_ylim(0.5, 1.05); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("AUROC trên tập kiểm tra")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "phase0_results")


if __name__ == "__main__":
    repo = Path(sys.argv[1])
    n = phantom_figure(repo)
    rex_cohort(); balance(); nih(); report_filter(); phase0()
    print("phantom label px:", n, "->", OUT)
