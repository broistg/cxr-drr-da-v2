"""Kiểm mask huấn luyện (nhãn DRR) trước P1-T5: mask có đánh dấu những tia gần như không đổi ảnh không?

Với luật nhãn của dấu hiệu (configs/signs/<tên>.yaml: một bộ trọng số, một T2, min_mask_px), mask của một pose dương là pi2 > T2 với
pi2 = phần chiều dài tia đi qua voxel tổn thương (trọng số đều). Khi T2 = 0 mọi tia cắt ÍT NHẤT MỘT voxel tổn thương đều là pixel dương,
kể cả tia chỉ chạm vài voxel giữa hàng trăm voxel mô bình thường: pixel đó gần như không đổi độ sáng ảnh, nhưng vẫn là "tổn thương" trong nhãn
(vấn đề nhãn–ảnh không khớp mà DRR4Covid xử lý bằng trọng số và T2 = 0,20).

Script đo, trên mẫu CT dương có cache:
  - phân bố pi2 trong mask: tỉ lệ pixel mask có pi2 < 0,02 / 0,05 / 0,10 / 0,20 ("mờ");
  - độ nhìn thấy: (trung bình ảnh trong mask − ngoài mask, trong vùng thân sáng của ảnh, img > 10) / độ lệch chuẩn ngoài mask, toàn mask và riêng phần pi2 >= 0,20;
  - số pixel và tỉ lệ mask so với vết chiếu phổi;
và vẽ bảng ảnh: ảnh DRR với viền mask (xanh) và viền pi2 >= 0,20 (đỏ), cùng bản đồ pi2.
Chỉ mô tả; không đổi nhãn. Quyết định dùng T2 khác phải sửa đặc tả P1-T5 trước khi chạy (và đổi cả tập pose được giữ).

    python scripts/diag/mask_check.py --sign consolidation --splits data/processed/source_splits/consolidation_Rm.yaml \
        --drr-out data/processed/drr/consolidation --n-cases 40
Đầu ra: outputs/qc/mask_<dấu hiệu>.json và mask_<dấu hiệu>_sheet.png (ảnh DRR từ CT-RATE: dữ liệu phái sinh, không chia sẻ ngoài nhóm).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import dataset as D  # noqa: E402
from drr_pipeline import signs as SG  # noqa: E402
from drr_pipeline import train_data as T  # noqa: E402
from drr_pipeline.weighted import weighted_from_projections  # noqa: E402

FAINT = (0.02, 0.05, 0.10, 0.20)


def pose_stats(M, R, w, T2: float, min_px: int):
    """Thống kê mask của một pose dương; None nếu pose bị loại theo luật (không đủ pixel)."""
    p, _, pi2, _ = weighted_from_projections(M, R, tuple(w), 0.0, T2)
    mask = pi2 > T2
    n = int(mask.sum())
    if n < max(min_px, 1):
        return None
    img = D.to_uint8(p).astype(float)
    foot = img > 10        # vùng thân trên ảnh; ReX không có mask phổi (M[1]=0) nên không dùng M[1]+M[2]
    out = foot & ~mask

    def vis(m):
        return float((img[m].mean() - img[out].mean()) / max(img[out].std(), 1e-6)) if m.any() and out.sum() > 10 else float("nan")
    strong = mask & (pi2 >= 0.20)
    return {"n_mask": n, "mask_frac_of_foot": float(n / max(1, foot.sum())), "faint": {f"pi2<{t}": float((pi2[mask] < t).mean()) for t in FAINT},
            "visibility_all": vis(mask), "visibility_pi2_ge_0.2": vis(strong), "n_pi2_ge_0.2": int(strong.sum()), "img": img, "mask": mask, "pi2": pi2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--drr-out", type=Path, required=True)
    ap.add_argument("--profile", default="moderate")
    ap.add_argument("--view", default="ap")
    ap.add_argument("--n-cases", type=int, default=40)
    ap.add_argument("--poses-per-case", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheet-n", type=int, default=12)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/qc")
    ap.add_argument("--t2", type=float, default=None, help="chỉ để xem trước: ghi đè T2 của luật nhãn (đếm pose còn lại và độ nhìn thấy với T2 khác); không đổi nhãn huấn luyện")
    ap.add_argument("--tag", default="", help="hậu tố tên tệp đầu ra (ví dụ _t2_005) để không ghi đè kết quả T2 mặc định")
    a = ap.parse_args()
    sg = SG.load_sign(a.sign)
    mk = T.sign_source_kwargs(sg)
    w, T2, min_px = mk["weights"][0], mk["thresholds"][0], mk["min_px"]
    if a.t2 is not None:
        T2 = float(a.t2)
    roles = T.load_roles(a.splits) or {}
    folds = T.load_splits(a.splits)
    cases = [c for f in folds.values() for c in f if roles.get(c, "positive") == "positive" and D.cache_path(a.drr_out, a.profile, a.view, c).exists()]
    rng = np.random.default_rng(a.seed)
    cases = sorted(rng.choice(cases, min(a.n_cases, len(cases)), replace=False).tolist()) if cases else []
    if not cases:
        sys.exit("không có CT dương có cache trong " + str(a.drr_out))
    rows, ex, dropped = [], [], 0
    for c in cases:
        z = D.load_cache(D.cache_path(a.drr_out, a.profile, a.view, c))
        for i in rng.choice(len(z["M_positive"]), min(a.poses_per_case, len(z["M_positive"])), replace=False):
            s = pose_stats(z["M_positive"][i], z["R_positive"][i], w, T2, min_px)
            if s is None:
                dropped += 1
                continue
            if len(ex) < a.sheet_n:
                ex.append((c, int(i), s))
            rows.append({k: v for k, v in s.items() if k not in ("img", "mask", "pi2")} | {"case": c, "pose": int(i)})
    def med(f):
        v = np.array([r[f] if not isinstance(f, tuple) else r[f[0]][f[1]] for r in rows], float)
        return float(np.nanmedian(v)) if len(v) else float("nan")
    summary = {"sign": a.sign, "weights": w, "T2": T2, "min_mask_px": min_px, "n_cases": len(cases), "n_poses_ok": len(rows), "n_poses_dropped_by_rule": dropped,
               "median_mask_frac_of_foot": med("mask_frac_of_foot"), "median_n_mask": med("n_mask"),
               "median_faint_share": {f"pi2<{t}": med(("faint", f"pi2<{t}")) for t in FAINT},
               "median_visibility_all": med("visibility_all"), "median_visibility_pi2_ge_0.2": med("visibility_pi2_ge_0.2"),
               "share_poses_visibility_all_below_0.5": float(np.mean([r["visibility_all"] < 0.5 for r in rows])) if rows else float("nan")}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"mask_{a.sign}{a.tag}.json").write_text(json.dumps({"summary": summary, "poses": rows}, indent=1), encoding="utf8")
    print(json.dumps(summary, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, len(ex), figsize=(2.3 * len(ex), 4.8), squeeze=False)
        for j, (c, i, s) in enumerate(ex):
            axs[0, j].imshow(s["img"], cmap="gray")
            axs[0, j].contour(s["mask"], levels=[0.5], colors="lime", linewidths=0.8)
            axs[0, j].contour(s["pi2"] >= 0.20, levels=[0.5], colors="red", linewidths=0.8)
            axs[1, j].imshow(s["pi2"], cmap="magma", vmin=0, vmax=0.5)
            axs[0, j].set_title(f"{c[-9:]} #{i}", fontsize=7)
            axs[0, j].axis("off"); axs[1, j].axis("off")
        fig.suptitle(f"{a.sign}: xanh = mask (pi2 > {T2:g}); đỏ = pi2 >= 0,20; hàng dưới = pi2", fontsize=8)
        fig.tight_layout(); fig.savefig(a.out_dir / f"mask_{a.sign}{a.tag}_sheet.png", dpi=130); plt.close(fig)
        print("->", a.out_dir / f"mask_{a.sign}{a.tag}_sheet.png")
    except Exception as e:
        print("không vẽ được bảng ảnh:", e)


if __name__ == "__main__":
    main()
