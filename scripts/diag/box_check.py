"""Kiểm hộp VinDr-PCXR sau khi đổi sang ảnh 256x256 đệm vuông: hộp có nằm đúng chỗ không, và "mức ngẫu nhiên" của pointing game từ đâu ra.

train_seg.py báo `chance` = trung bình tỉ lệ diện tích hộp / vùng ảnh thật (smoke run: 0,021). Pointing game là chỉ số chính của P1-T5, nên cần xem mắt rằng
`localization.map_box_to_square` đặt hộp đúng lên ảnh PNG đã đệm (đệm giữa, co về 256) và rằng diện tích hộp nhỏ như vậy là thật.
In: số ảnh/hộp, phân vị diện tích hộp (tỉ lệ vùng ảnh), số hộp mỗi ảnh; vẽ bảng ảnh PNG kèm hộp (đỏ) và viền vùng ảnh thật (xanh).
Chỉ mô tả; không đổi gì.

    python scripts/diag/box_check.py --sign consolidation --n-sheet 24
Đầu ra: outputs/qc/box_check_<dấu hiệu>.json và box_check_<dấu hiệu>_sheet.png (ảnh VinDr: dữ liệu có điều kiện truy cập, không chia sẻ ngoài nhóm).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import localization as L  # noqa: E402
from drr_pipeline import signs as SG  # noqa: E402
from drr_pipeline import target_data as TD  # noqa: E402
from drr_pipeline.boxes import load_boxes  # noqa: E402


def box_stats(rows, boxes_by_id, size: int = 256):
    """Với mỗi dòng manifest có hộp: (image_id, hộp trên 256, tỉ lệ diện tích hộp/vùng ảnh, số hộp)."""
    out = []
    for r in rows:
        bl = boxes_by_id.get(r["image_id"], [])
        if not bl:
            continue
        nr, nc = int(r["rows"]), int(r["cols"])
        gt = [L.map_box_to_square(b, nr, nc, size) for b in bl]
        region = L.boxes_mask([L.map_box_to_square((0, 0, nc, nr), nr, nc, size)], size)
        m = L.boxes_mask(gt, size) & region
        if m.any():
            out.append({"image_id": r["image_id"], "split": r["split"], "boxes": gt, "area_frac": float(m.sum() / max(1, region.sum())), "n_boxes": len(gt)})
    return out


def summarize(stats):
    if not stats:
        return {"n_images": 0}
    a = np.array([s["area_frac"] for s in stats])
    return {"n_images": len(stats), "n_boxes": int(sum(s["n_boxes"] for s in stats)), "area_frac_mean": float(a.mean()),
            "area_frac_percentiles": {str(q): float(np.percentile(a, q)) for q in (5, 25, 50, 75, 95)},
            "share_images_area_ge_0.10": float((a >= 0.10).mean()), "boxes_per_image_mean": float(np.mean([s["n_boxes"] for s in stats]))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", required=True)
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--annotations-train", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_train.csv")
    ap.add_argument("--annotations-test", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_test.csv")
    ap.add_argument("--n-sheet", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/qc")
    a = ap.parse_args(argv)
    classes = SG.load_sign(a.sign)["target"]["box_classes"]
    rows = TD.read_manifest(a.vindr_dir)
    boxes = {}
    for p in (a.annotations_train, a.annotations_test):
        for iid, bl in load_boxes(p).items():
            boxes.setdefault(iid, []).extend(b for c, b in bl if c in classes)
    stats = box_stats(rows, boxes)
    res = {"sign": a.sign, "box_classes": list(classes), **summarize(stats)}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"box_check_{a.sign}.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps(res, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        rng = np.random.default_rng(a.seed)
        pick = [stats[i] for i in sorted(rng.choice(len(stats), min(a.n_sheet, len(stats)), replace=False))]
        by = {r["image_id"]: r for r in rows}
        nc = 6
        nr = int(np.ceil(len(pick) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.5 * nr), squeeze=False)
        for ax in axs.ravel():
            ax.axis("off")
        for ax, s in zip(axs.ravel(), pick):
            r = by[s["image_id"]]
            ax.imshow(TD.load_png(a.vindr_dir, r), cmap="gray", vmin=0, vmax=255)
            for (x0, y0, x1, y1) in s["boxes"]:
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=1.0))
            region = L.map_box_to_square((0, 0, int(r["cols"]), int(r["rows"])), int(r["rows"]), int(r["cols"]))
            ax.add_patch(Rectangle((region[0], region[1]), region[2] - region[0], region[3] - region[1], fill=False, ec="lime", lw=0.6, ls="--"))
            ax.set_title(f"{s['image_id'][-8:]} {s['area_frac']:.3f}", fontsize=6)
        fig.suptitle(f"{a.sign}: đỏ = hộp trên ảnh 256; xanh nét đứt = vùng ảnh thật; số = tỉ lệ diện tích hộp", fontsize=8)
        fig.tight_layout(); fig.savefig(a.out_dir / f"box_check_{a.sign}_sheet.png", dpi=130); plt.close(fig)
        print("->", a.out_dir / f"box_check_{a.sign}_sheet.png")
    except Exception as e:
        print("không vẽ được bảng ảnh:", e)
    return res


if __name__ == "__main__":
    main()
