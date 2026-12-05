"""C-CAM của P1-T5: pointing game của CAM của bộ phân loại M1 trên đúng các ảnh VinDr-PCXR dùng cho S/J (docs/specs/P1-T5, mục 3 và 4).

  python scripts/cam_pointing.py --sign consolidation --all --out-root outputs/p1_t1 --out outputs/p1_t5/cam_pointing.csv
  python scripts/cam_pointing.py --sign consolidation --runs <run> [<run> ...] --out-root outputs/p1_t1
  python scripts/summarize_p1_t5.py --seg-dir outputs/p1_t5 --cls-dir outputs/p1_t1 --cam-csv outputs/p1_t5/cam_pointing.csv

Run C = M1 (arm a0, không phải null) của T1 với N = tất cả (`--all` chọn theo args: a0, không null, `max_train_cases` rỗng; tên run N = tất cả KHÔNG có hậu tố `_n...`). CAM = ReLU(sum w_c A_c)
trên bản đồ 8 x 8 cuối, phóng lên 256 (không dùng nhãn hay ảnh đích để huấn luyện); chấm bằng `localization.localize_rows` giống S/J. Ghi
`<out>` (trung bình theo ảnh qua các run: cột image_id, hit, enrichment, chance, n_runs) và `<out>_per_run.csv` (từng run). Cần torch và ảnh VinDr-PCXR
(PhysioNet DUA: chỉ chạy trên máy của người đã ký; tệp ra chỉ có image_id và số, không có ảnh).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drr_pipeline import cam_eval as CE  # noqa: E402
from drr_pipeline import localization as L  # noqa: E402
from drr_pipeline import nih_eval as NE  # noqa: E402

FIELDS = ["image_id", "hit", "enrichment", "chance", "n_runs"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--out-root", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--all", action="store_true", help="mọi run a0 thật (không null) của --sign có best.pt trong --out-root, lọc bằng --match")
    ap.add_argument("--match", default="", help="với --all: (tùy chọn) chuỗi con của tên run; N tất cả chọn theo args")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--annotations-train", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_train.csv")
    ap.add_argument("--annotations-test", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_test.csv")
    ap.add_argument("--out", type=Path, default=Path("outputs/p1_t5/cam_pointing.csv"))
    a = ap.parse_args()

    import torch
    from drr_pipeline import sign_labels as SL
    from drr_pipeline import signs as SG
    from drr_pipeline import target_crossfit as TC
    from drr_pipeline import target_data as TD
    from drr_pipeline.boxes import load_boxes
    from drr_pipeline.cls_net import Net

    runs = list(a.runs)
    if a.all:
        for r in NE.discover_runs(a.out_root, a.sign, a.match):
            args = json.loads((a.out_root / r / "metrics.json").read_text(encoding="utf8")).get("args", {})
            if args.get("arm") == "a0" and not args.get("shuffle_labels") and not args.get("max_train_cases") and r not in runs:
                runs.append(r)
    if not runs:
        sys.exit("không có run nào: dùng --runs hoặc --all (cần run a0 thật, N = tất cả, có best.pt)")
    print(f"{len(runs)} run C:", ", ".join(runs))

    # ---- cùng tập ảnh/hộp với train_seg.py ----
    sign = SG.load_sign(a.sign)
    classes = sign["target"]["box_classes"]
    rows = TD.read_manifest(a.vindr_dir)
    by_image = {}
    for p in (a.annotations_train, a.annotations_test):
        by_image.update(SL.classes_by_image(p))
    cf = TC.split_all(rows, by_image, classes, seed=0)
    boxes = {}
    for p in (a.annotations_train, a.annotations_test):
        for iid, bl in load_boxes(p).items():
            boxes.setdefault(iid, []).extend(b for c, b in bl if c in classes)
    sel = [r for r in cf["eval"] if r["role"] in TD.MAIN and boxes.get(r["image_id"])]     # chỉ ảnh có hộp (localize_rows bỏ phần còn lại)
    x, _, _, _ = TD.load_png_split(a.vindr_dir, sel, TD.MAIN)
    print(f"{len(sel)} ảnh có hộp lớp {classes}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_run, flat = [], []
    for r in runs:
        net = Net(dev, pretrained=False)
        net.model.load_state_dict(torch.load(a.out_root / r / "best.pt", map_location="cpu"))
        maps = CE.cam_maps(net, x)
        per = L.localize_rows(maps, sel, boxes, 0.5)
        per_run.append(per)
        flat += [dict(d, run=r) for d in per]
        s = L.summarize_localization(per)
        print(f"{r}: pointing {s['pointing']['rate']:.3f} (n {s['pointing']['n']}), mức ngẫu nhiên {s['pointing_chance_area_fraction']:.3f}, "
              f"enrichment trung vị {s['enrichment_median']:.2f}")
    agg = CE.aggregate(per_run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(agg)
    pr = a.out.with_name(a.out.stem + "_per_run.csv")
    with open(pr, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "image_id", "hit", "chance", "enrichment", "peak_x", "peak_y", "n_boxes"], extrasaction="ignore")
        w.writeheader(); w.writerows(flat)
    print(f"pointing trung bình theo ảnh: {np.mean([d['hit'] for d in agg]):.3f} trên {len(agg)} ảnh; đã ghi {a.out} và {pr}")


if __name__ == "__main__":
    main()
