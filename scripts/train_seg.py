"""P1-T5: U-Net phân vùng đông đặc trên DRR (nhánh s, j, null_s), chấm phát hiện và định vị trên VinDr-PCXR.

    python scripts/train_seg.py --arm s --sign consolidation --splits data/processed/source_splits/consolidation_Rm.yaml \
        --drr-out data/processed/drr/consolidation --crossfit data/processed/vindr_pcxr/crossfit.csv --val-fold 0 --seed 0
    --arm j        # đa nhiệm: thêm đầu phân loại (loss mask + --cls-weight * BCE)
    --arm null_s   # kiểm soát: mask hoán vị vòng giữa các ảnh dương huấn luyện

Dữ liệu và fold giống scripts/train_cls.py (cùng --splits, --val-fold, --seed, --sign); mask huấn luyện = mask của ô nhãn của dấu hiệu (configs/signs).
Đích: VinDr-PCXR, MỌI ảnh (không dùng nhãn đích khi huấn luyện; fold --target-fold all). Điểm phát hiện: đầu phân loại (j) hoặc trung bình top-k xác suất
(s, null_s; k = --topk-frac). Định vị: pointing game trên ảnh dương có hộp của lớp box_classes của dấu hiệu, IoU hộp ở ngưỡng chọn trên source_val.
Đầu ra: outputs/<out-dir>/<run>/{metrics.json, predictions_test.csv, localization_per_image.csv, best.pt}
CHƯA chạy trên GPU thật: dán traceback nếu có. Đặc tả: docs/specs/P1-T5-localization-multitask.md.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import cls_eval as CE  # noqa: E402
from drr_pipeline.seg_data import SegDRR  # noqa: E402
from drr_pipeline import localization as L  # noqa: E402
from drr_pipeline import target_data as TD  # noqa: E402
from drr_pipeline import train_data as T  # noqa: E402
from drr_pipeline.target_data import MAIN, load_png_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["s", "j", "null_s"], required=True)
    ap.add_argument("--sign", required=True)
    ap.add_argument("--profile", default="moderate")
    ap.add_argument("--views", nargs="+", default=["ap"])
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=None, help="dừng sớm khi chỉ tiêu chọn checkpoint không cải thiện ngần này epoch liên tiếp (đăng ký trước trong spec; mặc định tắt). Xem stopping.py")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--cls-weight", type=float, default=1.0, help="j: trọng số loss phân loại (đặc tả: 1:1)")
    ap.add_argument("--topk-frac", type=float, default=0.01, help="s, null_s: tỉ lệ pixel dùng cho điểm top-k (đăng ký 1%%)")
    ap.add_argument("--mask-t2", type=float, default=None,
                    help="CHỈ KHI ĐÃ SỬA ĐẶC TẢ: ghi đè T2 của luật nhãn (mặc định dùng T2 của configs/signs; đổi T2 cũng đổi tập pose được giữ)")
    ap.add_argument("--dense-hu", type=float, default=None,
                    help="CHỈ KHI ĐÃ ĐĂNG KÝ (nhánh phụ S-dense, spec mục 3): mask chỉ giữ pixel có HU trung bình dọc tia qua tổn thương >= giá trị này (ví dụ -300); ảnh không đổi")
    ap.add_argument("--no-img-cache", action="store_true", help="không đọc/ghi imgcache (ảnh và mask dựng sẵn, xem seg_data.py)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-train-cases", type=int, default=0)
    ap.add_argument("--only-cached", action="store_true")
    ap.add_argument("--skip-if-done", action="store_true")
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--drr-out", type=Path, default=Path("outputs/drr"))
    ap.add_argument("--crossfit", type=Path, required=True, help="crossfit.csv của VinDr-PCXR (make_target_folds.py)")
    ap.add_argument("--annotations-train", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_train.csv")
    ap.add_argument("--annotations-test", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_test.csv")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/p1_t5"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    a.target_fold = "all"          # M1/S/J không dùng ảnh/nhãn đích khi huấn luyện: chấm mọi ảnh

    import torch
    from drr_pipeline import seg_train as ST
    from drr_pipeline import sign_labels as SL
    from drr_pipeline import signs as SG
    from drr_pipeline import target_crossfit as TC
    from drr_pipeline.boxes import load_boxes
    from drr_pipeline.seg_net import SegNet

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ST.seg_run_name(a)
    out = a.out_dir / run
    print(f"RUN_NAME={run}")
    if a.skip_if_done and (out / "metrics.json").exists():
        print("already done, skipping:", out)
        return
    out.mkdir(parents=True, exist_ok=True)

    # ---- nguồn DRR ----
    avail = None
    if a.only_cached:
        avail = {p.stem for p in (a.drr_out / "cache" / a.profile / a.views[0]).glob("*.npz")}
    val_cases, train_cases = T.split_cases(a.splits, a.val_fold, a.max_train_cases, a.seed, available=avail)
    assert val_cases and train_cases, "không đủ ca ở fold val/train"
    sign = SG.load_sign(a.sign)
    mk = T.sign_source_kwargs(sign)
    if a.mask_t2 is not None:
        mk["thresholds"] = [float(a.mask_t2)]
    roles = T.load_roles(a.splits)
    src_val = SegDRR(a.drr_out, a.profile, a.views, val_cases, eval_mode=True, case_roles=roles, dense_hu=a.dense_hu, img_cache=not a.no_img_cache, **mk)
    src_tr = SegDRR(a.drr_out, a.profile, a.views, train_cases, case_roles=roles, dense_hu=a.dense_hu, img_cache=not a.no_img_cache, **mk)
    print(f"source val: {len(src_val)} ảnh ({int(src_val.labels().sum())} dương); train: {len(src_tr)} ảnh ({int(src_tr.labels().sum())} dương, {src_tr.dropped} pose dương bị loại)")

    # ---- đích VinDr (chỉ để chấm) ----
    rows = TD.read_manifest(a.vindr_dir)
    by_image = {}
    for p in (a.annotations_train, a.annotations_test):
        by_image.update(SL.classes_by_image(p))
    classes = sign["target"]["box_classes"]
    cf = TC.split_all(rows, by_image, classes, seed=a.seed)
    xv, yv, _, _ = load_png_split(a.vindr_dir, cf["val"], MAIN)
    xt, yt, idt, rolet = load_png_split(a.vindr_dir, cf["eval"], MAIN)
    sel_rows = [r for r in cf["eval"] if r["role"] in MAIN]
    boxes = {}
    for p in (a.annotations_train, a.annotations_test):
        for iid, bl in load_boxes(p).items():
            boxes.setdefault(iid, []).extend(b for c, b in bl if c in classes)

    # ---- huấn luyện ----
    net = SegNet(dev, with_cls=a.arm == "j", pretrained=not a.no_pretrained, topk_frac=a.topk_frac)
    hist, best_state, last_state, thr = ST.fit(net, a, src_tr, src_val, a.epochs, rng)
    be = max((h for h in hist if h.get("best")), key=lambda h: h["epoch"])

    # ---- chấm đích: checkpoint đã chọn ----
    net.model.load_state_dict(best_state)
    sv, _ = net.infer(xv)
    st, maps = net.infer(xt, keep_maps=True)
    test = CE.evaluate_scores(yv, sv, yt, st, rolet, a.bootstrap, a.seed)
    per = L.localize_rows(maps, sel_rows, boxes, thr)
    loc = L.summarize_localization(per)
    loc["threshold_from_source_val"] = thr
    import torch as _t
    _t.save(best_state, out / "best.pt")
    res = {"run": run, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "epochs": a.epochs, "epochs_run": len(hist), "best_epoch": be["epoch"],
           "select": "source_val_dice@0.5", "source_val": {k: v for k, v in be.items() if k.startswith("source_val_")},
           "test": test, "localization": loc, "history": hist}
    CE.write_outputs(out, res, idt, rolet, yt, st)
    with open(out / "localization_per_image.csv", "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=["image_id", "hit", "hit_center", "chance", "enrichment", "enrichment_center", "iou", "peak_x", "peak_y", "n_boxes"])
        wr.writeheader(); wr.writerows(per)
    print(f"\nSELECTED epoch {be['epoch']}: AUROC {test['auroc']:.4f} (CI {test['auroc_ci95'][0]:.4f}-{test['auroc_ci95'][1]:.4f}) | "
          f"pointing {json.dumps(loc.get('pointing'))} chance {loc.get('pointing_chance_area_fraction')} | IoU mean {loc.get('iou_mean')}")
    print("saved:", out)


if __name__ == "__main__":
    main()
