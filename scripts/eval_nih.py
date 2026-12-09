"""Chấm điểm một run đã huấn luyện (best.pt) trên NIH nhi và tính AUROC theo tầng tư thế (D62; P1-T1/T3).

  python scripts/eval_nih.py --sign pleural_effusion --runs RUN [RUN ...]            # cần torch + ảnh NIH (data/raw/nih/images)
  python scripts/eval_nih.py --sign pleural_effusion --all --out-root outputs/p1_t3   # MỌI run của dấu hiệu trong out-root (bỏ qua run đã chấm); --match _n100 để lọc, --force để chấm lại
  python scripts/eval_nih.py --sign pleural_effusion --scores-csv preds.csv           # không cần torch: cột image, score
Mỗi run: outputs/nih/<sign>/<run>_predictions.csv và <run>.md; cả thư mục có `_summary.csv` (một dòng mỗi run: arm, fold, seed, N, AUROC gộp/PA/AP). Khi chấm nhiều nhánh cùng dấu hiệu (Rm, N) dùng `--out` khác nhau. Mỗi run: (AUROC gộp, gộp có trọng số tư thế, riêng PA, riêng AP; CI 95% bootstrap
theo bệnh nhân; tầng PA/AP có < 30 bệnh nhân dương bị đánh dấu KHÔNG KẾT LUẬN). Tiền xử lý ảnh giống prep_vindr (cắt phân vị 1–99,
đệm vuông, resize 256) và được lưu cache .npy. Mô hình không dùng nhãn NIH: chấm trên TOÀN BỘ ảnh đã chọn (không theo fold).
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

from drr_pipeline import cxr_prep as P  # noqa: E402
from drr_pipeline import nih_eval as N  # noqa: E402


def preprocess(images_dir: Path, names, size: int = 256) -> np.ndarray:
    from PIL import Image
    out = np.zeros((len(names), size, size), np.uint8)
    for i, n in enumerate(names):
        img = P.pad_square(P.to_uint8(np.asarray(Image.open(images_dir / n).convert("L")), monochrome1=False))
        out[i] = np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR if img.shape[0] < size else Image.LANCZOS))
    return out


def load_cached(images_dir: Path, names, cache: Path) -> np.ndarray:
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["names"]) == list(names):
            return z["x"]
    x = preprocess(images_dir, names)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, names=np.array(list(names)))
    return x


def score_run(run_dir: Path, x: np.ndarray) -> np.ndarray:
    import torch
    meta = run_dir / "metrics.json"
    arm = json.loads(meta.read_text(encoding="utf8"))["args"].get("arm") if meta.exists() else None
    if arm in ("s", "j", "null_s"):                                  # P1-T5: U-Net (train_seg.py); điểm = đầu phân loại (j) hoặc top-k
        from drr_pipeline.seg_net import SegNet
        ra = json.loads(meta.read_text(encoding="utf8"))["args"]
        sn = SegNet(torch.device("cuda" if torch.cuda.is_available() else "cpu"), with_cls=arm == "j", pretrained=False, topk_frac=ra.get("topk_frac", 0.01))
        sn.model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
        return sn.infer(x)[0]
    from drr_pipeline.cls_net import Net
    net = Net(torch.device("cuda" if torch.cuda.is_available() else "cpu"), pretrained=False)
    net.model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return net.predict(x)


def _write_summary(a):
    rows = N.summary_rows(a.out / a.sign, a.out_root)
    if rows:
        p = a.out / a.sign / "_summary.csv"
        with open(p, "w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=N.SUMMARY_COLS)
            w.writeheader(); w.writerows(rows)
        print(f"bảng tóm tắt {len(rows)} run: {p}")


# Dấu hiệu biến thể (P1-M1b): chỉ đổi DRR nguồn, nhãn NIH là của dấu hiệu gốc. Thư mục ra và việc tìm run vẫn theo tên biến thể.
NIH_LABEL_OF = {"consolidation_vis": "consolidation", "consolidation_w113": "consolidation"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", required=True, choices=["pneumothorax", "pleural_effusion", "consolidation", *NIH_LABEL_OF])
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/nih_peds/manifest.csv"))
    ap.add_argument("--images", type=Path, default=Path("data/raw/nih/images"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/nih_peds/x256.npz"))
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--all", action="store_true", help="chấm mọi run có best.pt của --sign trong --out-root (bỏ qua run đã chấm, trừ khi --force)")
    ap.add_argument("--match", default=None, help="với --all: chỉ các run có tên chứa chuỗi này (ví dụ _n100, a0_)")
    ap.add_argument("--force", action="store_true", help="với --all: chấm lại cả run đã có kết quả")
    ap.add_argument("--out-root", type=Path, default=Path("outputs/exp1"), help="thư mục chứa <run>/best.pt")
    ap.add_argument("--scores-csv", type=Path, help="điểm có sẵn (cột image, score), bỏ qua torch")
    ap.add_argument("--only-available", action="store_true", help="CHẠY THỬ: bỏ ảnh chưa tải (không dùng cache x256; kết quả không có giá trị kết luận)")
    ap.add_argument("--max-age", type=float, default=18.0, help="tuổi < max-age (nhạy cảm: 15)")
    ap.add_argument("--min-age", type=float, default=None, help="tuổi >= min-age (P1-T6 người lớn: --min-age 18 --max-age 200)")
    ap.add_argument("--label", default="NIH nhi", help="nhãn trong tiêu đề báo cáo (người lớn: 'NIH người lớn')")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("outputs/nih"))
    a = ap.parse_args()
    lab = NIH_LABEL_OF.get(a.sign, a.sign)        # cột nhãn trong manifest NIH
    if a.all:
        found = N.discover_runs(a.out_root, a.sign, a.match)
        done = {p.stem for p in (a.out / a.sign).glob("*.json")} if not a.force else set()
        a.runs = list(a.runs) + [r for r in found if r not in done and r not in a.runs]
        print(f"--all: {len(found)} run của {a.sign} trong {a.out_root}; chấm mới {len(a.runs)}, bỏ qua {len(found) - len([r for r in a.runs if r in found])} đã có kết quả")
        if not a.runs and not a.scores_csv:
            _write_summary(a)
            return
    if not a.runs and not a.scores_csv:
        ap.error("cần --runs, --all hoặc --scores-csv")
    rows = N.select(N.read_manifest(a.manifest), lab, a.max_age, a.min_age)
    if a.only_available:
        rows = [r for r in rows if (a.images / r["image"]).exists()]
        print(f"--only-available: còn {len(rows)} ảnh có trên đĩa")
        if not rows:
            sys.exit("không có ảnh nào trong " + str(a.images))
    names = [r["image"] for r in rows]
    print(f"{a.sign}: {len(rows)} ảnh (dương {sum(r[lab] == 'positive' for r in rows)}), tuổi {'' if a.min_age is None else f'>= {a.min_age:g} và '}< {a.max_age:g}")
    out = a.out / a.sign
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.scores_csv:
        with open(a.scores_csv, encoding="utf8", newline="") as f:
            d = {r["image"]: float(r["score"]) for r in csv.DictReader(f)}
        miss = [n for n in names if n not in d]
        if miss:
            sys.exit(f"thiếu điểm cho {len(miss)} ảnh (vd {miss[:3]})")
        jobs.append((a.scores_csv.stem, np.array([d[n] for n in names])))
    if a.runs:
        x = preprocess(a.images, names) if a.only_available else load_cached(a.images, names, a.cache)
        for run in a.runs:
            jobs.append((run, score_run(a.out_root / run, x)))
    for run, s in jobs:
        with open(out / f"{run}_predictions.csv", "w", encoding="utf8", newline="") as f:
            w = csv.writer(f); w.writerow(["image", "patient_id", "view", "label", "score"])
            for r, v in zip(rows, s):
                w.writerow([r["image"], r["patient_id"], r["view"], int(r[lab] == "positive"), f"{v:.6f}"])
        res = N.evaluate(rows, s, lab, a.n_boot)
        md = N.to_markdown(res, f"{a.label} (tuổi {'' if a.min_age is None else f'>= {a.min_age:g} và '}< {a.max_age:g}): {run}")
        (out / f"{run}.md").write_text(md, encoding="utf8")
        (out / f"{run}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")
        print(md)
    _write_summary(a)


if __name__ == "__main__":
    main()
