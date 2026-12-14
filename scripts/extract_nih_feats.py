"""P1-T6 sửa đổi 1: đặc trưng ResNet-18 ImageNet đóng băng (GAP 512-d, cùng tiền xử lý và chuẩn hoá như M1) cho ảnh NIH, dùng cho probe tham chiếu độ khó.

  python scripts/extract_nih_feats.py --manifest data/processed/nih_peds/manifest.csv   --cache data/processed/nih_peds/x256.npz   --out outputs/nih_feats/resnet18_in_peds.npz
  python scripts/extract_nih_feats.py --manifest data/processed/nih_adults/manifest.csv --cache data/processed/nih_adults/x256.npz --out outputs/nih_feats/resnet18_in_adults.npz
Nếu --cache đã có thì dùng đúng ảnh trong cache (không dựng lại/ghi đè). Chạy được trên CPU (~3 phút / 5.000 ảnh). Không huấn luyện, không dùng nhãn. Đọc bởi `diagnose.py m1-nih-age --probe-feats ...`.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--images", type=Path, default=ROOT / "data/raw/nih/images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--signs", nargs="+", default=None, help="P1-X1: dựng (hoặc dùng lại) cache RIÊNG cho hợp các ảnh dương/âm của các dấu hiệu này (nên đặt --cache sang tệp mới, vd x256_x1.npz)")
    a = ap.parse_args()
    import torch
    import eval_nih
    from drr_pipeline import k1
    from drr_pipeline.cls_net import Net
    if a.signs:                              # X1: tập ảnh = hợp các dấu hiệu (nih_peds), cache riêng; dựng lại nếu danh sách ảnh khác
        from drr_pipeline import nih_eval as NE
        from drr_pipeline import xcheck
        names = [r["image"] for r in xcheck.x1_union_rows(NE.read_manifest(a.manifest), a.signs)]
        x = eval_nih.load_cached(a.images, names, a.cache)
    elif a.cache.exists():                   # dùng NGUYÊN cache có sẵn (danh sách ảnh của nó); không dựng lại, không ghi đè cache người khác đang dùng
        z = np.load(a.cache, allow_pickle=False)
        names, x = [str(n) for n in z["names"]], z["x"]
    else:
        with open(a.manifest, encoding="utf8", newline="") as f:
            names = [r["image"] for r in csv.DictReader(f)]
        x = eval_nih.load_cached(a.images, names, a.cache)
    net = Net(torch.device("cuda" if torch.cuda.is_available() else "cpu"), pretrained=True)
    F = k1.features(net, x)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, F=F.astype(np.float32), names=np.array(names))
    print(f"{len(names)} ảnh -> {a.out} {F.shape}")


if __name__ == "__main__":
    main()
