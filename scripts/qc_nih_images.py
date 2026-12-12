"""Kiểm chất lượng ảnh NIH ChestX-ray14 của một manifest và dựng cache 256 px (cùng tiền xử lý eval_nih.py). Spec R1 mục 6: "kiểm mắt 10 ảnh mỗi bộ".

  python scripts/qc_nih_images.py --manifest data/processed/nih_r1/manifest.csv
  python scripts/qc_nih_images.py --manifest data/processed/nih_adults/manifest.csv
Ghi <thư mục manifest>/x256.npz (nếu chưa có), qc.md, qc_sheet.png (12 dương + 12 âm ngẫu nhiên sau tiền xử lý, rồi tối đa 24 ảnh bị cờ).
Cờ (heuristic, chỉ để xem mắt; KHÔNG tự loại ảnh): thiếu tệp/không mở được; kích thước gốc khác 1024 x 1024 hoặc không phải xám 8 bit; ảnh gần như đồng màu (độ lệch
chuẩn < 20 trên thang 0-255 sau tiền xử lý); nghi ĐẢO MÀU (dải giữa, trung thất, tối hơn hai dải phổi: ngược với MONOCHROME2 bình thường).
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def inverted_score(x: np.ndarray) -> np.ndarray:
    """(N, H, W) uint8 -> TB dải giữa (40-60 % chiều rộng) − TB hai dải phổi (15-35 %, 65-85 %), vùng 25-70 % chiều cao. Âm = nghi đảo màu."""
    n, h, w = x.shape
    r0, r1 = int(0.25 * h), int(0.70 * h)
    band = lambda a, b: x[:, r0:r1, int(a * w):int(b * w)].reshape(n, -1).mean(1)   # noqa: E731
    return band(0.40, 0.60) - 0.5 * (band(0.15, 0.35) + band(0.65, 0.85))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--images", type=Path, default=ROOT / "data/raw/nih/images")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from PIL import Image
    import eval_nih
    with open(a.manifest, encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    names = [r["image"] for r in rows]
    missing, sizes, modes, unreadable = [], Counter(), Counter(), []
    for n in names:
        p = a.images / n
        if not p.exists():
            missing.append(n); continue
        try:
            with Image.open(p) as im:
                sizes[im.size] += 1; modes[im.mode] += 1
        except Exception:  # noqa: BLE001
            unreadable.append(n)
    if missing or unreadable:
        print(f"THIẾU {len(missing)} ảnh, không mở được {len(unreadable)} (vd {(missing + unreadable)[:3]}): chạy fetch_nih_hf.py trước")
        sys.exit(1)
    cache = a.cache or a.manifest.parent / "x256.npz"
    x = eval_nih.load_cached(a.images, names, cache)
    y = np.array([r[a.sign] == "positive" for r in rows])
    views = np.array([r["view"] for r in rows])
    sd = x.reshape(len(x), -1).std(1)
    inv = inverted_score(x)
    flat, susp = np.where(sd < 20)[0], np.where(inv < 0)[0]
    flagged = sorted(set(flat) | set(susp), key=lambda i: inv[i])
    rng = np.random.default_rng(a.seed)
    pick = list(rng.choice(np.where(y)[0], min(12, int(y.sum())), replace=False)) + list(rng.choice(np.where(~y)[0], min(12, int((~y).sum())), replace=False))
    tiles = pick + flagged[:24]
    cols = 8
    sheet = Image.new("L", (cols * 132, ((len(tiles) + cols - 1) // cols) * 132), 255)
    for k, i in enumerate(tiles):
        sheet.paste(Image.fromarray(x[i]).resize((128, 128)), ((k % cols) * 132, (k // cols) * 132))
    sheet.save(a.manifest.parent / "qc_sheet.png")
    std_bad = {s: c for s, c in sizes.items() if s != (1024, 1024)}
    L = [f"# Kiểm chất lượng ảnh NIH: {a.manifest}", "",
         f"- {len(names)} ảnh ({int(y.sum())} dương {a.sign}, {int((~y).sum())} âm); tư thế: " + ", ".join(f"{v} {c}" for v, c in Counter(views).items()) + ".",
         f"- Thiếu tệp 0, không mở được 0. Kích thước gốc: {dict(sizes.most_common(3))}; khác 1024 × 1024: {sum(std_bad.values())}. Chế độ màu: {dict(modes)}.",
         f"- Sau tiền xử lý (cắt phân vị 1-99, đệm vuông, 256 px): độ lệch chuẩn trung vị {np.median(sd):.1f}; gần như đồng màu (< 20): {len(flat)}.",
         f"- Nghi đảo màu (trung thất tối hơn phổi): {len(susp)} ({100 * len(susp) / len(names):.2f} %); dương {int(y[susp].sum())}, âm {int((~y[susp]).sum())}.",
         f"- Bảng ghép `qc_sheet.png`: hàng 1-3 = 12 dương + 12 âm ngẫu nhiên (seed {a.seed}); sau đó {min(24, len(flagged))} ảnh bị cờ (nghi đảo màu nặng nhất trước).",
         "", "Ảnh bị cờ (tối đa 40): " + ", ".join(f"{names[i]} ({'+' if y[i] else '-'}, {views[i]}, {inv[i]:.0f})" for i in flagged[:40]),
         "", "Cờ chỉ để xem mắt; không loại ảnh nào (mẫu đã cố định trước khi huấn luyện/chấm). Nếu xem mắt thấy ảnh hỏng thật, ghi vào spec như một sai lệch."]
    (a.manifest.parent / "qc.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
