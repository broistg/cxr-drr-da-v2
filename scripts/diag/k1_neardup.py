"""P1-K1 mục 2: kiểm ảnh gần trùng giữa các fold đích VinDr-PCXR (thay cho patient_id còn thiếu). CPU, không cần torch.

  python scripts/diagnose.py k1-neardup --out outputs/p1_k1/_neardup.md

Mỗi ảnh trong crossfit.csv thu nhỏ 32 x 32 (từ PNG đã tiền xử lý), chuẩn hoá z; tương quan Pearson giữa mỗi ảnh DƯƠNG (đông đặc) và mọi ảnh của các fold
KHÁC. Cặp r > 0,98 (ngưỡng đăng ký trong spec) = gần trùng. Ghi số ảnh dương có cặp gần trùng ở fold khác; > 5 % thì mọi kết luận "vượt đường tắt" của K1
phải kèm cảnh báo rò rỉ. Không loại ảnh nào. Kèm phân bố r lớn nhất (mô tả) và danh sách cặp để xem mắt.
Cần manifest.csv, crossfit.csv và PNG VinDr-PCXR (DUA: chạy trên máy đã ký).

Giới hạn đã đo (2026-12-12): ngưỡng r > 0,98 trên ảnh 32 x 32 chỉ bắt bản sao gần như y hệt; dịch ảnh 8 px (3 %) đã làm r còn ~0,87, nên nó KHÔNG bắt
ảnh tái khám của cùng bệnh nhân. Vì vậy thêm `--feature-check` (mô tả, SAU luật đăng ký, không đổi kết luận): cosine đặc trưng ResNet-18 ImageNet (bất biến
hơn với dịch chuyển), so phân bố của ảnh dương với mức nền của ảnh âm ngẫu nhiên, và ghi bảng ghép 16 cặp giống nhất để xem mắt (cần torch, ~3 phút CPU).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import k1  # noqa: E402
from drr_pipeline import sign_labels as SL  # noqa: E402
from drr_pipeline import signs as SG  # noqa: E402
from drr_pipeline import target_crossfit as TC  # noqa: E402
from drr_pipeline import target_data as TD  # noqa: E402


def thumbs(vdir: Path, rows, size: int = 32) -> np.ndarray:
    from PIL import Image
    out = np.zeros((len(rows), size * size), np.float32)
    for i, r in enumerate(rows):
        im = Image.open(vdir / r["split"] / f"{r['image_id']}.png").convert("L").resize((size, size), Image.BILINEAR)
        out[i] = np.asarray(im, np.float32).ravel()
    return out


def feature_check(a, rows, roles, fold, ids) -> str:
    """Mô tả: cosine đặc trưng ImageNet giữa mỗi ảnh dương và ảnh fold khác; mức nền = cùng thống kê cho 211 ảnh âm ngẫu nhiên (seed 0)."""
    import torch
    from PIL import Image
    from drr_pipeline.cls_net import Net
    x = np.stack([TD.load_png(a.vindr_dir, r) for r in rows])
    F = k1.features(Net(torch.device("cuda" if torch.cuda.is_available() else "cpu"), pretrained=True), x)
    Z = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    roles = np.asarray(roles)
    pos = np.where(roles == SL.POSITIVE)[0]
    neg = np.random.default_rng(0).choice(np.where(roles == SL.NEGATIVE)[0], len(pos), replace=False)

    def best(idx):
        S = Z[idx] @ Z.T
        S = np.where(fold[idx][:, None] != fold[None, :], S, -1.0)
        return S.max(1), S.argmax(1)
    bp, jp = best(pos)
    bn, _ = best(neg)
    q = lambda v: ", ".join(f"q{int(100 * t)} {np.quantile(v, t):.4f}" for t in (0.5, 0.9, 0.99, 1.0))   # noqa: E731
    order = np.argsort(-bp)[:16]
    tiles = Image.new("L", (4 * 340, 4 * 170), 255)
    for k, j in enumerate(order):
        for side, i in enumerate((pos[j], jp[j])):
            im = Image.fromarray(x[i]).resize((160, 160))
            tiles.paste(im, ((k % 4) * 340 + side * 170, (k // 4) * 170))
    sheet = a.out.with_name(a.out.stem + "_top16.png")
    tiles.save(sheet)
    by = {r["image_id"]: r for r in rows}
    L = ["", "## Kiểm mô tả bằng đặc trưng ImageNet (sau luật đăng ký; không đổi kết luận ở trên)", "",
         f"- Cosine lớn nhất với ảnh fold khác, ảnh dương: {q(bp)}.",
         f"- Mức nền (cùng thống kê cho {len(neg)} ảnh âm ngẫu nhiên): {q(bn)}.",
         f"- Bảng ghép 16 cặp giống nhất (trái: ảnh dương, phải: ảnh fold khác): `{sheet.name}`. Cần người xem mắt ghi lại có cặp nào là cùng một trẻ không.", "",
         "| cosine | ảnh dương (fold, tuổi tháng) | ảnh giống nhất (fold, tuổi tháng, vai trò) |", "|---|---|---|"]
    for j in order:
        i, m = pos[j], jp[j]
        L.append(f"| {bp[j]:.4f} | {ids[i][:12]} ({fold[i]}, {by[ids[i]].get('age_months', '')}) | {ids[m][:12]} ({fold[m]}, {by[ids[m]].get('age_months', '')}, {roles[m]}) |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--crossfit", type=Path, default=ROOT / "data/processed/vindr_pcxr/crossfit.csv")
    ap.add_argument("--annotations", type=Path, nargs="+", default=[ROOT / "data/raw/vindr-pcxr/annotations_train.csv", ROOT / "data/raw/vindr-pcxr/annotations_test.csv"])
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--thr", type=float, default=k1.NEARDUP_R)
    ap.add_argument("--out", type=Path, default=Path("outputs/p1_k1/_neardup.md"))
    ap.add_argument("--feature-check", action="store_true", help="thêm kiểm mô tả bằng cosine đặc trưng ImageNet + bảng ghép 16 cặp (cần torch)")
    a = ap.parse_args()
    folds = TC.read_folds(a.crossfit)
    rows = [r for r in TD.read_manifest(a.vindr_dir) if r["image_id"] in folds]
    by_image = {}
    for p in a.annotations:
        by_image.update(SL.classes_by_image(p))
    roles = SL.sign_roles([r["image_id"] for r in rows], by_image, SG.load_sign(a.sign)["target"]["box_classes"])
    is_pos = np.array([ro == SL.POSITIVE for ro in roles])
    fold = np.array([folds[r["image_id"]] for r in rows])
    print(f"{len(rows)} ảnh trong crossfit, {int(is_pos.sum())} dương; đọc ảnh thu nhỏ...")
    X = thumbs(a.vindr_dir, rows)
    res = k1.neardup(X, is_pos, fold, a.thr)
    ids = [r["image_id"] for r in rows]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pairs_csv = a.out.with_suffix(".csv")
    with open(pairs_csv, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["positive_image", "positive_fold", "match_image", "match_fold", "match_role", "r"])
        for i, j, r in res["pairs"]:
            w.writerow([ids[i], int(fold[i]), ids[j], int(fold[j]), roles[j], f"{r:.4f}"])
    md = k1.neardup_markdown(res, a.thr, pairs_csv.name)
    if a.feature_check:
        md += feature_check(a, rows, roles, fold, ids)
    a.out.write_text(md, encoding="utf8")
    print(md)
    print("đã ghi:", a.out, pairs_csv)


if __name__ == "__main__":
    main()
