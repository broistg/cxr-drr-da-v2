"""P1-T6: chọn ảnh NIH ChestX-ray14 NGƯỜI LỚN (tuổi >= --min-age) để chấm M1, cân theo tầng tuổi; ghi manifest cùng định dạng NIH nhi.

  python scripts/prep_nih_adults.py --csv <...>/Data_Entry_2017.csv
Ghi data/processed/nih_adults/: manifest.csv, download_list.txt, report.md (không ghi đè nếu đã có, trừ --overwrite). Chỉ dấu hiệu đông đặc.

M1 không dùng nhãn NIH nên không cần chia fold huấn luyện; tập được lấy mẫu để tải ít (NIH có ~110k ảnh): với mỗi tầng tuổi (age_gap.AGE_BINS, từ 18 tuổi)
lấy tối đa --pos-per-bin bệnh nhân có ảnh đông đặc (dương) và --neg-per-pos lần số đó bệnh nhân có ảnh "No Finding" (âm), mỗi bệnh nhân tối đa
--max-images ảnh (ngẫu nhiên, seed cố định). Nhãn như NIH nhi: dương = có nhãn Consolidation; âm = chỉ "No Finding"; ảnh nhãn bệnh khác bị bỏ.
Cột fold (theo bệnh nhân, chỉ để dùng sau này) giống prep_nih_peds. Tải ảnh: `python scripts/fetch_nih_images.py --manifest data/processed/nih_adults/manifest.csv --all`.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_nih_peds as P  # noqa: E402
from drr_pipeline import age_gap as G  # noqa: E402


def sample_adults(rows, min_age=18, pos_per_bin=100, neg_per_pos=3, max_images=3, seed=0):
    """Chọn ảnh theo tầng tuổi. Trả danh sách dòng (cùng khóa như prep_nih_peds.load)."""
    rng = random.Random(seed)
    chosen = []
    for name, lo, hi in G.AGE_BINS:
        if hi <= min_age:
            continue
        lo = max(lo, min_age)
        inbin = [r for r in rows if lo <= r["age"] < hi]
        pos, neg = defaultdict(list), defaultdict(list)
        for r in inbin:
            g = P.sign_group(r["labels"], "Consolidation")
            if g == "positive":
                pos[r["patient_id"]].append(r)
            elif g == "negative":
                neg[r["patient_id"]].append(r)
        pp = sorted(pos)
        rng.shuffle(pp)
        pp = pp[:pos_per_bin]
        npool = sorted(set(neg) - set(pp))
        rng.shuffle(npool)
        npool = npool[:neg_per_pos * max(len(pp), 1)]
        for pid, src in [(p, pos) for p in pp] + [(p, neg) for p in npool]:
            imgs = sorted(src[pid], key=lambda r: r["image"])
            rng.shuffle(imgs)
            chosen += imgs[:max_images]
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--min-age", type=int, default=18)
    ap.add_argument("--pos-per-bin", type=int, default=100)
    ap.add_argument("--neg-per-pos", type=int, default=3)
    ap.add_argument("--max-images", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/processed/nih_adults"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (a.out / "manifest.csv").exists() and not a.overwrite:
        sys.exit(f"{a.out}/manifest.csv đã có; dùng --overwrite (mẫu phải cố định sau khi đã chấm).")
    rows = sample_adults(P.load(a.csv), a.min_age, a.pos_per_bin, a.neg_per_pos, a.max_images, a.seed)
    man, folds = P.make_manifest(rows, 5, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    import csv
    cols = ["image", "patient_id", "age", "sex", "view", "labels", *P.SIGNS, "fold"]
    with open(a.out / "manifest.csv", "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(man)
    (a.out / "download_list.txt").write_text("\n".join(m["image"] for m in man) + "\n", encoding="utf8")
    L = [f"# NIH người lớn (tuổi >= {a.min_age}): {len(man)} ảnh, {len({m['patient_id'] for m in man})} bệnh nhân; seed {a.seed}, "
         f"<= {a.pos_per_bin} bn dương/tầng, {a.neg_per_pos}x bn âm, <= {a.max_images} ảnh/bn", "",
         "| tầng tuổi | dương (ảnh / bn) | dương PA (bn) | âm (ảnh / bn) |", "|---|---|---|---|"]
    for name, lo, hi in G.AGE_BINS:
        sub = [m for m in man if lo <= m["age"] < hi]
        p = [m for m in sub if m["consolidation"] == "positive"]
        n = [m for m in sub if m["consolidation"] == "negative"]
        if sub:
            L.append(f"| {name} | {len(p)} / {len({m['patient_id'] for m in p})} | {len({m['patient_id'] for m in p if m['view'] == 'PA'})} | {len(n)} / {len({m['patient_id'] for m in n})} |")
    L += ["", "Tư thế: " + ", ".join(f"{v} {c}" for v, c in sorted(Counter(m['view'] for m in man).items()))]
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
