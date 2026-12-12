"""P1-T6 / P1-R1: chọn ảnh NIH ChestX-ray14 NGƯỜI LỚN (tuổi >= --min-age); ghi manifest cùng định dạng NIH nhi.

  python scripts/prep_nih_adults.py --csv data/raw/nih/Data_Entry_2017.csv                 # T6: mẫu chấm M1, cân theo tầng tuổi -> data/processed/nih_adults
  python scripts/prep_nih_adults.py --csv data/raw/nih/Data_Entry_2017.csv --mode r1       # R1: nguồn huấn luyện, 1 ảnh/bn, 4 fold -> data/processed/nih_r1
Ghi <out>/: manifest.csv, download_list.txt, report.md (không ghi đè nếu đã có, trừ --overwrite). Chỉ dấu hiệu đông đặc.

Cả hai chế độ LOẠI mọi bệnh nhân có bất kỳ ảnh nào lúc < 18 tuổi (1.600 bệnh nhân; 161 người có ảnh cả hai phía 18 tuổi), để tập người lớn và NIH nhi không chung
bệnh nhân: R1 theo spec mục 2; T6 theo sửa đổi 2 (kỹ thuật, trước khi chấm: bootstrap của T6 lấy mẫu hai nhóm ĐỘC LẬP nên hai nhóm không được chung bệnh nhân).
Một bệnh nhân là DƯƠNG nếu có ít nhất một ảnh Consolidation; bệnh nhân dương không bao giờ được lấy làm âm (kể cả ảnh No Finding ở lần khám khác).

R1 (spec P1-R1 mục 2): mọi bệnh nhân dương + 3x số đó bệnh nhân âm ngẫu nhiên (seed 0), 1 ảnh/bệnh nhân (dương: một ảnh có nhãn đông đặc), 4 fold theo bệnh nhân
phân tầng theo nhãn (cột fold 0-3). Tải ảnh: python scripts/fetch_nih_hf.py --manifest <out>/manifest.csv.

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


def peds_patients(rows, max_age=18):
    """Bệnh nhân có ít nhất một ảnh lúc tuổi < max_age (dùng để loại khỏi tập người lớn)."""
    return {r["patient_id"] for r in rows if r["age"] < max_age}


def sample_adults(rows, min_age=18, pos_per_bin=100, neg_per_pos=3, max_images=3, seed=0, exclude=()):
    """T6: chọn ảnh theo tầng tuổi. Trả danh sách dòng (cùng khóa như prep_nih_peds.load). ``exclude`` = bệnh nhân bị loại trước khi lấy mẫu."""
    rng = random.Random(seed)
    exclude = set(exclude)
    rows = [r for r in rows if r["patient_id"] not in exclude]
    all_pos = {r["patient_id"] for r in rows if P.sign_group(r["labels"], "Consolidation") == "positive"}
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
        npool = sorted(set(neg) - all_pos)               # bệnh nhân dương (ở bất kỳ tầng/lần khám nào) không làm âm
        rng.shuffle(npool)
        npool = npool[:neg_per_pos * max(len(pp), 1)]
        for pid, src in [(p, pos) for p in pp] + [(p, neg) for p in npool]:
            imgs = sorted(src[pid], key=lambda r: r["image"])
            rng.shuffle(imgs)
            chosen += imgs[:max_images]
    return chosen


def sample_r1(rows, min_age=18, neg_per_pos=3, seed=0, k=4, exclude=()):
    """R1: mọi bệnh nhân dương (>= min_age, không thuộc ``exclude``), neg_per_pos x số đó bệnh nhân âm; 1 ảnh/bệnh nhân; fold 0..k-1 phân tầng theo nhãn.
    Trả danh sách dòng có thêm khoá 'fold'."""
    rng = random.Random(seed)
    exclude = set(exclude)
    ad = [r for r in rows if r["age"] >= min_age and r["patient_id"] not in exclude]
    pos, neg = defaultdict(list), defaultdict(list)
    for r in ad:
        g = P.sign_group(r["labels"], "Consolidation")
        if g == "positive":
            pos[r["patient_id"]].append(r)
        elif g == "negative":
            neg[r["patient_id"]].append(r)
    pp = sorted(pos)
    npool = sorted(set(neg) - set(pp))
    rng.shuffle(npool)
    nn = npool[:neg_per_pos * len(pp)]
    out = []
    for label, pids, src in (("positive", pp, pos), ("negative", sorted(nn), neg)):
        order = list(pids)
        rng.shuffle(order)
        for i, pid in enumerate(order):
            imgs = sorted(src[pid], key=lambda r: r["image"])
            out.append({**rng.choice(imgs), "fold": i % k})
    return sorted(out, key=lambda r: r["image"])


def r1_manifest(rows):
    return [{**r, **{s: P.sign_group(r["labels"], n) for s, n in P.SIGNS.items()}} for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--mode", choices=["t6", "r1"], default="t6")
    ap.add_argument("--keep-peds-patients", action="store_true", help="KHÔNG loại bệnh nhân có ảnh < 18 tuổi (chỉ để so với bản cũ; mặc định loại)")
    ap.add_argument("--min-age", type=int, default=18)
    ap.add_argument("--pos-per-bin", type=int, default=100)
    ap.add_argument("--neg-per-pos", type=int, default=3)
    ap.add_argument("--max-images", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="mặc định data/processed/nih_adults (t6) hoặc data/processed/nih_r1 (r1)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    a.out = a.out or Path("data/processed/nih_adults" if a.mode == "t6" else "data/processed/nih_r1")
    if (a.out / "manifest.csv").exists() and not a.overwrite:
        sys.exit(f"{a.out}/manifest.csv đã có; dùng --overwrite (mẫu phải cố định sau khi đã chấm/huấn luyện).")
    allrows = P.load(a.csv)
    excl = set() if a.keep_peds_patients else peds_patients(allrows)
    if a.mode == "r1":
        return write_r1(a, sample_r1(allrows, a.min_age, a.neg_per_pos, a.seed, 4, excl), len(excl))
    rows = sample_adults(allrows, a.min_age, a.pos_per_bin, a.neg_per_pos, a.max_images, a.seed, excl)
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
    L += ["", "Tư thế: " + ", ".join(f"{v} {c}" for v, c in sorted(Counter(m['view'] for m in man).items())),
          f"Đã loại {len(excl)} bệnh nhân có ảnh lúc < 18 tuổi (không chung bệnh nhân với NIH nhi)."]
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


def write_r1(a, rows, n_excl):
    import csv
    man = r1_manifest(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    cols = ["image", "patient_id", "age", "sex", "view", "labels", *P.SIGNS, "fold"]
    with open(a.out / "manifest.csv", "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(man)
    (a.out / "download_list.txt").write_text("\n".join(m["image"] for m in man) + "\n", encoding="utf8")
    L = [f"# NIH người lớn cho R1 (tuổi >= {a.min_age}, nguồn huấn luyện): {len(man)} ảnh = {len(man)} bệnh nhân (1 ảnh/bn), seed {a.seed}, "
         f"{a.neg_per_pos}x bn âm; đã loại {n_excl} bn có ảnh < 18 tuổi", "",
         "| fold | dương (bn) | dương PA | âm (bn) | âm PA |", "|---|---|---|---|---|"]
    for f_ in list(range(4)) + ["all"]:
        sub = [m for m in man if f_ == "all" or m["fold"] == f_]
        p = [m for m in sub if m["consolidation"] == "positive"]; n = [m for m in sub if m["consolidation"] == "negative"]
        L.append(f"| {f_} | {len(p)} | {sum(m['view'] == 'PA' for m in p)} | {len(n)} | {sum(m['view'] == 'PA' for m in n)} |")
    p = [m for m in man if m["consolidation"] == "positive"]; n = [m for m in man if m["consolidation"] == "negative"]
    ap_ = lambda s: sum(m["view"] == "AP" for m in s) / max(1, len(s))     # noqa: E731
    L += ["", f"Tỉ lệ AP: dương {ap_(p):.2f}, âm {ap_(n):.2f} (lệch tư thế = đường tắt tiềm năng ở nguồn; xem train_real_src.py: AUROC giữ ra chỉ PA và mốc metadata).",
          f"Ảnh dương chỉ mang nhãn Consolidation (không nhãn khác): {sum(m['labels'] == 'Consolidation' for m in p)}/{len(p)}.",
          f"Kiểm: số bn trùng giữa các fold = {len(man) - len({m['patient_id'] for m in man})} (phải 0, vì 1 ảnh/bn)."]
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
