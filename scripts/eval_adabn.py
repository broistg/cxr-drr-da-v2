"""AdaBN THĂM DÒ trên checkpoint M1 của T1 (không huấn luyện lại; docs/specs/P1-M1b mục 0). KHÔNG phải kết luận M4.

  python scripts/eval_adabn.py --sign consolidation --all --out-root outputs/p1_t1 --out-dir outputs/p1_t1_adabn_diag
  python scripts/eval_adabn.py --summarize-only --out-dir outputs/p1_t1_adabn_diag

Với mỗi run a0 thật (N tất cả, có best.pt) và mỗi fold đích k của crossfit.csv: nạp best.pt, chấm ảnh fold k bằng M1 (không thích nghi) và bằng AdaBN
(`Net.adapt_bn` trên pool không nhãn = ảnh của 4 fold đích còn lại, mọi vai trò, tối đa 3.000 ảnh, seed 4242). Ảnh được chấm không bao giờ nằm trong pool.
Ghi `<out-dir>/<run>_adabn.csv` (image_id, role, label, fold, score_m1, score_ada) và `_summary_adabn.md` (Δ ghép cặp theo ảnh/run/fold nguồn).
Cần torch và ảnh VinDr-PCXR (DUA: chỉ chạy trên máy của người đã ký). Điểm M1 tính lại cùng đường mã; so với predictions_test.csv của T1 để kiểm nhất quán.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import m1_diag as D  # noqa: E402
from drr_pipeline import nih_eval as NE  # noqa: E402
from drr_pipeline import p1_summary as S  # noqa: E402


def summarize(out_dir: Path, n_boot: int):
    runs = []
    for p in sorted(out_dir.glob("*_adabn.csv")):
        rows = list(csv.DictReader(open(p, encoding="utf8")))
        rows.sort(key=lambda r: r["image_id"])
        meta = D.load_json(p.with_name(p.name.replace("_adabn.csv", "_adabn.json")))
        runs.append({"run": meta["run"], "fold": meta["fold"], "seed": meta["seed"], "y": np.array([int(r["label"]) for r in rows]),
                     "s_m1": np.array([float(r["score_m1"]) for r in rows]), "s_ada": np.array([float(r["score_ada"]) for r in rows])})
    if not runs:
        sys.exit(f"không có *_adabn.csv trong {out_dir}")
    md = D.adabn_markdown(D.adabn_pair_summary(runs, n_boot=n_boot))
    (out_dir / "_summary_adabn.md").write_text(md, encoding="utf8")
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--out-root", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--match", default="", help="(tùy chọn) chuỗi con của tên run; N tất cả chọn theo args, không theo tên")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/p1_t1_adabn_diag"))
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--crossfit", type=Path, default=ROOT / "data/processed/vindr_pcxr/crossfit.csv")
    ap.add_argument("--annotations-train", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_train.csv")
    ap.add_argument("--annotations-test", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_test.csv")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.summarize_only:
        return summarize(a.out_dir, a.n_boot)

    import torch
    from drr_pipeline import cxr_prep as P
    from drr_pipeline import sign_labels as SL
    from drr_pipeline import signs as SG
    from drr_pipeline import target_crossfit as TC
    from drr_pipeline import target_data as TD
    from drr_pipeline.cls_net import Net

    runs = list(a.runs)
    if a.all:
        for r in NE.discover_runs(a.out_root, a.sign, a.match):
            args = D.load_json(a.out_root / r / "metrics.json").get("args", {})
            if args.get("arm") == "a0" and not args.get("shuffle_labels") and not args.get("max_train_cases") and r not in runs:
                runs.append(r)
    if not runs:
        sys.exit("không có run nào: dùng --runs hoặc --all (cần run a0 thật, N = tất cả, có best.pt)")
    print(f"{len(runs)} run:", ", ".join(runs))

    by_image = {}
    for p in (a.annotations_train, a.annotations_test):
        by_image.update(SL.classes_by_image(p))
    classes = SG.load_sign(a.sign)["target"]["box_classes"]
    rows = TD.read_manifest(a.vindr_dir)
    fold_of = TC.read_folds(a.crossfit)
    folds = sorted(set(fold_of.values()))
    cache = {}                                    # image_id -> mảng uint8 (nạp một lần cho mọi fold và run)

    def imgs(rs, roles):
        need = [r for r in rs if r["role"] in roles]
        for r in need:
            if r["image_id"] not in cache:
                cache[r["image_id"]] = TD.load_png(a.vindr_dir, r)
        return need, np.stack([cache[r["image_id"]] for r in need])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net(dev, pretrained=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        out_csv = a.out_dir / f"{run}_adabn.csv"
        if out_csv.exists() and not a.force:
            print(f"bỏ qua {run} (đã có)")
            continue
        meta = D.load_json(a.out_root / run / "metrics.json")
        ra = meta["args"]
        state = torch.load(a.out_root / run / "best.pt", map_location="cpu")
        out = []
        for k in folds:
            cf = TC.split_for_fold(rows, fold_of, by_image, classes, k, seed=int(ra.get("seed", 0)))
            ev, xe = imgs(cf["eval"], TD.MAIN)
            _, xp = imgs(cf["pool"], TD.ALL_ROLES)
            assert not ({r["image_id"] for r in ev} & {r["image_id"] for r in cf["pool"]}), "ảnh chấm nằm trong pool"
            s0, s1 = D.adabn_scores(net, xe, xp, state)
            out += [(r["image_id"], r["role"], int(r["role"] == P.POSITIVE), k, float(u), float(v)) for r, u, v in zip(ev, s0, s1)]
            print(f"{run} fold đích {k}: chấm {len(ev)}, pool {len(xp)}")
        with open(out_csv, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(["image_id", "role", "label", "fold", "score_m1", "score_ada"])
            w.writerows(out)
        out_csv.with_name(out_csv.name.replace("_adabn.csv", "_adabn.json")).write_text(
            __import__("json").dumps({"run": run, "fold": int(ra.get("val_fold", 0)), "seed": int(ra.get("seed", 0))}), encoding="utf8")
        # kiểm nhất quán với T1 (chỉ cảnh báo)
        t1 = {r["image_id"]: float(r["score"]) for r in csv.DictReader(open(a.out_root / run / "predictions_test.csv", encoding="utf8"))}
        d = [abs(t1[i] - s) for i, _, _, _, s, _ in out if i in t1]
        print(f"{run}: sai khác tối đa với predictions_test.csv của T1 = {max(d) if d else float('nan'):.4f} trên {len(d)} ảnh")
    summarize(a.out_dir, a.n_boot)


if __name__ == "__main__":
    main()
