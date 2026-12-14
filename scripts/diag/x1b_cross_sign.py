"""P1-X1b: đặc hiệu giữa các dấu hiệu (spec docs/specs/P1-X1-controls.md mục 3). Mô hình tràn dịch (T3) và mô hình đông đặc (T1, N = tất cả) cùng chấm TOÀN BỘ ảnh NIH nhi;
nhóm A-only (dương tràn dịch, không dương đông đặc), B-only (ngược lại), normal (chỉ "No Finding").

  python scripts/diagnose.py x1b --a-root outputs/p1_t3 --b-root outputs/p1_t1          # GPU nếu có (chấm 24 run x ~4.000 ảnh); ghi điểm rồi phân tích
  python scripts/diagnose.py x1b --a-root outputs/p1_t3 --b-root outputs/p1_t1 --analyze-only   # dùng điểm đã ghi (không cần torch)
A = pleural_effusion, B = consolidation. Điểm ghi ở <out>/x1b_scores_<sign>.csv (cột image + một cột mỗi run). Đặc hiệu = AUROC trọng số tư thế (A-only so với B-only) của mô hình A > 0,5 và
của mô hình B < 0,5 (mô hình B cho điểm cao ở B-only). Ảnh NIH không phát hành lại ở đây (không in ảnh).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drr_pipeline import nih_eval as N  # noqa: E402
from drr_pipeline import p1_summary as S  # noqa: E402
from drr_pipeline import xcheck as X  # noqa: E402

SIGN_A, SIGN_B = "pleural_effusion", "consolidation"


def registered_runs(sign, out_root, seeds):
    """12 run M1 đã đăng ký (N = tất cả, không null, seed 0-2); T1 còn seed 3-4 chạy thêm: không dùng cho luật X1."""
    return [r for r in S.discover(out_root, sign) if not r["null"] and r["n"] == "all" and r["seed"] in seeds]


def score_sign(sign, out_root, rows, x, dev, seeds=(0, 1, 2)):
    import torch
    from drr_pipeline.cls_net import Net
    runs = registered_runs(sign, out_root, seeds)
    if not runs:
        sys.exit(f"không có run M1 (N = tất cả, không null) của {sign} trong {out_root}")
    cols = {}
    for r in runs:
        net = Net(dev, pretrained=False)
        net.model.load_state_dict(torch.load(Path(r["dir"]) / "best.pt", map_location="cpu"))
        cols[r["run"]] = net.predict(x)
        print(f"  chấm {r['run']}", flush=True)
    return cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-root", type=Path, default=Path("outputs/p1_t3"), help="run M1 tràn dịch")
    ap.add_argument("--b-root", type=Path, default=Path("outputs/p1_t1"), help="run M1 đông đặc (N = tất cả)")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/processed/nih_peds/manifest.csv")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/processed/nih_peds/x256_x1.npz", help="cache RIÊNG của X1 (cache x256.npz dùng chung bị eval_nih ghi đè theo dấu hiệu)")
    ap.add_argument("--images", type=Path, default=ROOT / "data/raw/nih/images")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seed của run M1 đã đăng ký (mặc định 0 1 2)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("outputs/x1"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    allrows = N.read_manifest(a.manifest)
    rows = X.x1_union_rows(allrows, (SIGN_A, SIGN_B))
    names = [r["image"] for r in rows]
    files = {SIGN_A: a.out / f"x1b_scores_{SIGN_A}.csv", SIGN_B: a.out / f"x1b_scores_{SIGN_B}.csv"}
    if not a.analyze_only:
        import torch
        import eval_nih
        x = eval_nih.load_cached(a.images, names, a.cache)               # dựng cache riêng nếu chưa có hoặc danh sách ảnh khác
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for sign, root in ((SIGN_A, a.a_root), (SIGN_B, a.b_root)):
            cols = score_sign(sign, root, rows, x, dev, a.seeds)
            with open(files[sign], "w", newline="", encoding="utf8") as f:
                w = csv.writer(f); w.writerow(["image", *cols])
                for i, n in enumerate(names):
                    w.writerow([n, *(f"{cols[c][i]:.6f}" for c in cols)])
    scores = {}
    a_root_of = {SIGN_A: a.a_root, SIGN_B: a.b_root}
    for sign in (SIGN_A, SIGN_B):
        with open(files[sign], encoding="utf8", newline="") as f:
            d = list(csv.DictReader(f))
        keep = {r["run"] for r in registered_runs(sign, a_root_of[sign], a.seeds)}
        cols_used = [k for k in d[0] if k != "image" and (not keep or k in keep)]
        print(f"{sign}: dùng {len(cols_used)} run (đăng ký: seed {a.seeds})")
        by = {r["image"]: [float(r[k]) for k in cols_used] for r in d}
        if not all(n in by for n in names):
            sys.exit(f"{files[sign]} không khớp tập ảnh hiện tại: chạy lại không có --analyze-only")
        scores[sign] = np.mean([X.logit(by[n]) for n in names], axis=1)        # TB logit qua các run
    mat = X.specificity_matrix(rows, scores, SIGN_A, SIGN_B, a.n_boot, a.seed)
    ver = X.verdict_x1b(mat, SIGN_A, SIGN_B)
    L = ["# P1-X1b: đặc hiệu giữa tràn dịch và đông đặc (NIH nhi; sau khi thấy số T1/T3)", "",
         f"A-only (dương tràn dịch, không dương đông đặc): {mat['n']['A_only']} ảnh / {mat['patients']['A_only']} bệnh nhân; B-only (đông đặc, không tràn dịch): {mat['n']['B_only']} / {mat['patients']['B_only']}; "
         f"normal: {mat['n']['normal']} / {mat['patients']['normal']}. AUROC trọng số tư thế, CI 95% bootstrap theo bệnh nhân ({a.n_boot} lần).", "",
         "| mô hình | A-only so với B-only [CI] (đặc hiệu) | A-only so với normal | B-only so với normal |", "|---|---|---|---|"]
    f3 = lambda v: f"{v['auroc']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"        # noqa: E731
    for m, r in mat["models"].items():
        L.append(f"| {m} | {f3(r['A_only_vs_B_only'])} | {f3(r['A_only_vs_normal'])} | {f3(r['B_only_vs_normal'])} |")
    L += ["", f"**Theo luật đăng ký (spec X1 mục 3): {ver['label']}.**"] + [f"- {'ĐẠT' if v else 'chưa đạt'}: {k}" for k, v in ver["conditions"].items()]
    L += ["", "Giới hạn: nhãn NIH do máy rút từ báo cáo; hai dấu hiệu hay đi cùng nhau (đã loại ca dương cả hai khỏi A-only/B-only); số bệnh nhân mỗi nhóm nhỏ."]
    md = "\n".join(L) + "\n"
    (a.out / "x1b_cross_sign.md").write_text(md, encoding="utf8")
    (a.out / "x1b_cross_sign.json").write_text(json.dumps({"matrix": mat, "verdict": ver}, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
