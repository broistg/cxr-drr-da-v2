"""P1-X1a: đối chứng cho kết quả NIH nhi của M1 (spec docs/specs/P1-X1-controls.md mục 2). SAU KHI thấy số T1/T3; luật đọc đăng ký trước khi chạy.

  python scripts/diagnose.py x1a --sign pleural_effusion --out-root outputs/p1_t3 --nih-dir outputs/nih/pleural_effusion
  python scripts/diagnose.py x1a --sign consolidation    --out-root outputs/p1_t1 --nih-dir outputs/nih/consolidation

Cần: điểm NIH của 12 run M1 (N = tất cả, không null) do eval_nih.py ghi; manifest NIH nhi; (tuỳ chọn) đặc trưng ImageNet `outputs/nih_feats/resnet18_in_peds_x1.npz`
(dựng bằng extract_nih_feats.py --signs pleural_effusion consolidation, xem dưới; không có thì bỏ probe). Không cần GPU, không cần VinDr. Ghi <out>/x1a_<sign>.md và .json.
Cột: M1 (TB logit 12 run), META (tuổi, tuổi², giới, AP; cross-fit theo fold bệnh nhân), STACK (META + M1), STACK_perm (META + M1 hoán vị: Δ phải ~ 0), PROBE (ImageNet đóng băng + logistic,
CÓ nhãn NIH ngoài-fold), PROBE+META. AUROC trọng số tư thế, CI bootstrap theo bệnh nhân.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import nih_eval as N  # noqa: E402
from drr_pipeline import p1_summary as S  # noqa: E402
from drr_pipeline import xcheck as X  # noqa: E402


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def render(res: dict) -> str:
    L = [f"# P1-X1a: đối chứng NIH nhi, dấu hiệu {res['sign']} (sau khi thấy số T1/T3)", "",
         f"{res['n_images']} ảnh ({res['n_pos_images']} dương); bệnh nhân dương: tất cả {res['pos_patients']['all']}, PA {res['pos_patients']['PA']}, AP {res['pos_patients']['AP']}. "
         f"AUROC trọng số tư thế; CI 95% bootstrap theo bệnh nhân ({res['n_boot']} lần); {res.get('n_runs', '?')} run M1 trung bình logit.", "",
         "| cột | AUROC [CI95] |", "|---|---|"]
    for k, v in res["auroc"].items():
        lo, hi = res["ci"][k]
        L.append(f"| {k} | {f3(v)} [{f3(lo)}, {f3(hi)}] |")
    L += ["", "| Δ | giá trị [CI95] |", "|---|---|"]
    for k, d in res["delta"].items():
        L.append(f"| {k} | {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] |")
    v = res["verdict"]
    L += ["", f"**Theo luật đăng ký (spec X1 mục 2): {v['label']}.**"]
    if v.get("probe"):
        L.append(f"Mốc probe (mô tả): {v['probe']}. Probe dùng nhãn NIH ngoài-fold; M1 không dùng nhãn NIH nào.")
    L += [f"- {f}" for f in v["flags"]]
    if res.get("single_run_mean") is not None:
        L.append(f"Mô tả: AUROC trọng số tư thế TB của từng run M1 (không gộp) = {f3(res['single_run_mean'])} (gộp các run ở bảng trên cao hơn do trung bình hoá).")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", required=True, choices=["pleural_effusion", "consolidation"])
    ap.add_argument("--out-root", type=Path, required=True, help="thư mục huấn luyện (outputs/p1_t3 hoặc outputs/p1_t1)")
    ap.add_argument("--nih-dir", type=Path, required=True, help="thư mục <run>_predictions.csv của eval_nih (outputs/nih/<sign>)")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/processed/nih_peds/manifest.csv")
    ap.add_argument("--feats", type=Path, default=ROOT / "outputs/nih_feats/resnet18_in_peds_x1.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seed của 12 run M1 đã đăng ký (T1 còn seed 3-4 chạy thêm: KHÔNG dùng cho luật X1)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("outputs/x1"))
    a = ap.parse_args()
    runs = [r for r in S.discover(a.out_root, a.sign) if not r["null"] and r["n"] == "all" and r["seed"] in a.seeds and (a.nih_dir / f"{r['run']}_predictions.csv").exists()]
    if not runs:
        sys.exit(f"không có run M1 (N = tất cả, không null) đã chấm NIH trong {a.nih_dir}: chạy eval_nih.py --all trước")
    ref, lg, per = None, [], []
    for r in runs:
        ids, y, s, v, p = S.load_nih(r, a.nih_dir)
        if ref is None:
            ref = (ids, y, v, p)
        elif not np.array_equal(ids, ref[0]):
            sys.exit(f"run {r['run']} không cùng tập ảnh NIH với các run khác")
        lg.append(X.logit(s))
        per.append(X.pose_auroc(y, s, v))
    ids = ref[0]
    rows_all = {r["image"]: r for r in N.select(N.read_manifest(a.manifest), a.sign, 18.0)}
    rows = [rows_all[i] for i in ids]
    feats = None
    if a.feats.exists():
        z = np.load(a.feats, allow_pickle=False)
        pos = {str(n): i for i, n in enumerate(z["names"])}
        miss = [i for i in ids if i not in pos]
        if miss:
            print(f"CẢNH BÁO: {len(miss)}/{len(ids)} ảnh (vd {miss[:3]}) không có trong {a.feats} (tệp đặc trưng dựng từ cache khác): BỎ probe ImageNet. "
                  "Dựng lại bằng đúng cache đang dùng: python scripts/extract_nih_feats.py --manifest data/processed/nih_peds/manifest.csv --signs pleural_effusion consolidation --cache data/processed/nih_peds/x256_x1.npz --out outputs/nih_feats/resnet18_in_peds_x1.npz")
        else:
            feats = z["F"][[pos[i] for i in ids]]
    else:
        print(f"CẢNH BÁO: không có {a.feats}: bỏ probe ImageNet (chạy extract_nih_feats.py)")
    res = X.controls_x1a(rows, a.sign, np.mean(lg, 0), feats, a.n_boot, a.seed)
    res.update({"n_runs": len(runs), "single_run_mean": float(np.mean(per))})
    a.out.mkdir(parents=True, exist_ok=True)
    md = render(res)
    (a.out / f"x1a_{a.sign}.md").write_text(md, encoding="utf8")
    (a.out / f"x1a_{a.sign}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
