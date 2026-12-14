"""P1-X1c: gộp kết quả che hộp qua các run (spec docs/specs/P1-X1-controls.md mục 4).

  # 1) che hộp từng run (GPU; VinDr-PCXR, DUA): 12 run M1 và 12 run null N = tất cả của T1 gốc
  python scripts/diagnose.py occlusion --out-root outputs/p1_t1 --runs <tên 12 run M1 + 12 run null>      # ghi <run>/occlusion_summary.json
  # 2) gộp (không cần torch)
  python scripts/diagnose.py x1c --out-root outputs/p1_t1
Tự tìm run bằng metrics.json (arm a0, sign consolidation, N = tất cả, target_fold all, select source_val); `--runs-list` in tên 24 run để dán vào bước 1.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import p1_summary as S  # noqa: E402
from drr_pipeline import xcheck as X  # noqa: E402


def pick(out_root: Path, seeds=(0, 1, 2)):
    runs = [r for r in S.discover(out_root, "consolidation") if r["n"] == "all" and r["seed"] in seeds]
    sel = []
    for r in runs:
        a = json.loads((r["dir"] / "metrics.json").read_text(encoding="utf8")).get("args", {})
        if str(a.get("target_fold")) == "all" and a.get("select") == "source_val":
            sel.append(r)
    return [r for r in sel if not r["null"]], [r for r in sel if r["null"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--runs-list", action="store_true", help="chỉ in tên các run để dán vào lệnh `diagnose.py occlusion --runs`")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seed của 12 run đã đăng ký (T1 còn seed 3-4 chạy thêm: không dùng cho luật X1)")
    ap.add_argument("--out", type=Path, default=Path("outputs/x1"))
    a = ap.parse_args()
    real, null = pick(a.out_root, tuple(a.seeds))
    if a.runs_list:
        print(" ".join(r["run"] for r in real + null))
        return
    load = lambda rs: [json.loads((r["dir"] / "occlusion_summary.json").read_text(encoding="utf8")) for r in rs if (r["dir"] / "occlusion_summary.json").exists()]   # noqa: E731
    R, Nl = load(real), load(null)
    if not R:
        sys.exit(f"chưa có occlusion_summary.json của run M1 trong {a.out_root} (chạy `diagnose.py occlusion --out-root ... --runs ...` trước)")
    res = X.occlusion_aggregate(R, Nl)
    r, n = res["real"], res["null"]
    L = ["# P1-X1c: che hộp tổn thương (VinDr-PCXR test, ảnh dương có hộp 'airspace'; sau khi thấy số T1)", "",
         f"{r['n_images']} ảnh dương có hộp; run M1 {r['n_runs']}, run null {n['n_runs']}. Chênh = tụt logit khi che hộp thật − tụt logit khi che hộp hoán đổi (cùng kích cỡ, lấy từ ảnh khác); "
         "CI 95% theo ảnh trong từng run.", "",
         "| nhóm | run thoả (chênh > 0 và CI dưới > 0) | chênh TB (SD giữa run) | chênh hộp thật − ngẫu nhiên TB | tụt AUROC khi che 35% dưới / trên |", "|---|---|---|---|---|"]
    for name, g in (("M1", r), ("null", n)):
        if g["n_runs"]:
            L.append(f"| {name} | {g['n_pass']}/{g['n_runs']} | {g['swap_diff_mean']:+.3f} ({g['swap_diff_sd']:.3f}) | {g['rand_diff_mean']:+.3f} | {g['bottom_drop_mean']:+.3f} / {g['top_drop_mean']:+.3f} |")
    L += ["", f"**Theo luật đăng ký (spec X1 mục 4): {res['label']}.**", "",
          "Giới hạn: chỉ tập test VinDr có hộp; che hộp đổi cả vùng quanh tổn thương và thay bằng xám trung vị (có thể tạo hình lạ); hộp một bác sĩ."]
    md = "\n".join(L) + "\n"
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "x1c_occlusion.md").write_text(md, encoding="utf8")
    (a.out / "x1c_occlusion.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    print(md)


if __name__ == "__main__":
    main()
