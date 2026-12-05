"""Tổng hợp P1-M1b theo quy tắc đăng ký trước (docs/specs/P1-M1b-source-side-variants.md mục 5). Không cần torch.

  python scripts/summarize_p1_m1b.py                                        # M1 gốc ở outputs/p1_t1, biến thể ở outputs/p1_m1b
  python scripts/summarize_p1_m1b.py --nih-root outputs/nih --out outputs/p1_m1b/_summary_m1b.md

M1 gốc = run a0 N tất cả của T1 (chọn theo args, không theo tên); biến thể nhận diện theo args (sign, poses_per_case, aug). Điều kiện NIH cần `eval_nih.py` đã chấm
(`<nih-root>/<sign>/<run>.json`) cho cả biến thể và M1 gốc; thiếu thì ghi "chưa xác nhận trên NIH". Thiếu cặp (< 20) thì kết luận ghi TẠM.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drr_pipeline import m1b_summary as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline-dir", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--dir", type=Path, default=Path("outputs/p1_m1b"))
    ap.add_argument("--nih-root", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    runs = M.discover_m1b([a.baseline_dir, a.dir])
    if not [r for r in runs if r["variant"] == "m1"]:
        sys.exit(f"không có run M1 gốc (a0, N tất cả, sign consolidation) trong {a.baseline_dir}")
    if not [r for r in runs if r["variant"] != "m1"]:
        sys.exit(f"không có run biến thể trong {a.dir}")
    md = M.m1b_markdown(M.m1b_analysis(runs, n_boot=a.n_boot, nih_root=a.nih_root))
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf8")
        print("đã ghi:", a.out)


if __name__ == "__main__":
    main()
