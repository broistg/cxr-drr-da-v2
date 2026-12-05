"""Tổng hợp P1-T1 (đường cong N, đông đặc) theo quy tắc đăng ký trước (docs/specs/P1-T1-consolidation-ncurve.md mục 5).

  python scripts/summarize_p1_t1.py                                   # đọc outputs/p1_t1 (VinDr-PCXR) và outputs/nih/consolidation (NIH nhi, nếu có)
  python scripts/summarize_p1_t1.py --dir outputs/p1_t1 --nih-dir outputs/nih/consolidation --n-boot 2000 --out outputs/p1_t1/_summary_t1.md

Cần đã chạy `train_cls.py` với `--target-fold all` (suite T1 làm sẵn) và, cho phần NIH, `eval_nih.py --sign consolidation --all --out-root outputs/p1_t1`.
Chưa đủ 12 cặp (4 fold x 3 seed) thì kết luận được ghi TẠM. Không cần torch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drr_pipeline import p1_summary as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--nih-dir", type=Path, default=Path("outputs/nih/consolidation"))
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--b0-upper", type=float, default=S.B0_VINDR_UPPER, help="cận trên CI B0 crossfit đã đăng ký (0,688); không đổi sau khi thấy số")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="chỉ dùng các seed này (ví dụ --seeds 0 1 2 = 12 cặp đã đăng ký; mặc định mọi seed, "
                    "kể cả seed 3, 4 bổ sung ở N tất cả: kết quả khi đó là PHỤ, không thay kết luận đã đăng ký)")
    ap.add_argument("--out", type=Path, default=None, help="ghi markdown vào tệp này (mặc định chỉ in)")
    a = ap.parse_args()
    runs = S.discover(a.dir, a.sign)
    if a.seeds is not None:
        runs = [r for r in runs if r["seed"] in set(a.seeds)]
    if not runs:
        sys.exit(f"không có run a0 của dấu hiệu {a.sign} trong {a.dir}")
    res = S.t1_analysis(runs, n_boot=a.n_boot, b0_upper=a.b0_upper)
    nih = S.nih_t1_cells(runs, a.nih_dir) if a.nih_dir.exists() else None
    md = S.t1_markdown(res, nih)
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf8")
        print("đã ghi:", a.out)


if __name__ == "__main__":
    main()
