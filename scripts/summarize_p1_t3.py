"""Tổng hợp P1-T3 (tràn dịch, đích NIH nhi) theo quy tắc đăng ký trước (docs/specs/P1-T3-effusion-nih.md mục 5).

  python scripts/summarize_p1_t3.py                                   # đọc outputs/p1_t3 (huấn luyện) và outputs/nih/pleural_effusion (điểm NIH)
  python scripts/summarize_p1_t3.py --n-boot 2000 --out outputs/p1_t3/_summary_t3.md

Cần đã chấm NIH: `python scripts/eval_nih.py --sign pleural_effusion --all --out-root outputs/p1_t3` (ghi <run>_predictions.csv).
Bootstrap theo bệnh nhân, trung bình theo run (fold x seed); chưa đủ 12 cặp thì kết luận ghi TẠM. Không cần torch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drr_pipeline import p1_summary as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("outputs/p1_t3"))
    ap.add_argument("--nih-dir", type=Path, default=Path("outputs/nih/pleural_effusion"))
    ap.add_argument("--sign", default="pleural_effusion")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    runs = [r for r in S.discover(a.dir, a.sign) if (a.nih_dir / f"{r['run']}_predictions.csv").exists()]
    if not runs:
        sys.exit(f"không có run đã chấm NIH (thiếu {a.nih_dir}/<run>_predictions.csv): chạy eval_nih.py --all trước")
    res = S.t3_analysis(runs, a.nih_dir, n_boot=a.n_boot)
    md = S.t3_markdown(res)
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf8")
        print("đã ghi:", a.out)


if __name__ == "__main__":
    main()
