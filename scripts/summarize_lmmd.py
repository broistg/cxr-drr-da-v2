"""Bảng M1 / M5 / M5c / null cho một dấu hiệu từ các run cross-fit (chỉ ĐỌC outputs, không huấn luyện).

    python scripts/summarize_lmmd.py --runs-dir outputs/p1_lmmd --sign consolidation --pairing paired
Ghi <runs-dir>/_summary_<sign>.md và .json. --pairing phải khớp với suite (scripts/make_lmmd_suite.py).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import lmmd_summary as LS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/p1_lmmd"))
    ap.add_argument("--sign", required=True)
    ap.add_argument("--pairing", choices=["paired", "full"], default="paired")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    runs = LS.read_runs(a.runs_dir, a.sign)
    if not runs:
        sys.exit(f"không có run cross-fit source_val nào của {a.sign} trong {a.runs_dir}")
    res = LS.summarize(runs, a.pairing, a.bootstrap)
    md = f"# {a.sign}: M1 / M5 / M5c\n\n" + LS.to_markdown(res)
    print(md)
    (a.runs_dir / f"_summary_{a.sign}.md").write_text(md + "\n", encoding="utf8")
    (a.runs_dir / f"_summary_{a.sign}.json").write_text(json.dumps(res, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
