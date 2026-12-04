"""Điền quyết định của người duyệt vào review_scans.csv (theo scan). Ghi nguyên tử; không tải gì.

    $env:DRR_DATA_ROOT="C:\\drr-data"
    python scripts/apply_ptx_review.py --reviewed review_scans_annotated_fixed.csv

Đầu vào người duyệt: CSV có scan_id, decision (present | uncertain | historical_or_postop | negated), side_ok, note.
Đầu ra: <root>/ptx_reports/review_scans.csv với decision = yes | unsure | no và reviewer_label. Nhóm present/uncertain/historical_or_postop
chưa có người duyệt được liệt kê để duyệt tiếp (decision để rỗng). Chứa câu CT-RATE: KHÔNG commit.
"""
import argparse
import csv
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline.masks.storage import atomic_write_bytes  # noqa: E402
from drr_pipeline.ptx_review import merge_review  # noqa: E402


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviewed", type=Path, required=True)
    ap.add_argument("--review", type=Path, default=None, help="review_scans.csv cần điền (mặc định <root>/ptx_reports/review_scans.csv)")
    a = ap.parse_args(argv)
    root = Path(os.environ.get("DRR_DATA_ROOT") or ROOT / "data")
    path = a.review or root / "ptx_reports/review_scans.csv"
    rows = read_csv(path)
    merged, st = merge_review(rows, read_csv(a.reviewed))
    fields = list(merged[0].keys()) if merged else []
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(merged)
    atomic_write_bytes(path, buf.getvalue().encode("utf-8-sig"))
    todo = [r["scan_id"] for r in merged if not r["decision"] and r["review_group"] != "negated_random"]
    print(f"Đã duyệt {st['reviewed']}, chưa duyệt {st['unreviewed']} (trong đó nhóm cần duyệt: {len(todo)}); nhãn người duyệt khác nhóm của máy: {st['label_differs_from_auto']}")
    for s in todo:
        print("  cần duyệt:", s)
    from collections import Counter
    print("decision:", dict(Counter(r["decision"] or "(rỗng)" for r in merged)))
    print(f"Ghi: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
