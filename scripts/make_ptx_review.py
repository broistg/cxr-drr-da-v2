"""File duyệt tay THEO SCAN cho tràn khí (thay review_sample.csv theo câu). Không tải, không xoá; ghi nguyên tử.

    $env:DRR_DATA_ROOT="C:\\drr-data"
    python scripts/make_ptx_review.py                 # đọc <root>/ptx_reports/manifests/*.csv + CSV báo cáo CT-RATE
    python scripts/make_ptx_review.py --overwrite     # ghi đè review_scans.csv (mặc định không ghi đè vì có thể đã điền)

Mỗi hàng = một scan (volume đại diện), gồm:
  ptx_sentences : mọi câu nhắc tràn khí, đánh dấu [F]indings / [I]mpressions
  context       : mỗi câu tràn khí kèm --context câu trước và sau trong cùng mục (để đọc được nghĩa)
  impression    : toàn văn Impressions_EN
Nhóm: toàn bộ present, uncertain, historical_or_postop + --n-negated scan negated ngẫu nhiên (seed 42; nhóm phụ, chỉ cần nếu dùng
CT-RATE negated làm ca âm). Người duyệt điền decision = yes | no | unsure ("lần chụp này có tràn khí không"), side_ok = y | n (tuỳ chọn), note.
Đầu ra chứa câu báo cáo CT-RATE (CC BY-NC-SA): KHÔNG commit.
"""
import argparse
import csv
import io
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import report_rules as RR  # noqa: E402
from drr_pipeline.masks.storage import atomic_write_bytes  # noqa: E402

GROUPS = [RR.PRESENT, RR.UNCERTAIN, RR.HISTORICAL]
TAG = {"Findings_EN": "F", "Impressions_EN": "I"}
FIELDS = ["sample_id", "review_group", "scan_id", "volume_name", "patient_id", "split", "in_rex_2g", "auto_side", "chest_tube",
          "ptx_sentences", "context", "impression", "decision", "side_ok", "note"]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def context_text(sents, idxs, k):
    """Các đoạn [i-k, i+k] quanh mỗi chỉ số, gộp đoạn chồng nhau, nối bằng ' … '."""
    spans = []
    for i in sorted(idxs):
        a, b = max(0, i - k), min(len(sents) - 1, i + k)
        if spans and a <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return " … ".join(" ".join(sents[a:b + 1]) for a, b in spans)


def build_rows(cand, sent_rows, reports, columns, k=1, n_negated=100, seed=42):
    by_scan = defaultdict(list)
    for s in sent_rows:
        by_scan[s["scan_id"]].append(s)
    picked = [c for g in GROUPS for c in sorted((c for c in cand if c["status"] == g), key=lambda c: c["scan_id"])]
    neg = sorted((c for c in cand if c["status"] == RR.NEGATED), key=lambda c: c["scan_id"])
    neg_pick = sorted(random.Random(seed).sample(neg, min(n_negated, len(neg))), key=lambda c: c["scan_id"])
    rows = []
    for c, group in [(c, c["status"]) for c in picked] + [(c, "negated_random") for c in neg_pick]:
        rep = reports.get(c["volume_name"], {})
        ss = sorted(by_scan[c["scan_id"]], key=lambda s: (columns.index(s["source"]) if s["source"] in columns else 9, int(s["sent_idx"])))
        ctx = []
        for col in columns:
            idx = [int(s["sent_idx"]) for s in ss if s["source"] == col]
            if idx:
                ctx.append(f"[{TAG.get(col, col)}] " + context_text(RR.split_sentences(rep.get(col, "")), idx, k))
        rows.append({"review_group": group, "scan_id": c["scan_id"], "volume_name": c["volume_name"], "patient_id": c["patient_id"],
                     "split": c["split"], "in_rex_2g": c.get("scan_in_rex_2g", c.get("in_rex_2g", "")), "auto_side": c["side"],
                     "chest_tube": c.get("chest_tube", ""),
                     "ptx_sentences": " || ".join(f"[{TAG.get(s['source'], s['source'])}] {s['sentence']}" for s in ss),
                     "context": "\n".join(ctx), "impression": (rep.get("Impressions_EN") or "").strip(),
                     "decision": "", "side_ok": "", "note": ""})
    return [{"sample_id": i + 1, **r} for i, r in enumerate(rows)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=None, help="thư mục đầu ra của find_ptx_reports.py")
    ap.add_argument("--reports-dir", type=Path, default=None)
    ap.add_argument("--context", type=int, default=1)
    ap.add_argument("--n-negated", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    root = Path(os.environ.get("DRR_DATA_ROOT") or ROOT / "data")
    d = a.dir or root / "ptx_reports"
    rep_dir = a.reports_dir or root / "rex-drr/raw/ct-rate/dataset/radiology_text_reports"
    out = d / "review_scans.csv"
    if out.exists() and not a.overwrite:
        sys.exit(f"{out} đã tồn tại (có thể đã điền); dùng --overwrite để ghi lại.")
    cand = read_csv(d / "manifests/ptx_candidates.csv")
    sents = read_csv(d / "manifests/ptx_sentences.csv")
    want = {c["volume_name"] for c in cand}
    reports = {}
    for f in sorted(rep_dir.glob("*.csv")):
        for r in read_csv(f):
            if r["VolumeName"] in want:
                reports[r["VolumeName"]] = r
    rows = build_rows(cand, sents, reports, RR.load_rules().columns, a.context, a.n_negated, a.seed)
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_write_bytes(out, buf.getvalue().encode("utf-8-sig"))
    cnt = defaultdict(int)
    for r in rows:
        cnt[r["review_group"]] += 1
    print(f"{len(rows)} scan: " + ", ".join(f"{k} {v}" for k, v in cnt.items()) + f"; bệnh nhân {len({r['patient_id'] for r in rows})}")
    print(f"Ghi: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
