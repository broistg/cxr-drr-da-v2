"""Tìm ca tràn khí trong báo cáo CT-RATE (train + valid) bằng luật câu (src/drr_pipeline/report_rules.py, configs/report_rules/pneumothorax.yaml).

    $env:DRR_DATA_ROOT="C:\\drr-data"
    python scripts/find_ptx_reports.py                       # đọc <root>/rex-drr/raw/ct-rate/dataset/radiology_text_reports/*.csv
    python scripts/find_ptx_reports.py --overwrite-review    # ghi đè review_sample.csv (mặc định KHÔNG ghi đè vì có thể đã điền)

Đầu ra trong --out-dir (mặc định <DRR_DATA_ROOT hoặc data/>/ptx_reports; chứa câu báo cáo CT-RATE, CC BY-NC-SA: KHÔNG commit):
  manifests/ptx_candidates.csv  một hàng / scan (one_volume_per_scan), mọi scan có nhắc tràn khí hoặc thuộc ReX 2g
  manifests/ptx_sentences.csv   mọi câu nhắc tràn khí của volume đại diện
  reports/ptx_report_counts.csv số volume/scan/câu theo trạng thái và split
  review_sample.csv             toàn bộ câu present/uncertain/historical_or_postop + 100 câu negated ngẫu nhiên (seed 42), cột reviewer_decision trống
Mọi file ghi nguyên tử (.tmp rồi đổi tên). Không tải gì, không xoá gì. In ra màn hình chỉ có số đếm, không in câu báo cáo.
"""
import argparse
import csv
import io
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drr_pipeline import report_rules as RR  # noqa: E402
from drr_pipeline import rex as REX  # noqa: E402
from drr_pipeline.ctrate import parse_volume_name  # noqa: E402
from drr_pipeline.masks.storage import atomic_write_bytes  # noqa: E402

REPORTS_REL = "rex-drr/raw/ct-rate/dataset/radiology_text_reports"
DEFAULT_OVERRIDES = Path(__file__).resolve().parents[1] / "configs" / "report_rules" / "manual_overrides.yaml"
REX_REL = "rex-drr/raw/rexgroundingct/dataset.json"


def data_root() -> Path:
    return Path(os.environ.get("DRR_DATA_ROOT") or Path(__file__).resolve().parents[1] / "data")


def write_csv(path: Path, rows, fields):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_write_bytes(path, buf.getvalue().encode("utf-8-sig"))   # BOM để Excel mở đúng tiếng Anh/UTF-8


def rex_sets(path: Path):
    """(volume ReX bất kỳ, volume ReX có 2g, {volume: split ReX})."""
    if not path.exists():
        print(f"CẢNH BÁO: không thấy {path}; cột in_rex/in_rex_2g sẽ bằng 0", file=sys.stderr)
        return set(), set(), {}
    data = REX.load(path)
    allv, v2g, split = set(), set(), {}
    for sp, name, e in REX.iter_entries(data, splits=None):
        n = name.split("/")[-1]
        allv.add(n)
        split[n] = sp
        if "2g" in REX._codes(e.get("categories")):
            v2g.add(n)
    return allv, v2g, split


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports-dir", type=Path, default=None)
    ap.add_argument("--rex-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--overrides", type=Path, default=None, help="manual_overrides.yaml (mặc định configs/report_rules/manual_overrides.yaml)")
    ap.add_argument("--overwrite-review", action="store_true")
    a = ap.parse_args(argv)
    root = data_root()
    rep_dir = a.reports_dir or root / REPORTS_REL
    out = a.out_dir or root / "ptx_reports"
    rules = RR.load_rules(a.config)

    files = sorted(rep_dir.glob("*.csv"))
    if not files:
        sys.exit(f"Không có CSV báo cáo trong {rep_dir} (fetch_ctrate_metadata.py --reports).")
    rex_all, rex2g, rex_split = rex_sets(a.rex_json or root / REX_REL)

    volumes, sents_by_vol = {}, {}
    for f in files:
        with open(f, encoding="utf8", newline="") as h:
            rd = csv.DictReader(h)
            miss = [c for c in rules.columns if c not in (rd.fieldnames or [])]
            if miss:
                sys.exit(f"{f.name}: thiếu cột {miss}")
            for row in rd:
                name = row["VolumeName"].strip()
                vn = parse_volume_name(name)
                sents = RR.classify_report(row, rules)
                text = " ".join(row.get(c) or "" for c in rules.columns)
                volumes[name] = {"volume_name": name, "scan_id": vn.scan, "patient_id": vn.patient, "split": vn.split,
                                 "in_rex": int(name in rex_all), "in_rex_2g": int(name in rex2g), "rex_split": rex_split.get(name, ""),
                                 **RR.aggregate(sents, rules, text), **RR.volume_flags(text, rules)}
                sents_by_vol[name] = sents
    scans = RR.one_volume_per_scan(volumes, prefer=[rex2g, rex_all])
    ov = RR.load_overrides(a.overrides or DEFAULT_OVERRIDES)
    if ov:
        RR.apply_overrides(scans, ov)
        print(f"Ghi đè tay: {sum(r['manual_override'] for r in scans.values())}/{len(ov)} scan (từ {a.overrides or DEFAULT_OVERRIDES})")
    scan_2g = {v["scan_id"] for v in volumes.values() if v["in_rex_2g"]}
    for s, r in scans.items():
        r["scan_in_rex_2g"] = int(s in scan_2g)

    # ---- manifest theo scan
    flag_cols = list(rules.volume_flags)
    sflag_cols = [f"{k}_in_ptx_sentence" for k in rules.sentence_flags]
    fields = (["scan_id", "volume_name", "patient_id", "split", "n_recons", "status", "status_auto", "side_auto", "manual_override", "override_reason", "conflict", "side", "severity"]
              + [f"n_{s}" for s in RR.STATUSES] + sflag_cols + flag_cols
              + ["in_rex", "in_rex_2g", "scan_in_rex_2g", "rex_split", "recon_status_disagree"])
    cand = sorted((r for r in scans.values() if r["status"] != RR.NOT_MENTIONED or r["scan_in_rex_2g"]), key=lambda r: r["scan_id"])
    write_csv(out / "manifests/ptx_candidates.csv", cand, fields)

    # ---- câu (volume đại diện)
    sent_rows = []
    for s, r in scans.items():
        for x in sents_by_vol[r["volume_name"]]:
            sent_rows.append({"scan_id": s, "volume_name": r["volume_name"], "patient_id": r["patient_id"], "split": r["split"],
                              "in_rex_2g": r["scan_in_rex_2g"], "volume_status": r["status"], **x})
    sent_rows.sort(key=lambda x: (x["volume_name"], x["source"], x["sent_idx"]))
    sfields = (["scan_id", "volume_name", "patient_id", "split", "in_rex_2g", "volume_status", "source", "sent_idx", "status",
                "side", "severity"] + list(rules.sentence_flags) + ["prompt1_hist_word", "sentence"])
    write_csv(out / "manifests/ptx_sentences.csv", sent_rows, sfields)

    # ---- đếm
    rows = []
    for level, items in (("volume", volumes.values()), ("scan", scans.values())):
        for sp in ("all", "train", "valid"):
            c = Counter(r["status"] for r in items if sp == "all" or r["split"] == sp)
            for st in RR.STATUSES + (RR.NOT_MENTIONED,):
                rows.append({"level": level, "split": sp, "status": st, "n": c.get(st, 0)})
        c = Counter(r["status"] for r in items if (r.get("scan_in_rex_2g") if level == "scan" else r["in_rex_2g"]))
        for st in RR.STATUSES + (RR.NOT_MENTIONED,):
            rows.append({"level": level, "split": "rex_2g", "status": st, "n": c.get(st, 0)})
    c = Counter(x["status"] for x in sent_rows)
    rows += [{"level": "sentence", "split": "all", "status": st, "n": c.get(st, 0)} for st in RR.STATUSES]
    sc = list(scans.values())
    extra = {
        "scan_conflict_present_and_negated": sum(r["conflict"] for r in sc),
        "scan_recon_status_disagree": sum(r["recon_status_disagree"] for r in sc),
        "sent_affirmative_with_prompt1_hist_word": sum(x["status"] in (RR.PRESENT, RR.UNCERTAIN) and x["prompt1_hist_word"] for x in sent_rows),
        "scan_present_only_via_sentences_with_prompt1_hist_word": sum(
            r["status"] == RR.PRESENT and all(x["prompt1_hist_word"] for x in sents_by_vol[r["volume_name"]] if x["status"] == RR.PRESENT)
            for r in sc),
        "patients_with_present_scan": len({r["patient_id"] for r in sc if r["status"] == RR.PRESENT}),
        "patients_with_present_or_uncertain_scan": len({r["patient_id"] for r in sc if r["status"] in (RR.PRESENT, RR.UNCERTAIN)}),
    }
    for k in rules.sentence_flags:
        extra[f"scan_present_with_{k}_in_ptx_sentence"] = sum(r["status"] == RR.PRESENT and r[f"{k}_in_ptx_sentence"] for r in sc)
    for k in flag_cols:
        extra[f"scan_present_with_flag_{k}"] = sum(r["status"] == RR.PRESENT and r[k] for r in sc)
    rows += [{"level": "metric", "split": "all", "status": k, "n": v} for k, v in extra.items()]
    write_csv(out / "reports/ptx_report_counts.csv", rows, ["level", "split", "status", "n"])

    # ---- mẫu duyệt tay
    rv = out / "review_sample.csv"
    sample = RR.review_sample(sent_rows, rules)
    if rv.exists() and not a.overwrite_review:
        print(f"GIỮ NGUYÊN {rv} (đã tồn tại; dùng --overwrite-review để ghi lại)")
    else:
        write_csv(rv, sample, ["sample_id", "review_group", "scan_id", "volume_name", "patient_id", "split", "in_rex_2g", "source",
                               "sent_idx", "status", "side", "severity"] + list(rules.sentence_flags)
                  + ["sentence", "reviewer_decision", "reviewer_note"])

    # ---- in số (không in câu)
    print(f"CSV: {', '.join(f.name for f in files)}; volume {len(volumes)}, scan {len(scans)}, bệnh nhân {len({r['patient_id'] for r in sc})}")
    print(f"ReX: volume có 2g {len(rex2g)}, scan có 2g {len(scan_2g)}")
    print(f"{'trạng thái':22s} {'volume':>8s} {'scan':>8s} {'scan train':>10s} {'scan valid':>10s} {'scan ReX2g':>10s}")
    for st in RR.STATUSES + (RR.NOT_MENTIONED,):
        g = lambda lv, sp: next(r["n"] for r in rows if r["level"] == lv and r["split"] == sp and r["status"] == st)  # noqa: E731
        print(f"{st:22s} {g('volume', 'all'):8d} {g('scan', 'all'):8d} {g('scan', 'train'):10d} {g('scan', 'valid'):10d} {g('scan', 'rex_2g'):10d}")
    print("câu (volume đại diện): " + ", ".join(f"{st} {c.get(st, 0)}" for st in RR.STATUSES))
    for k, v in extra.items():
        print(f"{k}: {v}")
    print(f"review_sample: {len(sample)} câu ({', '.join(f'{k} {v}' for k, v in Counter(r['review_group'] for r in sample).items())})")
    print(f"Đầu ra: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
