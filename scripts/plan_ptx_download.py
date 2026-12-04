"""Kế hoạch tải CT cho tràn khí: volume được duyệt trong review_sample.csv + mọi CT ReX 2g (kèm mask 2g). KHÔNG tải gì.

    $env:DRR_DATA_ROOT="C:\\drr-data"
    python scripts/plan_ptx_download.py                    # chỉ lấy scan có decision thuộc --accept (mặc định: yes) trong review_scans.csv
    python scripts/plan_ptx_download.py --provisional      # chưa duyệt xong: lấy câu máy gán present (CHỈ để ước lượng dung lượng)

Revision CT-RATE/ReX khoá trong configs/rex_sources.json; kích thước + SHA-256 LFS lấy bằng get_paths_info (dùng lại
download_rex.matching_ct_files / file_record). Ghi nguyên tử <out-dir>/manifests/ptx_download_plan.json (có tên volume: KHÔNG commit).
In tổng GB, file lớn nhất, dung lượng trống của ổ chứa DRR_DATA_ROOT.
"""
import argparse
import csv
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import rex as REX  # noqa: E402
from drr_pipeline.ctrate import parse_volume_name  # noqa: E402
from drr_pipeline.masks.storage import atomic_write_json  # noqa: E402

_spec = importlib.util.spec_from_file_location("download_rex", ROOT / "scripts/download_rex.py")
DL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DL)


def data_root() -> Path:
    return Path(os.environ.get("DRR_DATA_ROOT") or ROOT / "data")


def review_volumes(path: Path, accept, provisional: bool):
    """{volume_name: số câu được chọn}. provisional: dùng status=present của máy thay cho reviewer_decision."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as h:
        for r in csv.DictReader(h):
            auto = r.get("review_group") or r.get("status")             # review_scans.csv (theo scan) hoặc review_sample.csv (theo câu)
            human = r.get("decision") if "decision" in r else r.get("reviewer_decision", "")
            ok = (auto == "present") if provisional else ((human or "").strip().lower() in accept)
            if ok:
                out[r["volume_name"]] = out.get(r["volume_name"], 0) + 1
    return out


def rejected_volumes(path: Path, accept):
    """Volume mà người duyệt đã điền quyết định KHÔNG thuộc accept (vd 'no', 'unsure')."""
    with open(path, encoding="utf-8-sig", newline="") as h:
        rows = list(csv.DictReader(h))
    out = set()
    for r in rows:
        d = (r.get("decision") if "decision" in r else r.get("reviewer_decision", "")) or ""
        if d.strip() and d.strip().lower() not in accept:
            out.add(r["volume_name"])
    return out


def scan_status(candidates_csv: Path):
    """{scan_id: trạng thái báo cáo} từ ptx_candidates.csv (scan không có trong file = not_mentioned)."""
    with open(candidates_csv, encoding="utf-8-sig", newline="") as h:
        return {r["scan_id"]: r["status"] for r in csv.DictReader(h)}


def filter_rex_2g(rex2g, status: dict, allowed, rejected):
    """Giữ ca ReX 2g khi báo cáo CT-RATE của scan thuộc `allowed` và người duyệt không bác; trả (giữ, [{volume, lý do}])."""
    keep, drop = [], []
    for n in rex2g:
        st = status.get(parse_volume_name(n).scan, "not_mentioned")
        if n in rejected:
            drop.append({"volume_name": n, "report_status": st, "reason": "reviewer_rejected"})
        elif st not in allowed:
            drop.append({"volume_name": n, "report_status": st, "reason": "report_not_present"})
        else:
            keep.append(n)
    return keep, drop


def rex_2g(dataset_json: Path):
    return sorted({n.split("/")[-1] for _, n, e in REX.iter_entries(REX.load(dataset_json), splits=None)
                   if "2g" in REX._codes(e.get("categories"))})


def mask_index(rex_files: Path):
    return {e["rfilename"]: DL.file_record(e["rfilename"], e["size"], e["lfs"]["sha256"]) for e in DL.read_json(rex_files)}


def build_plan(review: dict, rex2g, masks: dict, sources: dict, ct_lookup, selection: dict) -> dict:
    names = sorted(set(review) | set(rex2g))
    paths = {n: DL.original_ct_path(n) for n in names}
    found = ct_lookup(sorted(paths.values()))
    jobs = []
    for n in names:
        v = parse_volume_name(n)
        jobs.append({"volume_name": n, "patient_id": v.patient, "scan_id": v.scan, "split": v.split,
                     "reasons": [r for r, ok in (("review_accept", n in review), ("rex_2g", n in rex2g)) if ok],
                     "ct": found.get(paths[n]), "mask": masks.get(f"segmentations/{n}") if n in rex2g else None})
    return {"sources": sources, "selection": selection, "jobs": jobs,
            "missing_ct": [{"volume_name": n, "expected_path": p} for n, p in paths.items() if p not in found],
            "missing_rex_mask": [n for n in rex2g if f"segmentations/{n}" not in masks]}


def summarize(plan: dict, root: Path) -> dict:
    files = [(j["volume_name"], k, j[k]["size"]) for j in plan["jobs"] for k in ("ct", "mask") if j.get(k)]
    ct = [s for _, k, s in files if k == "ct"]
    big = max(files, key=lambda f: f[2]) if files else None
    probe = root
    while not probe.exists():
        probe = probe.parent
    return {"n_jobs": len(plan["jobs"]), "n_patients": len({j["patient_id"] for j in plan["jobs"]}), "n_ct": len(ct),
            "n_mask": sum(k == "mask" for _, k, _ in files), "total_bytes": sum(s for *_, s in files),
            "ct_mean_bytes": (sum(ct) / len(ct)) if ct else 0, "ct_max_bytes": max(ct) if ct else 0,
            "largest_file": {"volume_name": big[0], "kind": big[1], "bytes": big[2]} if big else None,
            "free_bytes": shutil.disk_usage(probe).free, "free_drive": str(Path(probe.anchor))}


def main(argv=None, ct_lookup=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", type=Path, default=None)
    ap.add_argument("--accept", default="yes,accept,present", help="giá trị decision/reviewer_decision được coi là chấp nhận (phân cách bằng dấu phẩy)")
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("--rex-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rex-2g-status", default="present,uncertain",
                    help="chỉ nhận ca ReX 2g có trạng thái báo cáo CT-RATE thuộc danh sách này (ReX 2g có ca bleb/crazy paving)")
    ap.add_argument("--candidates", type=Path, default=None, help="ptx_candidates.csv (mặc định <root>/ptx_reports/manifests)")
    ap.add_argument("--sources", type=Path, default=ROOT / "configs/rex_sources.json")
    a = ap.parse_args(argv)
    root = data_root()
    rex_root = a.rex_root or root / "rex-drr"
    review_csv = a.review or root / "ptx_reports/review_scans.csv"
    out = a.out or root / "ptx_reports/manifests/ptx_download_plan.json"
    accept = {x.strip().lower() for x in a.accept.split(",") if x.strip()}
    sources = DL.read_json(a.sources)

    review = review_volumes(review_csv, accept, a.provisional)
    rex2g_all = rex_2g(rex_root / "raw/rexgroundingct/dataset.json")
    allowed = {x.strip() for x in a.rex_2g_status.split(",") if x.strip()}
    rejected = set() if a.provisional else rejected_volumes(review_csv, accept)
    rex2g, rex2g_drop = filter_rex_2g(rex2g_all, scan_status(a.candidates or root / "ptx_reports/manifests/ptx_candidates.csv"),
                                      allowed, rejected)
    masks = mask_index(rex_root / "manifests/rex_files.json")
    if ct_lookup is None:
        from huggingface_hub import HfApi
        api = HfApi()
        ct_lookup = lambda paths: DL.matching_ct_files(api, sources, paths)  # noqa: E731
    selection = {"mode": "provisional_auto_present" if a.provisional else "reviewer_decision",
                 "accept_values": sorted(accept), "n_review_volumes": len(review), "n_rex_2g_all": len(rex2g_all), "n_rex_2g": len(rex2g),
                 "rex_2g_report_status": sorted(allowed),
                 "n_overlap": len(set(review) & set(rex2g))}
    if not review and not a.provisional:
        print(f"CẢNH BÁO: không có hàng nào reviewer_decision thuộc {sorted(accept)} trong {review_csv}; kế hoạch chỉ gồm ReX 2g.", file=sys.stderr)
    plan = build_plan(review, rex2g, masks, sources, ct_lookup, selection)
    plan["rex_2g_excluded"] = rex2g_drop
    plan["summary"] = summarize(plan, root)
    atomic_write_json(out, plan)
    s, g = plan["summary"], 1e9
    print(f"Chế độ: {selection['mode']}; volume từ review {len(review)}, ReX 2g {len(rex2g)}/{len(rex2g_all)} (loại {len(rex2g_drop)}), trùng {selection['n_overlap']}")
    print(f"Việc tải: {s['n_jobs']} volume ({s['n_patients']} bệnh nhân), {s['n_ct']} CT + {s['n_mask']} mask; "
          f"thiếu CT {len(plan['missing_ct'])}, thiếu mask ReX {len(plan['missing_rex_mask'])}")
    print(f"Tổng: {s['total_bytes'] / g:.2f} GB; CT trung bình {s['ct_mean_bytes'] / g:.3f} GB, lớn nhất {s['ct_max_bytes'] / g:.3f} GB")
    if s["largest_file"]:
        print(f"File lớn nhất: {s['largest_file']['kind']} {s['largest_file']['bytes'] / g:.3f} GB")
    print(f"Trống trên ổ {s['free_drive']}: {s['free_bytes'] / g:.1f} GB")
    print(f"Ghi: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
