"""Kế hoạch tải tràn khí: chọn volume theo reviewer_decision / provisional + ReX 2g; không mạng (ct_lookup giả)."""
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plan_ptx_download", ROOT / "scripts/plan_ptx_download.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
SHA = "a" * 64


def _setup(tmp_path):
    rv = tmp_path / "review.csv"
    with open(rv, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, ["volume_name", "status", "reviewer_decision"])
        w.writeheader()
        w.writerows([{"volume_name": "train_1_a_1.nii.gz", "status": "present", "reviewer_decision": "present"},
                     {"volume_name": "train_1_a_1.nii.gz", "status": "present", "reviewer_decision": ""},
                     {"volume_name": "train_2_a_1.nii.gz", "status": "present", "reviewer_decision": "negated"},
                     {"volume_name": "valid_3_a_2.nii.gz", "status": "negated", "reviewer_decision": "Accept"}])
    rex = tmp_path / "rex"
    (rex / "raw/rexgroundingct").mkdir(parents=True)
    (rex / "manifests").mkdir()
    (rex / "raw/rexgroundingct/dataset.json").write_text(json.dumps(
        {"train": [{"name": "train_9_b_1.nii.gz", "categories": "{'0': '2g'}"}, {"name": "train_8_a_1.nii.gz", "categories": "{'0': '2b'}"}]}))
    (rex / "manifests/rex_files.json").write_text(json.dumps([{"rfilename": "segmentations/train_9_b_1.nii.gz", "size": 1000, "lfs": {"sha256": SHA}}]))
    return rv, rex


def _lookup(paths):
    return {p: {"path": p, "size": 300_000_000 if "train_9" in p else 200_000_000, "sha256": SHA} for p in paths if "missing" not in p}


def _run(tmp_path, *extra):
    rv, rex = _setup(tmp_path)
    out = tmp_path / "plan.json"
    cand = tmp_path / "cand.csv"
    cand.write_text("scan_id,status\ntrain_9_b,present\ntrain_8_a,present\n", encoding="utf8")
    assert P.main(["--review", str(rv), "--rex-root", str(rex), "--out", str(out), "--candidates", str(cand), *extra], ct_lookup=_lookup) == 0
    return json.loads(out.read_text(encoding="utf8"))


def test_reviewer_decision_selection(tmp_path):
    plan = _run(tmp_path)
    names = [j["volume_name"] for j in plan["jobs"]]
    assert names == ["train_1_a_1.nii.gz", "train_9_b_1.nii.gz", "valid_3_a_2.nii.gz"]
    j9 = plan["jobs"][1]
    assert j9["reasons"] == ["rex_2g"] and j9["mask"]["size"] == 1000
    assert j9["ct"]["path"] == "dataset/train/train_9/train_9_b/train_9_b_1.nii.gz"
    assert plan["jobs"][0]["mask"] is None and plan["summary"]["total_bytes"] == 700_001_000
    assert plan["summary"]["largest_file"]["volume_name"] == "train_9_b_1.nii.gz"


def test_provisional_uses_auto_status(tmp_path):
    plan = _run(tmp_path, "--provisional")
    assert [j["volume_name"] for j in plan["jobs"]] == ["train_1_a_1.nii.gz", "train_2_a_1.nii.gz", "train_9_b_1.nii.gz"]
    assert plan["selection"]["mode"] == "provisional_auto_present"


def test_scan_review_format(tmp_path):
    rv = tmp_path / "scans.csv"
    with open(rv, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, ["volume_name", "review_group", "decision"])
        w.writeheader()
        w.writerows([{"volume_name": "train_1_a_1.nii.gz", "review_group": "present", "decision": "yes"},
                     {"volume_name": "train_2_a_1.nii.gz", "review_group": "present", "decision": "no"},
                     {"volume_name": "train_5_a_1.nii.gz", "review_group": "negated_random", "decision": "unsure"}])
    assert P.review_volumes(rv, {"yes"}, False) == {"train_1_a_1.nii.gz": 1}
    assert set(P.review_volumes(rv, {"yes"}, True)) == {"train_1_a_1.nii.gz", "train_2_a_1.nii.gz"}


def test_rex_2g_filtered_by_report_and_review():
    keep, drop = P.filter_rex_2g(["train_1_a_1.nii.gz", "train_2_a_1.nii.gz", "train_3_a_1.nii.gz", "train_4_a_1.nii.gz"],
                                 {"train_1_a": "present", "train_2_a": "negated", "train_4_a": "uncertain"},
                                 {"present", "uncertain"}, {"train_4_a_1.nii.gz"})
    assert keep == ["train_1_a_1.nii.gz"]
    assert [(d["volume_name"], d["reason"]) for d in drop] == [("train_2_a_1.nii.gz", "report_not_present"),
                                                              ("train_3_a_1.nii.gz", "report_not_present"),
                                                              ("train_4_a_1.nii.gz", "reviewer_rejected")]
