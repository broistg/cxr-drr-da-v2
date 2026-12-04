"""Ca đối chứng (báo cáo phủ định tràn khí) và tổng kết theo tiêu chí viết trước. Không mạng, không dữ liệu thật."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drr_pipeline.masks import controls as C  # noqa: E402

T = sys.modules.get("test_ptx_storage")
if T is None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("test_ptx_storage", ROOT / "tests/test_ptx_storage.py")
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
M, PH, NAME = T.M, T.PH, T.NAME
SEL = T._load("select_ptx_controls", ROOT / "scripts/select_ptx_controls.py")
SUM = T._load("summarize_ptx_masks", ROOT / "scripts/summarize_ptx_masks.py")

NEG = {"Findings": {"lungs": ["There is no pneumothorax."]}}


def _rep(*sents):
    return {"Findings": {"lungs": list(sents)}}


def test_candidates_groups_and_tiers():
    entries = [("train", "train_1_a_1.nii.gz", {}),                                   # phủ định, không gì khác -> plain
               ("train", "train_2_a_1.nii.gz", {}),                                   # phủ định + khí thũng -> hard
               ("train", "train_3_a_1.nii.gz", {}),                                   # phủ định + "no emphysema" -> plain
               ("train", "train_4_a_1.nii.gz", {}),                                   # không nhắc -> loại
               ("train", "train_5_a_1.nii.gz", {"categories": ["2g pneumothorax"]})]  # dương -> loại
    reports = {"train": {"train_1_a.nii.gz": NEG,
                         "train_2_a.nii.gz": _rep("There is no pneumothorax.", "Centrilobular emphysema is present."),
                         "train_3_a.nii.gz": _rep("There is no pneumothorax.", "No emphysema."),
                         "train_4_a.nii.gz": _rep("Lungs are clear."),
                         "train_5_a.nii.gz": NEG}}
    got = {c["volume_name"]: c["group"] for c in C.candidates(entries, reports)}
    assert got == {"train_1_a_1.nii.gz": "plain", "train_2_a_1.nii.gz": "hard", "train_3_a_1.nii.gz": "plain"}


def test_pick_is_seeded_one_per_patient_and_excludes():
    cands = [{"volume_name": f"train_{p}_{s}_1.nii.gz", "patient_id": f"train_{p}", "group": "plain" if p % 3 else "hard"}
             for p in range(30) for s in "ab"]
    a = C.pick(cands, 4, seed=0, exclude_patients={"train_1"})
    assert a == C.pick(cands, 4, seed=0, exclude_patients={"train_1"})
    assert a != C.pick(cands, 4, seed=1, exclude_patients={"train_1"})
    pids = [c["patient_id"] for c in a]
    assert len(pids) == len(set(pids)) and "train_1" not in pids
    chosen = C.take(a, 4)
    assert sum(c["group"] == "plain" for c in chosen) == 4 and sum(c["group"] == "hard" for c in chosen) == 4
    avail = {c["volume_name"] for c in a[1:]}
    assert a[0]["volume_name"] not in {c["volume_name"] for c in C.take(a, 4, available=avail)}


def test_summarize_verdict():
    crit = {"detect_min_tp_ml": 1.0, "control_fp_ml": 1.0, "min_detect_frac": 0.5, "max_control_fp_frac": 0.2}

    def pos(n, tp):
        return {"volume_name": n, "has_rex_2g": True, "metrics": {"hu": {"pred_ml": 5.0, "ref_ml": 5.0, "tp_ml": tp}}}

    def ctl(n, ml):
        return {"volume_name": n, "has_rex_2g": False, "metrics": {"hu": {"pred_ml": ml}}}
    recs = [pos("a.nii.gz", 2.0), pos("b.nii.gz", 0.5), pos("dev.nii.gz", 0.0),
            ctl("c1.nii.gz", 0.0), ctl("c2.nii.gz", 3.0), ctl("c3.nii.gz", 0.2), ctl("c4.nii.gz", 0.0), ctl("c5.nii.gz", 0.0)]
    groups = {"c1.nii.gz": "plain", "c2.nii.gz": "hard", "c3.nii.gz": "plain", "c4.nii.gz": "plain", "c5.nii.gz": "hard"}
    r = C.summarize(recs, groups, ["dev"], crit)
    assert r["detect_frac_independent"] == 0.5 and len(r["positives"]["dev"]) == 1
    assert r["control_fp_frac"] == 0.2 and r["control_fp_frac_by_group"]["hard"] == 0.5
    assert r["usable"] is True
    r = C.summarize(recs + [ctl("c6.nii.gz", 9.0)], {**groups, "c6.nii.gz": "plain"}, ["dev"], crit)
    assert r["usable"] is False
    assert C.summarize(recs[:3], {}, [], crit)["usable"] is None


class _Info:
    def __init__(self, path, size, sha):
        self.path, self.size, self.lfs = path, size, type("L", (), {"sha256": sha})()


class _Api:
    def __init__(self, missing=()):
        self.missing, self.asked = set(missing), []

    def get_paths_info(self, repo, paths, repo_type, revision):
        self.asked += paths
        return [_Info(p, 1000, hashlib.sha256(p.encode()).hexdigest()) for p in paths if p not in self.missing]


def _rex_meta(tmp_path, n_plain, n_hard):
    rex, work = tmp_path / "rex", tmp_path / "work"
    raw = rex / "raw/rexgroundingct"
    raw.mkdir(parents=True)
    names = [f"train_{i}_a_1.nii.gz" for i in range(100, 100 + n_plain + n_hard)] + ["train_7_a_1.nii.gz"]
    data = {"train": {n: {} for n in names}}
    reps = {"train": {n.replace("_1.nii.gz", ".nii.gz"): (NEG if i < n_plain else
                                                           _rep("There is no pneumothorax.", "Bullae are seen."))
                      for i, n in enumerate(names)}}
    (raw / "dataset.json").write_text(json.dumps(data))
    (raw / "reports_dataset.json").write_text(json.dumps(reps))
    sources = json.loads((ROOT / "configs/rex_sources.json").read_text())
    (rex / "manifests").mkdir()
    (rex / "manifests/rex_download_plan.json").write_text(json.dumps(
        {"sources": sources, "jobs": [{"volume_name": "train_7_b_1.nii.gz", "patient_id": "train_7"}]}))
    storage = tmp_path / "storage.yaml"
    storage.write_text(yaml.safe_dump({"data_root_default": str(tmp_path), "rex_root": str(rex), "work_dir": str(work),
                                       "min_free_gb": 0.0, "download_safety_factor": 1.5, "keep_raw": False}))
    ev = tmp_path / "eval.yaml"
    ev.write_text(yaml.safe_dump({"controls_per_group": 2, "controls_seed": 0}))
    return storage, ev, work


def test_select_controls_writes_plan_and_backfills_missing_ct(tmp_path, monkeypatch):
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    storage, ev, work = _rex_meta(tmp_path, 6, 3)
    assert SEL.main(["--storage", str(storage), "--eval-config", str(ev), "--dry-run"], api=_Api()) == 0
    assert not work.exists()
    first = SEL.C.take(SEL.C.pick(SEL.C.candidates(
        SEL.R.iter_entries(json.loads((tmp_path / "rex/raw/rexgroundingct/dataset.json").read_text()), splits=None),
        json.loads((tmp_path / "rex/raw/rexgroundingct/reports_dataset.json").read_text())), 2, 0,
        exclude_patients={"train_7"}), 2)
    api = _Api(missing={M.ct_rel(first[0]["volume_name"])})
    assert SEL.main(["--storage", str(storage), "--eval-config", str(ev)], api=api) == 0
    plan = json.loads((work / "controls/control_plan.json").read_text(encoding="utf8"))
    names = [j["volume_name"] for j in plan["jobs"]]
    assert len(names) == 4 and first[0]["volume_name"] not in names and "train_7_a_1.nii.gz" not in names
    assert sorted(j["control_group"] for j in plan["jobs"]) == ["hard", "hard", "plain", "plain"]
    assert all(j["ct"]["size"] == 1000 and j["mask"] is None for j in plan["jobs"])
    st = json.loads((work / "state.json").read_text(encoding="utf8"))
    assert any(p.endswith("control_plan.json") for p in st["owned"])
    assert "pneumothorax" not in (work / "controls/controls.csv").read_text(encoding="utf8")   # không có câu báo cáo


def test_extra_plan_runs_controls_and_summary(tmp_path, monkeypatch):
    import nibabel as nib
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    args, dl, calls, rex, work, remote = T._setup(tmp_path)
    ctl = "train_2_a_1.nii.gz"
    hu, _, _ = PH.phantom(ptx=False, seed=1)
    rel = M.ct_rel(ctl)
    (remote / rel).parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image((hu.astype(np.int32) + 8192).astype(np.uint16), np.eye(4)), str(remote / rel))
    b = (remote / rel).read_bytes()
    md = rex / "raw/ct-rate/dataset/metadata/meta.csv"
    md.write_text(md.read_text() + f'{ctl},"[2.0, 2.0]",2.0,1,-8192\n')
    sources = json.loads((ROOT / "configs/rex_sources.json").read_text())
    xp = tmp_path / "control_plan.json"
    xp.write_text(json.dumps({"sources": sources, "jobs": [
        {"volume_name": ctl, "patient_id": "train_2", "split": "train", "source_split": "train", "channels": [],
         "mask": None, "ct": {"path": rel, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()}, "control_group": "plain"}]}))
    assert M.main(args + ["--extra-plan", str(xp), "--only-extra"], download=dl) == 0
    assert calls == [rel]                                   # chỉ tải CT đối chứng, không tải mask, không chạy ca dương
    st = json.loads((work / "state.json").read_text(encoding="utf8"))
    assert st["cases"][ctl]["status"] == "done" and NAME not in st["cases"]
    assert st["cases"][ctl]["metrics"]["hu"]["pred_ml"] == 0.0
    assert not list((work / "raw").rglob("*.nii.gz"))
    assert M.main(args, download=dl) == 0                  # ca dương
    (work / "controls").mkdir()
    (work / "controls/controls.csv").write_text(f"volume_name,patient_id,source_split,group\n{ctl},train_2,train,plain\n")
    config = Path(args[args.index("--config") + 1])
    storage = Path(args[args.index("--storage") + 1])
    assert SUM.main(["--storage", str(storage), "--config", str(config)]) == 0
    res = json.loads((work / "summary/ptx_eval.json").read_text(encoding="utf8"))
    assert res["detect_frac_independent"] == 1.0 and res["control_fp_frac"] == 0.0 and res["usable"] is True
    assert res["cases_not_done"] == 0
    csv_path = work / "controls/controls.csv"                # còn một đối chứng chưa chạy: không được ra kết luận
    full = csv_path.read_text()
    csv_path.write_text(full + "train_3_a_1.nii.gz,train_3,train,plain\n")
    assert SUM.main(["--storage", str(storage), "--config", str(config)]) == 0
    res = json.loads((work / "summary/ptx_eval.json").read_text(encoding="utf8"))
    assert res["cases_not_done"] == 1 and res["usable"] is None and res["control_fp_frac"] == 0.0
    csv_path.write_text(full)
    st = json.loads((work / "state.json").read_text(encoding="utf8"))
    saved = json.dumps(st)
    del st["cases"][NAME]                                    # ca ReX 2g trong kế hoạch tải chưa chạy: cũng không kết luận
    (work / "state.json").write_text(json.dumps(st))
    assert SUM.main(["--storage", str(storage), "--config", str(config)]) == 0
    res = json.loads((work / "summary/ptx_eval.json").read_text(encoding="utf8"))
    assert res["cases_not_done"] == 1 and res["usable"] is None
    (work / "state.json").write_text(saved)
    (work / "dev_cases.txt").write_text(NAME.removesuffix(".nii.gz") + "\n")     # ca dùng để sửa thuật toán: báo riêng
    assert SUM.main(["--storage", str(storage), "--config", str(config)]) == 0
    res = json.loads((work / "summary/ptx_eval.json").read_text(encoding="utf8"))
    assert len(res["positives"]["dev"]) == 1 and res["detect_frac_independent"] is None and res["usable"] is None
