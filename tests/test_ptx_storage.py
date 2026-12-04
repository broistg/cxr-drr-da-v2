"""Ràng buộc ổ đĩa và luồng từng ca của make_ptx_masks.py (tải giả, không mạng, không dữ liệu thật)."""
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drr_pipeline.masks import storage as S  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = _load("make_ptx_masks", ROOT / "scripts/make_ptx_masks.py")
PH = _load("ptx_phantom", ROOT / "tests/test_ptx_mask.py")


# ------------------------------------------------------------ storage

def test_atomic_write_leaves_no_tmp(tmp_path):
    p = S.atomic_write_json(tmp_path / "a" / "x.json", {"k": 1})
    assert json.loads(p.read_text()) == {"k": 1}
    assert not (tmp_path / "a" / "x.json.tmp").exists()


def test_atomic_write_failure_keeps_old_file(tmp_path, monkeypatch):
    p = S.atomic_write_json(tmp_path / "x.json", {"v": "cũ"})
    monkeypatch.setattr(S.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("giả lập sự cố")))
    with pytest.raises(OSError):
        S.atomic_write_json(p, {"v": "mới"})
    assert json.loads(p.read_text(encoding="utf8")) == {"v": "cũ"}
    assert not p.with_name("x.json.tmp").exists()


def test_require_free():
    assert S.require_free(".", 10, 5, usage=lambda p: 100) == 100
    with pytest.raises(S.DiskSpaceError):
        S.require_free(".", 96, 5, usage=lambda p: 100)


def test_safe_delete_only_owned_inside_workdir(tmp_path):
    work, other = tmp_path / "work", tmp_path / "user"
    work.mkdir(), other.mkdir()
    st = S.RunState(work)
    owned = work / "raw" / "a.bin"
    owned.parent.mkdir()
    owned.write_bytes(b"x" * 10)
    unowned = work / "b.bin"
    unowned.write_bytes(b"y")
    user = other / "c.bin"
    user.write_bytes(b"z")
    st.own(owned)
    with pytest.raises(ValueError):
        st.own(user)                                          # không thể đăng ký file ngoài work_dir
    r = S.safe_delete([owned, unowned, user, work / ".." / "user" / "c.bin"], st, dry_run=True, log=lambda *_: None)
    assert r["deleted"] == [str(owned)] and len(r["refused"]) == 3 and owned.exists()
    r = S.safe_delete([owned, unowned, user], st, log=lambda *_: None)
    assert not owned.exists() and unowned.exists() and user.exists()
    assert S.RunState(work).data["owned"] == []               # state đã lưu


# ------------------------------------------------------------ luồng từng ca

NAME = "train_1_a_1.nii.gz"


def _setup(tmp_path, user_has_ct=False, exclude_in_hu=False):
    import nibabel as nib
    hu, truth, _ = PH.phantom()
    remote = tmp_path / "remote"
    ct_rel, mask_rel = M.ct_rel(NAME), f"segmentations/{NAME}"
    (remote / ct_rel).parent.mkdir(parents=True)
    (remote / mask_rel).parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image((hu.astype(np.int32) + 8192).astype(np.uint16), np.eye(4)), str(remote / ct_rel))
    masks = np.zeros((2,) + hu.shape, np.uint8)
    masks[1] = truth
    nib.save(nib.Nifti1Image(masks, np.eye(4)), str(remote / mask_rel))

    def rec(rel):
        b = (remote / rel).read_bytes()
        return {"path": rel, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()}

    rex = tmp_path / "rex"
    sources = json.loads((ROOT / "configs/rex_sources.json").read_text())
    plan = {"sources": sources, "jobs": [{"volume_name": NAME, "split": "train", "ct": rec(ct_rel), "mask": rec(mask_rel),
                                          "channels": [{"sign": "pneumothorax", "finding_id": 1}]}]}
    (rex / "manifests").mkdir(parents=True)
    (rex / "manifests/rex_download_plan.json").write_text(json.dumps(plan))
    md = rex / "raw/ct-rate/dataset/metadata"
    md.mkdir(parents=True)
    (md / "meta.csv").write_text('VolumeName,XYSpacing,ZSpacing,RescaleSlope,RescaleIntercept\n'
                                 f'{NAME},"[2.0, 2.0]",2.0,1,-8192\n')
    if user_has_ct:
        dst = rex / "raw/ct-rate" / ct_rel
        dst.parent.mkdir(parents=True)
        shutil.copy(remote / ct_rel, dst)
    storage = tmp_path / "storage.yaml"
    storage.write_text(yaml.safe_dump({"data_root_default": str(tmp_path), "rex_root": str(rex),
                                       "work_dir": str(tmp_path / "work"), "min_free_gb": 0.0,
                                       "download_safety_factor": 1.5, "keep_raw": False}))
    p = PH.params()
    p["totalseg"]["exclude_in_hu"] = exclude_in_hu          # mặc định test: hu thuần numpy, không gọi TotalSegmentator thật
    config = tmp_path / "ptx.yaml"
    config.write_text(yaml.safe_dump(p))
    calls = []

    def fake_download(repo, path, repo_type, revision, local_dir):
        calls.append(path)
        dst = Path(local_dir) / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(remote / path, dst)
        return str(dst)

    args = ["--storage", str(storage), "--config", str(config)]
    return args, fake_download, calls, rex, tmp_path / "work", remote


def test_stream_one_case_downloads_validates_and_cleans(tmp_path, monkeypatch):
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    args, dl, calls, rex, work, remote = _setup(tmp_path)
    assert M.main(args + ["--dry-run"], download=dl) == 0
    assert calls == [] and not work.exists()                  # dry-run: không tải, không tạo gì
    assert M.main(args, download=dl) == 0
    assert len(calls) == 2
    st = json.loads((work / "state.json").read_text(encoding="utf8"))
    case = st["cases"][NAME]
    assert case["status"] == "done" and case["metrics"]["hu"]["dice"] > 0.7
    assert (work / "out/hu/labels" / NAME).exists() and not list(work.rglob("*.tmp"))
    assert not list((work / "raw").rglob("*.nii.gz"))         # CT/mask tải về đã xoá
    assert (remote / M.ct_rel(NAME)).exists()                 # nguồn không bị đụng
    calls.clear()
    assert M.main(args, download=dl) == 0 and calls == []     # chạy tiếp: ca đã xong được bỏ qua


def test_both_lung_sources_with_fake_totalsegmentator(tmp_path, monkeypatch):
    """TotalSegmentator giả: đọc bản HU tạm (kiểm spacing đúng), ghi mask nhu mô; tệp tạm bị xoá, mask giữ để chạy lại."""
    import nibabel as nib
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    args, dl, calls, rex, work, _ = _setup(tmp_path)
    seen = []

    def fake_ts(cmd, tmp_dir=None):
        inp, out = Path(cmd[cmd.index("-i") + 1]), Path(cmd[cmd.index("-o") + 1])
        img = nib.load(str(inp))
        seen.append(tuple(abs(float(x)) for x in np.diag(img.affine)[:3]))
        hu = np.asarray(img.dataobj)
        out.mkdir(parents=True, exist_ok=True)
        names = cmd[cmd.index("--roi_subset") + 1:cmd.index("-d")]
        for n in names:
            m = ((hu > -900) & (hu < -500)) if n.startswith("lung") else np.zeros(hu.shape, bool)
            nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine), str(out / f"{n}.nii.gz"))

    assert M.main(args + ["--lung-sources", "hu", "totalseg", "ts_envelope", "--png"], download=dl, run_ts=fake_ts) == 0
    assert seen == [(2.0, 2.0, 2.0)]
    m = json.loads((work / "state.json").read_text(encoding="utf8"))["cases"][NAME]["metrics"]
    assert m["hu"]["dice"] > 0.7 and m["totalseg"]["dice"] > 0.7
    case = json.loads((work / "state.json").read_text(encoding="utf8"))["cases"][NAME]
    assert "ts_envelope" in m and case["stage_coverage"]["hu"]["cavity"] == 100.0   # độ chính xác ts_envelope: test_ptx_mask.py (TS giả ở đây không phủ khoang tràn khí)
    assert (work / "diag" / (NAME.removesuffix(".nii.gz") + ".png")).exists()
    assert (work / "out/totalseg/labels" / NAME).exists()
    assert not list((work / "tmp").glob("*.nii.gz"))          # bản HU tạm đã xoá
    assert (work / "totalseg" / NAME.removesuffix(".nii.gz") / "trachea.nii.gz").exists()


def test_user_ct_used_in_place_and_never_deleted(tmp_path, monkeypatch):
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    args, dl, calls, rex, work, _ = _setup(tmp_path, user_has_ct=True)
    assert M.main(args, download=dl) == 0
    assert calls == [f"segmentations/{NAME}"]                 # chỉ tải mask
    assert (rex / "raw/ct-rate" / M.ct_rel(NAME)).exists()


def test_stops_before_download_when_disk_low(tmp_path, monkeypatch):
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    args, dl, calls, _, work, _ = _setup(tmp_path)
    monkeypatch.setattr(S, "free_bytes", lambda p: 1000)
    assert M.main(args, download=dl) == 3
    assert calls == []


def test_cleanup_removes_only_owned_partial_downloads(tmp_path, monkeypatch):
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    args, dl, calls, _, work, _ = _setup(tmp_path)
    st = S.RunState(work)
    partial = work / "raw/ct-rate/x.nii.gz"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"partial")
    st.own(partial)
    foreign = work / "raw/ct-rate/khong_phai_cua_pipeline.nii.gz"
    foreign.write_bytes(b"x")
    assert M.main(args + ["--cleanup", "--dry-run"]) == 0 and partial.exists()
    assert M.main(args + ["--cleanup"]) == 0
    assert not partial.exists() and foreign.exists()


def _fake_ts_writer(behaviour):
    """TotalSegmentator giả: ghi mask nhu mô; behaviour quyết định báo lỗi kiểu nào (giống WinError 32 của nnU-Net)."""
    import nibabel as nib
    calls = []

    def run(cmd, tmp_dir=None):
        calls.append(cmd)
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        (Path(tmp_dir) / "nnunet_tmp" ).mkdir(exist_ok=True)
        (Path(tmp_dir) / "nnunet_tmp" / "s01.nii.gz").write_bytes(b"left over")
        if behaviour == "fail_no_output" and len(calls) == 1:
            raise RuntimeError("PermissionError: [WinError 32]")
        inp, out = Path(cmd[cmd.index("-i") + 1]), Path(cmd[cmd.index("-o") + 1])
        img = nib.load(str(inp))
        hu = np.asarray(img.dataobj)
        out.mkdir(parents=True, exist_ok=True)
        for n in cmd[cmd.index("--roi_subset") + 1:cmd.index("-d")]:
            m = ((hu > -900) & (hu < -500)) if n.startswith("lung") else np.zeros(hu.shape, bool)
            nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine), str(out / f"{n}.nii.gz"))
        if behaviour == "fail_after_output":
            raise RuntimeError("PermissionError: [WinError 32]")
    return run, calls


@pytest.mark.parametrize("behaviour,n_calls", [("fail_after_output", 1), ("fail_no_output", 2)])
def test_totalseg_windows_cleanup_error_is_handled(tmp_path, monkeypatch, behaviour, n_calls):
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    args, dl, _, _, work, _ = _setup(tmp_path)
    run, calls = _fake_ts_writer(behaviour)
    assert M.main(args + ["--lung-sources", "hu", "totalseg"], download=dl, run_ts=run) == 0
    assert len(calls) == n_calls
    if n_calls == 2:
        assert calls[1][-4:] == ["-nr", "1", "-ns", "1"]
    stem = NAME.removesuffix(".nii.gz")
    assert (work / "totalseg" / stem / "_done.json").exists()
    assert not (work / "tmp" / f"ts_{stem}").exists()       # thư mục tạm riêng của ca đã dọn
    st = json.loads((work / "state.json").read_text(encoding="utf8"))
    assert st["cases"][NAME]["status"] == "done"


def test_hu_source_uses_totalseg_for_organ_exclusion_when_enabled(tmp_path, monkeypatch):
    """totalseg.exclude_in_hu: nguồn hu vẫn chạy TotalSegmentator (một lần/ca) để trừ đường thở/thực quản/dạ dày."""
    monkeypatch.delenv("DRR_DATA_ROOT", raising=False)
    args, dl, _, _, work, _ = _setup(tmp_path, exclude_in_hu=True)
    run, calls = _fake_ts_writer("ok")
    assert M.main(args, download=dl, run_ts=run) == 0
    assert len(calls) == 1
    recs = [json.loads(f.read_text(encoding="utf8")) for f in (work / "out").rglob("*.json")]
    diags = [r["diagnostics"]["hu"] for r in recs if "diagnostics" in r]
    assert diags and "trachea" in diags[0]["excluded_organs"]
    assert json.loads((work / "state.json").read_text(encoding="utf8"))["cases"][NAME]["metrics"]["hu"]["dice"] > 0.7
