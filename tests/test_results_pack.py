import json
import zipfile

import pytest

from drr_pipeline import results_pack as R


def _run(root, name, **args):
    d = root / "outputs/p1_t1" / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"run": name, "args": {"arm": "a0", "seed": 0, "splits": "C:\\x\\consolidation_Rm.yaml", **args}}))
    (d / "best.pt").write_bytes(b"w")
    (d / "predictions.csv").write_text("image_id,label\nabc,1\n")
    (d / "x.png").write_bytes(b"img")


def test_pack_default_excludes_sensitive_and_roundtrips(tmp_path):
    a, b = tmp_path / "A", tmp_path / "B"
    _run(a, "r1"); _run(a, "r2", seed=1)
    out = tmp_path / "pack.zip"
    r = R.pack([a / "outputs/p1_t1"], out, "an", base=a)
    names = set(zipfile.ZipFile(out).namelist())
    assert r["n_files"] == 2 and "outputs/p1_t1/r1/metrics.json" in names and not any(n.endswith((".pt", ".csv", ".png")) for n in names)
    m = R.merge([out], b)
    assert m["added"] == 2 and (b / "outputs/p1_t1/r2/metrics.json").exists() and not m["conflicts"]
    assert R.merge([out], b)["skipped_existing"] == 2                              # gộp lại: bỏ qua, không lỗi


def test_flags_include_weights_and_per_image(tmp_path):
    _run(tmp_path, "r1")
    out = tmp_path / "p.zip"
    R.pack([tmp_path / "outputs/p1_t1"], out, base=tmp_path, include_weights=True, include_per_image=True)
    names = zipfile.ZipFile(out).namelist()
    assert "outputs/p1_t1/r1/best.pt" in names and "outputs/p1_t1/r1/predictions.csv" in names and not any(n.endswith(".png") for n in names)


def test_conflict_hash_and_path_safety(tmp_path):
    a, b = tmp_path / "A", tmp_path / "B"
    _run(a, "r1"); _run(b, "r1", seed=7)                                           # cùng tên run, tham số khác
    out = tmp_path / "p.zip"
    R.pack([a / "outputs/p1_t1"], out, base=a)
    assert R.merge([out], b)["conflicts"] == ["outputs/p1_t1/r1/metrics.json"]
    _run(tmp_path / "C", "r1", splits="/home/u/consolidation_Rm.yaml")             # khác đường dẫn gốc, cùng tên tệp: không xung đột
    assert not R.merge([out], tmp_path / "C")["conflicts"]
    bad = tmp_path / "bad.zip"                                                     # sha sai và đường dẫn thoát
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("outputs/x/metrics.json", "{}")
        z.writestr("../evil.json", "{}")
        z.writestr("other/y.json", "{}")
        z.writestr(R.INFO, json.dumps({"files": {"outputs/x/metrics.json": "0" * 64, "../evil.json": "0" * 64, "other/y.json": "0" * 64}}))
    r = R.merge([bad], tmp_path / "D")
    assert r["bad_hash"] == ["outputs/x/metrics.json"] and len(r["rejected_paths"]) == 2 and not (tmp_path / "evil.json").exists()


def test_empty_pack_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        R.pack([tmp_path / "empty"], tmp_path / "e.zip", base=tmp_path)
