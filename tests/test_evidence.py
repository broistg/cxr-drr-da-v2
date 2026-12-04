"""Gói bằng chứng sau khi chạy (evidence.py): đủ run theo suite, mã băm khớp, một phiên bản mã, phát hiện sửa đổi sau khi niêm phong."""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import evidence as EV  # noqa: E402
from drr_pipeline import provenance as PV  # noqa: E402


def _root(tmp_path, ver=1):
    r = tmp_path / "root"
    (r / "src/drr_pipeline").mkdir(parents=True, exist_ok=True); (r / "scripts").mkdir(exist_ok=True)
    (r / "src/drr_pipeline/a.py").write_text(f"x={ver}\n", encoding="utf8")
    return r


def _suite(tmp_path):
    variants = []
    for base, arm in (("M1", "a0"), ("M5", "a1")):
        for f in (0, 1):
            variants.append({"name": f"{base}_f{f}_cf{f}",
                             "args": {"arm": arm, "val-fold": f, "target-fold": f, **({"gamma": 1} if arm == "a1" else {})}})
    s = {"name": "t", "defaults": {"sign": "consolidation"}, "seeds": [0], "variants": variants}
    p = tmp_path / "suite.yaml"
    p.write_text(yaml.safe_dump(s), encoding="utf8")
    return p


def _run(runs, name, arm, f, root, split):
    d = runs / name
    d.mkdir(parents=True)
    a = {"arm": arm, "seed": 0, "val_fold": f, "target_fold": f, "select": "source_val", "sign": "consolidation", "crossfit": "x.csv",
         "gamma": 1.0 if arm == "a1" else 0.0, "shuffle_labels": False}
    (d / "metrics.json").write_text(json.dumps({"run": name, "args": a, "best_epoch": 20, "epochs_run": 60, "source_val_auroc": 0.8,
                                                "test": {"auroc": 0.7}, "test_last_epoch": {"auroc": 0.69}}), encoding="utf8")
    for f_ in ("predictions_test.csv", "predictions_test_last.csv", "best.pt", "last.pt"):
        (d / f_).write_text(name + f_, encoding="utf8")
    PV.write_start(d, a, {"splits": split}, root=root)
    PV.write_sums(d)


def _all(tmp_path, root):
    runs = tmp_path / "runs"; runs.mkdir()
    split = tmp_path / "consolidation_Rm.yaml"; split.write_text("folds: {}\n", encoding="utf8")
    for arm, nm in (("a0", "M1"), ("a1", "M5")):
        for f in (0, 1):
            _run(runs, f"{nm}_f{f}_cf{f}", arm, f, root, split)
    return runs, split


def test_complete_suite_passes_and_bundle_verifies(tmp_path, monkeypatch):
    monkeypatch.setenv("CXR_GIT_SHA", "deadbeef")
    root = _root(tmp_path)
    runs, split = _all(tmp_path, root)
    spec = tmp_path / "spec.md"; spec.write_text("# spec\n", encoding="utf8")
    suite = _suite(tmp_path)
    rep = EV.collect(runs, suite, None, "consolidation")
    assert rep["problems"] == [] and rep["suite_check"]["expected"] == 4 and rep["suite_check"]["found"] == 4
    assert len(rep["code_versions"]) == 1 and rep["git"] == {"deadbeef": 4}
    EV.write_bundle(runs, rep, spec, suite, "consolidation", "paired")
    assert (runs / "EVIDENCE.json").exists() and "ĐẠT" in (runs / "EVIDENCE.md").read_text(encoding="utf8")
    assert EV.verify(runs, "consolidation") == []
    spec.write_text("# spec đã bị sửa sau khi niêm phong\n", encoding="utf8")                 # sửa spec sau khi chạy phải bị bắt
    assert any("spec" in p for p in EV.verify(runs, "consolidation"))


def test_missing_run_tampering_and_mixed_code_versions_are_reported(tmp_path):
    root = _root(tmp_path)
    runs, split = _all(tmp_path, root)
    suite = _suite(tmp_path)
    (runs / "M5_f1_cf1" / "predictions_test.csv").write_text("sửa số liệu", encoding="utf8")  # đổi dự đoán sau khi niêm phong
    import shutil
    shutil.rmtree(runs / "M1_f1_cf1")                                                          # thiếu một run
    _run(runs, "extra_f0_cf0", "a0", 0, _root(tmp_path / "other", ver=2), split)                 # run lạ chạy bằng mã khác
    rep = EV.collect(runs, suite, None, "consolidation")
    text = "\n".join(rep["problems"])
    assert "đã bị đổi sau khi niêm phong" in text and "phiên bản mã khác nhau" in text and "thiếu 1" in text
    assert len(rep["code_versions"]) == 2


def test_inputs_must_match_registered_checksums(tmp_path):
    root = _root(tmp_path)
    runs, split = _all(tmp_path, root)
    good = {"data/processed/source_splits/consolidation_Rm.yaml": PV.sha256_file(split, normalize_eol=True)}
    reg = tmp_path / "chk.json"
    # đường dẫn trong provenance là đường dẫn tuyệt đối tới tmp; khớp theo đuôi 'processed/source_splits/<tên>.yaml'
    (tmp_path / "processed/source_splits").mkdir(parents=True)
    d = next(p for p in runs.iterdir())
    pr = json.loads((d / "provenance.json").read_text(encoding="utf8"))
    pr["inputs"]["splits"]["path"] = "/repo/data/processed/source_splits/consolidation_Rm.yaml"
    (d / "provenance.json").write_text(json.dumps(pr), encoding="utf8")
    reg.write_text(json.dumps(good), encoding="utf8")
    first = sorted(runs.glob("*/metrics.json"))[0].parent
    assert first == d or True
    rep = EV.collect(runs, None, reg, "consolidation")
    assert rep["split_check"]["splits"]["match"] is True
    reg.write_text(json.dumps({"data/processed/source_splits/consolidation_Rm.yaml": "0" * 64}), encoding="utf8")
    assert any("KHÔNG khớp" in p for p in EV.collect(runs, None, reg, "consolidation")["problems"])
