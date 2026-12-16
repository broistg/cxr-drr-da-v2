import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from drr_pipeline import m7 as M
from drr_pipeline.biomedclip_m7 import MODEL, MODEL_REVISION, TEXT_MODEL, TEXT_REVISION, WEIGHTS, verify_lock


def write_csv(path, columns, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def data(tmp_path):
    # Deliberately incorrect legacy role: M7 must derive labels from annotations.
    rows = [dict(image_id=i, split="test" if i.startswith("t") else "train_target", role="negative")
            for i in ["a", "b", "tp", "tn", "other"]]
    write_csv(tmp_path / "manifest.csv", ["image_id", "split", "role"], rows)
    annotations = {"a": ["Consolidation", "Other"], "b": ["No finding"], "tp": ["Consolidation"],
                   "tn": ["No finding"], "other": ["Other"]}
    for split in ["train", "test"]:
        rs = [dict(image_id=i, class_name=c) for i, cc in annotations.items()
              if i.startswith("t") == (split == "test") for c in cc]
        write_csv(tmp_path / f"{split}.csv", ["image_id", "class_name"], rs)
    folds = [dict(image_id=r["image_id"], orig_split=r["split"], fold=int(r["split"] == "test")) for r in rows]
    write_csv(tmp_path / "crossfit.csv", ["image_id", "orig_split", "fold"], folds)
    for r in rows:
        p = tmp_path / r["split"] / f"{r['image_id']}.png"
        p.parent.mkdir(exist_ok=True)
        Image.new("L", (256, 256), 70).save(p)
    return tmp_path


def get_cohort(root, expected_hash=None):
    return M.cohort(root, root / "train.csv", root / "test.csv", root / "crossfit.csv",
                    expected_hash or M.sha256(root / "crossfit.csv", True), ["Consolidation"], 2, 2, 2)


def test_cohort_relabels_legacy_roles_and_excludes_other(data):
    rows = get_cohort(data)
    assert {r["image_id"]: r["y_true"] for r in rows} == {"a": 1, "b": 0, "tp": 1, "tn": 0}
    assert {r["fold"] for r in rows} == {0, 1}


def test_checksum_normalizes_crlf_but_rejects_changes(data):
    p = data / "crossfit.csv"
    expected = M.sha256(p, True)
    p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    assert len(get_cohort(data, expected)) == 4
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Checksum"):
        get_cohort(data, expected)


@pytest.mark.parametrize("problem", ["duplicate", "missing_id", "missing_png", "wrong_split", "bad_png", "same_count_wrong_id"])
def test_cohort_rejects_incomplete_or_misaligned_data(data, problem):
    p = data / "manifest.csv"
    rows = M.read_unique_csv(p, ["image_id", "split"])
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "missing_id":
        rows = rows[1:]
    elif problem == "wrong_split":
        rows[0]["split"] = "test"
    elif problem == "same_count_wrong_id":
        rows[0]["image_id"] = "replacement"
    elif problem == "missing_png":
        (data / "train_target/a.png").unlink()
    elif problem == "bad_png":
        Image.new("L", (224, 224)).save(data / "train_target/a.png")
    write_csv(p, ["image_id", "split", "role"], rows)
    with pytest.raises((ValueError, FileNotFoundError)):
        get_cohort(data)


def test_crossfit_cannot_drop_an_eligible_id(data):
    p = data / "crossfit.csv"
    rows = M.read_unique_csv(p, ["image_id", "fold", "orig_split"])[1:]
    write_csv(p, ["image_id", "fold", "orig_split"], rows)
    with pytest.raises(ValueError, match="thiếu fold hoặc ID"):
        get_cohort(data)


def test_image_changed_after_preflight_is_rejected(data):
    row = get_cohort(data)[0]
    p = data / row["split"] / f"{row['image_id']}.png"
    Image.new("L", (256, 256), 71).save(p)
    with pytest.raises(ValueError, match="thay đổi"):
        M.read_image(p, row["png_sha256"])


def test_cosine_direction_scale_and_invalid_vectors():
    pos, neg = np.array([[1., 0.]]), np.array([[0., 2.]])
    np.testing.assert_allclose(M.checked_scores(np.array([[3., 0.], [0., 4.], [1., 1.]]), pos, neg), [1., -1., 0.], atol=1e-10)
    for bad in [np.zeros((1, 2)), np.array([[np.nan, 1]]), np.array([[np.inf, 0]])]:
        with pytest.raises(ValueError):
            M.checked_scores(bad, pos, neg)


def test_ap_ties_order_invariant_and_bootstrap_valid_count():
    assert M.average_precision([1, 0], [.5, .5]) == .5
    assert M.average_precision([0, 1], [.5, .5]) == .5
    rows = [dict(y_true=1, fold=0), dict(y_true=0, fold=0)]
    a = M.evaluate(rows, [1., 0.], 1000, 0)
    assert a == M.evaluate(rows, [1., 0.], 1000, 0)
    assert a["pooled"]["auroc"] == a["pooled"]["ap"] == 1
    assert a["pooled"]["auroc_ci95"] == [1., 1.]
    assert 0 < a["bootstrap"]["valid"] < 1000
    with pytest.raises(ValueError):
        M.evaluate(rows, [1.])


def test_model_lock_rejects_tampering_and_extra_weights(tmp_path):
    files = [f"model/{WEIGHTS}", "model/open_clip_config.json", "text/config.json", "text/vocab.txt"]
    for name in files:
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("test")
    lock = dict(model_repo=MODEL, model_revision=MODEL_REVISION, text_repo=TEXT_MODEL, text_revision=TEXT_REVISION,
                files={name: M.sha256(tmp_path / name) for name in files})
    M.write_json(tmp_path / "model_lock.json", lock)
    assert verify_lock(tmp_path) == lock
    extra = tmp_path / "model/other.safetensors"
    extra.write_text("other")
    with pytest.raises(ValueError, match="ngoài lock"):
        verify_lock(tmp_path)
    extra.unlink()
    (tmp_path / files[0]).write_text("changed")
    with pytest.raises(ValueError, match="lệch hash"):
        verify_lock(tmp_path)


def runner():
    spec = importlib.util.spec_from_file_location("run_m7_test", Path(__file__).resolve().parents[1] / "scripts/run_m7.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_smoke_and_full_output_are_separate(data, monkeypatch):
    R = runner()
    rows = get_cohort(data)
    monkeypatch.setattr(R.M, "cohort", lambda *args, **kwargs: rows)
    model_dir = data / "checkpoint"
    model_dir.mkdir()
    (model_dir / "model_lock.json").write_text("{}")

    class FakeEncoder:
        lock = {"test_double": True}
        preprocess_config = {}
        preprocess = "test_double"
        def __init__(self, *args):
            pass
        def encode_text(self, texts):
            return np.eye(2, dtype=np.float32)
        def encode_image(self, im):
            return np.array([[1., 2.]], dtype=np.float32)

    monkeypatch.setattr(R, "Encoder", FakeEncoder)
    base = ["--vindr-dir", str(data), "--crossfit", str(data / "crossfit.csv"), "--device", "cpu",
            "--annotations-train", str(data / "train.csv"), "--annotations-test", str(data / "test.csv"),
            "--model-dir", str(model_dir)]
    smoke, full = data / "smoke", data / "full"
    assert R.main(base + ["--smoke-test", "2", "--out-dir", str(smoke)]) == 0
    assert not (smoke / "metrics.json").exists()
    assert not (smoke / "predictions.csv").exists()
    assert json.loads((smoke / "smoke.json").read_text())["n"] == 2
    assert R.main(base + ["--out-dir", str(full)]) == 0
    metrics = json.loads((full / "metrics.json").read_text())
    assert metrics["pooled"]["n"] == 4
    assert metrics["pooled"]["ap"] == .5
    assert not metrics["full_spec_comparisons_complete"]
    assert len(M.read_unique_csv(full / "predictions.csv", ["image_id", "fold", "y_true", "score"])) == 4
    before = (full / "predictions.csv").read_bytes()
    assert R.main(base + ["--out-dir", str(full)]) == 1
    assert (full / "predictions.csv").read_bytes() == before


def test_dry_run_never_downloads_or_loads_model(data, monkeypatch):
    R = runner()
    rows = get_cohort(data)
    monkeypatch.setattr(R.M, "cohort", lambda *args, **kwargs: rows)
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run must not load/download a model")
    monkeypatch.setattr(R, "Encoder", forbidden)
    monkeypatch.setattr(R, "prepare_model", forbidden)
    assert R.main(["--dry-run", "--model-dir", str(data / "absent")]) == 0
    assert not (data / "absent").exists()


def test_zero_smoke_is_not_accidentally_a_full_run():
    with pytest.raises(SystemExit) as e:
        runner().main(["--smoke-test", "0"])
    assert e.value.code == 2


def test_failed_inference_does_not_publish_metrics(data, monkeypatch):
    R = runner()
    rows = get_cohort(data)
    monkeypatch.setattr(R.M, "cohort", lambda *args, **kwargs: rows)
    model = data / "model"
    model.mkdir()
    (model / "model_lock.json").write_text("{}")
    def broken(*args, **kwargs):
        raise RuntimeError("failed to load model")
    monkeypatch.setattr(R, "Encoder", broken)
    out = data / "failed_run"
    assert R.main(["--model-dir", str(model), "--device", "cpu", "--out-dir", str(out)]) == 1
    assert not (out / "metrics.json").exists()
    assert json.loads((out / "status.json").read_text())["state"] == "failed"
