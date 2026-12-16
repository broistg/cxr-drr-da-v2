import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from drr_pipeline import k1, m7, m8, m8_io as IO, target_crossfit as TC


@pytest.fixture
def planning_data():
    # Permuted manifest order intentionally differs from lexical image ID order.
    ids = [f"im{i:04d}" for i in np.random.default_rng(81).permutation(1250)]
    rows = [dict(image_id=i, split="train_target", role="wrong_legacy_role") for i in ids]
    annotations = {i: {"Consolidation"} if int(i[2:]) % 5 == 0 else {"No finding"} for i in ids}
    folds = {i: int(i[2:]) // 250 for i in ids}
    return rows, folds, annotations, ["Consolidation"]


def test_plans_exact_k1_selection_and_disjoint_nested(planning_data):
    plans = m8.build_plans(*planning_data)
    assert len(plans) == 15
    for p in plans:
        split = TC.split_for_fold(*planning_data, p["k"], seed=k1.SPLIT_SEED)
        train = split["train_labeled"]
        y = np.array([r["role"] == "positive" for r in train])
        last = set()
        for K in m8.KS:
            label = str(K)
            entry = p["labeled"][label]
            idx = k1.select_labeled(y, p["k"], p["s"], K)
            assert entry["ids"] == [train[i]["image_id"] for i in idx]
            assert last <= set(entry["ids"])
            assert sum(entry["y"]) * 4 == len(entry["ids"])
            assert not set(entry["ids"]) & (set(p["eval_ids"]) | set(p["val_ids"]))
            last = set(entry["ids"])
    y = plans[0]["labeled"]["20"]["y"]
    null = m8.null_labels(y, 0, 0)
    assert null.sum() == sum(y) and not np.array_equal(null, y)
    np.testing.assert_array_equal(null, np.random.default_rng([20261213, 0, 0, 20]).permutation(y))


def test_logreg_fit_scaler_uses_only_training_and_default_api_unchanged():
    rng = np.random.default_rng(7)
    tr = rng.normal(size=(80, 12)).astype(np.float32)
    ev = rng.normal(100, 4, size=(15, 12)).astype(np.float32)
    y = np.array([1] * 20 + [0] * 60)
    scores, fit, error = m8.fit_probe(tr, y, ev, ev[:5])
    expected = k1.logreg_scores(tr, y, [ev, ev[:5]])
    np.testing.assert_allclose(fit["mu"], tr.astype(float).mean(0))
    np.testing.assert_allclose(fit["sd"], tr.astype(float).std(0) + 1e-6)
    for a, b in zip(scores, expected):
        np.testing.assert_array_equal(a, b)
    assert error < 1e-5


def test_real_feature_dimension_solver_converges():
    x = np.random.default_rng(4).normal(size=(85, 1536)).astype(np.float32)
    _, _, error = m8.fit_probe(x[:80], [1]*20 + [0]*60, x[80:], x[80:])
    assert error < 1e-5


def test_nonconvergence_is_rejected(monkeypatch):
    def bad(x, y, te, **kw):
        return [np.zeros(len(t)) for t in te], dict(mu=np.zeros(x.shape[1]), sd=np.ones(x.shape[1]),
                                                 w=np.ones(x.shape[1]) * 100, b=0)
    monkeypatch.setattr(k1, "logreg_scores", bad)
    with pytest.raises(ValueError, match="hội tụ"):
        m8.fit_probe(np.ones((8, 3), np.float32), [1, 1, 0, 0, 0, 0, 0, 0], np.ones((2, 3), np.float32), np.ones((2, 3), np.float32))


def make_cells():
    cells = []
    rng = np.random.default_rng(1)
    for k in m8.FOLDS:
        for s in m8.SEEDS:
            y = np.array([1]*8 + [0]*24)
            cells.append(dict(k=k, s=s, ids=np.array([f"{k}_{i}" for i in range(len(y))]), y=y,
                              scores={c: rng.normal(size=len(y)) + y*.4 for c in m8.COLUMNS}))
    return cells


def test_bootstrap_matches_k1_and_uses_mean_cells():
    cells = make_cells()
    result = m8.summarize(cells, n_boot=50)
    expected = k1.paired_delta(cells, "R_20", "Rnull_20", 50, 0)
    np.testing.assert_allclose(result["R20_minus_null"]["ci95"], [expected["lo"], expected["hi"]])
    assert result["n_fits"] == 75
    assert result["table"]["R_20"]["auroc"] == np.mean([m7.point_metrics(c["y"], c["scores"]["R_20"])["auroc"] for c in cells])
    assert result == m8.summarize(list(reversed(cells)), n_boot=50)
    assert not result["full_spec_complete"]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "labels", "ids", "nonfinite"])
def test_incomplete_or_misaligned_cells_rejected(problem):
    cells = make_cells()
    if problem == "missing":
        cells.pop()
    elif problem == "duplicate":
        cells[-1] = cells[0]
    elif problem == "labels":
        cells[1]["y"][0] = 0
    elif problem == "ids":
        cells[1]["ids"] = cells[1]["ids"][::-1]
    else:
        cells[0]["scores"]["R_20"][0] = np.nan
    with pytest.raises(ValueError):
        m8.validate_cells(cells)


def test_cell_feature_id_alignment_and_verified_resume(tmp_path, planning_data):
    plan = m8.build_plans(*planning_data)[0]
    ids = sorted(r["image_id"] for r in planning_data[0])
    x = np.random.default_rng(4).normal(size=(len(ids), 8)).astype(np.float32)
    cell, val, fits, stats = m8.fit_cell(plan, ids, x)
    reverse, _, _, _ = m8.fit_cell(plan, ids[::-1], x[::-1])
    for c in m8.COLUMNS:
        np.testing.assert_array_equal(cell["scores"][c], reverse["scores"][c])
    assert IO.load_cell(tmp_path, plan) is None
    IO.save_cell(tmp_path, plan, cell, val, fits, stats)
    loaded = IO.load_cell(tmp_path, plan)
    for c in m8.COLUMNS:
        np.testing.assert_array_equal(cell["scores"][c], loaded["scores"][c])
    assert np.array_equal(fits["R_20"]["mu"], fits["Rnull_20"]["mu"])
    (tmp_path / "predictions.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="thay đổi"):
        IO.load_cell(tmp_path, plan)


def test_feature_cache_resume_hash_identity_and_interruption(tmp_path):
    rows = []
    (tmp_path / "images/train_target").mkdir(parents=True)
    for i in range(5):
        path = tmp_path / f"images/train_target/{i}.png"
        Image.new("L", (256, 256), i + 30).save(path)
        rows.append(dict(image_id=str(i), split="train_target", png_sha256=m7.sha256(path)))
    calls = []
    class Dummy:
        def encode(self, image):
            calls.append(1)
            if len(calls) == 4:
                raise KeyboardInterrupt()
            return np.full((1, 1536), image.getpixel((0, 0))[0], np.float32)
    cache = tmp_path / "cache"
    identity = dict(precision="fp32", revision="fixed")
    with pytest.raises(KeyboardInterrupt):
        IO.feature_chunks(cache, rows, tmp_path / "images", Dummy, identity, chunk_size=2)
    assert (cache / "chunk_000000.json").exists()
    assert not (cache / "chunk_000002.json").exists()
    start = len(calls)
    x = IO.feature_chunks(cache, rows, tmp_path / "images", Dummy, identity, chunk_size=2)
    assert len(calls) - start == 3  # Only unfinished chunks rerun.
    np.testing.assert_array_equal(x[:, 0], np.arange(30, 35))
    IO.feature_chunks(cache, rows, tmp_path / "images", lambda: pytest.fail("encoder must not load"), identity, chunk_size=2)
    with pytest.raises(ValueError, match="đã đổi"):
        IO.feature_chunks(cache, rows, tmp_path / "images", Dummy, dict(precision="fp16"), chunk_size=2)
    (cache / "chunk_000000.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Cache hỏng"):
        IO.feature_chunks(cache, rows, tmp_path / "images", Dummy, identity, chunk_size=2)


def test_cache_rejects_concurrent_writer(tmp_path):
    with IO.locked(tmp_path):
        with pytest.raises(RuntimeError, match="tiến trình khác"):
            with IO.locked(tmp_path):
                pass


def runner_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_m8", root / "scripts/run_m8.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner, root


def test_runner_frozen_config():
    runner, root = runner_module()
    assert runner.read_config(root / "configs/m8.yaml")["K"] == [10, 20, 40, "all"]
    with pytest.raises(SystemExit) as error:
        runner.main(["--smoke-test", "0"])
    assert error.value.code == 2


def test_runner_full_orchestration_resume_and_separate_smoke(tmp_path, planning_data, monkeypatch):
    """Exercise all 75 synthetic fits and output bookkeeping without reading real labels/models."""
    from types import SimpleNamespace
    runner, root = runner_module()
    plans = m8.build_plans(*planning_data)
    rows = [dict(image_id=r["image_id"], split="train_target") for r in planning_data[0]]
    features = np.random.default_rng(9).normal(size=(len(rows), 8)).astype(np.float32)
    audit = dict(inputs=[], warning=False, n_pos_with_dup=0, n_pos=250)
    monkeypatch.setattr(runner, "inputs", lambda a: (rows, plans, audit))
    monkeypatch.setattr(runner, "verify_lock", lambda p: {"model": "fake_test_model"})
    monkeypatch.setattr(IO, "feature_chunks", lambda *args, **kwargs: features[:len(args[1])])
    summarize = m8.summarize
    monkeypatch.setattr(m8, "summarize", lambda cells: summarize(cells, n_boot=30))
    (tmp_path / "manifest.csv").write_text("test fixture only")
    a = SimpleNamespace(config=root / "configs/m8.yaml", prepare_model=False, dry_run=False,
        vindr_dir=tmp_path, annotations_train=tmp_path / "manifest.csv", annotations_test=tmp_path / "manifest.csv",
        crossfit=tmp_path / "manifest.csv", model_dir=tmp_path / "model", device="cpu", smoke_test=None,
        out_dir=tmp_path / "run", feature_dir=tmp_path / "features")
    runner.run(a)
    status = json.loads((a.out_dir / "status.json").read_text())
    assert status["state"] == "R_and_null_complete" and status["n_fits"] == 75
    assert len(list(a.out_dir.glob("cell_*/complete.json"))) == 15
    assert (a.out_dir / "REPORT.md").exists()
    monkeypatch.setattr(m8, "fit_cell", lambda *args: pytest.fail("completed fits must not rerun"))
    runner.run(a)
    a.smoke_test, a.out_dir = 2, tmp_path / "smoke"
    runner.run(a)
    assert json.loads((a.out_dir / "status.json").read_text())["state"] == "smoke_complete"
    assert not (a.out_dir / "metrics.json").exists()
