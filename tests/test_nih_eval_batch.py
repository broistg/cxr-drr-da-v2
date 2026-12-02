import json

from drr_pipeline import nih_eval as N


def _run(root, name, sign="consolidation", best=True, **args):
    d = root / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"run": name, "args": {"sign": sign, **args}}))
    if best:
        (d / "best.pt").write_bytes(b"x")


def test_discover_runs(tmp_path):
    _run(tmp_path, "a0_f0_s0_n100", arm="a0")
    _run(tmp_path, "a0_f1_s0_nall", arm="a0")
    _run(tmp_path, "eff_f0", sign="pleural_effusion")
    _run(tmp_path, "nobest", best=False)
    (tmp_path / "junk").mkdir()
    assert N.discover_runs(tmp_path, "consolidation") == ["a0_f0_s0_n100", "a0_f1_s0_nall"]
    assert N.discover_runs(tmp_path, "consolidation", "_n100") == ["a0_f0_s0_n100"]
    assert N.discover_runs(tmp_path, "pleural_effusion") == ["eff_f0"]


def test_summary_rows(tmp_path):
    root, res = tmp_path / "runs", tmp_path / "nih"
    res.mkdir()
    _run(root, "r1", arm="a0", splits="x/consolidation_Rm.yaml", val_fold=2, seed=1, max_train_cases=100)
    p = {"auroc": 0.61, "auroc_weighted": 0.6, "auroc_PA": 0.55, "auroc_AP": 0.63}
    ci = {k: (v - 0.05, v + 0.05) for k, v in p.items()}
    c = {"all": {}, "PA": {"pos_patients": 40}, "AP": {"pos_patients": 90}}
    (res / "r1.json").write_text(json.dumps({"point": p, "ci95": ci, "counts": c}))
    (res / "_summary.json").write_text("{}")                                       # tệp bắt đầu bằng _ bị bỏ qua
    rows = N.summary_rows(res, root)
    assert len(rows) == 1 and rows[0]["run"] == "r1" and rows[0]["splits"] == "consolidation_Rm" and rows[0]["val_fold"] == 2
    assert rows[0]["auroc"] == 0.61 and rows[0]["pos_patients_AP"] == 90 and set(rows[0]) == set(N.SUMMARY_COLS)
