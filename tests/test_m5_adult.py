import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from drr_pipeline import m5_adult as A
from drr_pipeline import nih_target as NT
from drr_pipeline import suite as S

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("summarize_m5_adult", ROOT / "scripts/summarize_m5_adult.py")
SM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SM)


def _data(d, n_pat=250):
    rng, rows = np.random.default_rng(0), []
    for p in range(n_pat):
        for k in range(2):
            rows.append({"image": f"{p}_{k}.png", "patient_id": str(p), "age": 20 + p % 60, "sex": "F" if p % 2 else "M", "view": "PA" if k else "AP",
                         "consolidation": "positive" if p % 3 == 0 else "negative", "fold": p % 5})
    d.mkdir(parents=True)
    with open(d / "manifest.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    perm = rng.permutation(len(rows))                         # cache khác thứ tự manifest
    np.savez(d / "x256.npz", x=np.stack([np.full((4, 4), i % 251, np.uint8) for i in perm]), names=np.array([rows[i]["image"] for i in perm]))
    return d / "manifest.csv", rows


def test_target_split_is_patient_disjoint_unlabelled_and_aligned(tmp_path):
    man, rows = _data(tmp_path / "n")
    t = NT.load(man, "consolidation", 2)
    ev = {r["image"] for r in rows if r["fold"] == 2}
    assert set(t["ids"]) == ev and len(t["x_pool"]) == len(rows) - len(ev)
    assert "y_pool" not in t                                  # nhãn pool không bao giờ ra khỏi hàm
    at = {r["image"]: i for i, r in enumerate(rows)}
    assert all(t["x_eval"][k][0, 0] == at[n] % 251 for k, n in enumerate(t["ids"]))
    al = NT.load(man, "consolidation", "all")
    assert len(al["ids"]) == len(rows) and len(al["x_pool"]) == 0
    with pytest.raises(ValueError):
        NT.load(man, "consolidation", 9)


def test_target_split_refuses_patient_leak(tmp_path):
    man, _ = _data(tmp_path / "n")
    t = man.read_text(encoding="utf8").splitlines()
    t[1] = t[1].rsplit(",", 1)[0] + ",4"
    man.write_text("\n".join(t) + "\n", encoding="utf8")
    with pytest.raises(ValueError):
        NT.load(man, "consolidation", 0)


def test_suite_pairs_folds_and_counts():
    jobs = S.expand(S.load_suite(ROOT / "configs/suites/p1_m5_adult.yaml"))
    n = {}
    for j in jobs:
        g = lambda k, fl=j["flags"]: fl[fl.index(k) + 1]      # noqa: E731
        name = j["variant"].rsplit("_", 1)[0]
        n[name] = n.get(name, 0) + 1
        assert g("--epochs") == "30" and "--patience" not in j["flags"]
        if g("--arm") == "a1":
            assert int(g("--val-fold")) == int(g("--target-fold")) % 4
    assert n == {"m1": 12, "m5": 15, "m5c": 15, "null_m5": 15}


def _d(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


def test_verdict_rules():
    up, flat = {0: .05, 1: .05, 2: .04, 3: .0}, {0: .05, 1: .05, 2: .0, 3: .0}
    ok = dict(real_null=_d(.3, .2, .4), null_m5=.5, d_c=_d(.04, .01, .07))
    assert A.verdict(False, None, None).startswith("dừng")
    assert A.verdict(True, _d(.0, -.02, .02), flat) == "không có hiệu quả"
    assert A.verdict(True, _d(-.05, -.08, -.02), flat) == "có hại"
    assert A.verdict(True, _d(.05, .02, .08), up).startswith("chưa hoàn tất")
    assert A.verdict(True, _d(.05, .02, .08), up, **ok) == "có hiệu quả, LMMD là nguyên nhân"
    assert A.verdict(True, _d(.05, .02, .08), up, **{**ok, "d_c": _d(.01, -.02, .04)}).endswith("BatchNorm")
    assert A.verdict(True, _d(.05, .02, .08), flat, **ok) == "không kết luận"
    assert A.verdict(True, _d(.05, .02, .08), up, **{**ok, "null_m5": .65}).startswith("không đọc")


def _run(root, rows, name, args, strength, rng, n_ep=30):
    d = root / name
    d.mkdir(parents=True)
    for fn in ("predictions_test.csv", "predictions_test_last.csv"):
        with open(d / fn, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f); w.writerow(["image_id", "role", "label", "score"])
            for r in rows:
                if args["target_fold"] in ("all", r["fold"]):
                    y = r["consolidation"] == "positive"
                    w.writerow([r["image"], r["consolidation"], int(y), strength * y + rng.normal()])
    (d / "metrics.json").write_text(json.dumps({"args": {"nih_target": "x", "shuffle_labels": False, **args}, "epochs": 30, "epochs_run": n_ep,
                                                "history": [{"target_pseudo_pos_rate": .3}]}), encoding="utf8")


def test_summary_end_to_end_and_partial(tmp_path):
    man, _ = _data(tmp_path / "n")
    rows = SM.N.select(SM.N.read_manifest(man), "consolidation")
    rng, root = np.random.default_rng(1), tmp_path / "runs"
    for f in range(4):
        for s in range(3):
            _run(root, rows, f"m1_{f}_{s}", {"arm": "a0", "val_fold": f, "seed": s, "target_fold": "all", "gamma": 1.0}, 1.0, rng)
    cells, _ = SM.collect(root, rows, "predictions_test_last.csv")
    assert A.complete(cells, "M1")
    assert SM.analyse(rows, "consolidation", cells, 50)["verdict"].startswith("cổng bước 1 ĐẠT")
    for v, g, k, sh in (("m5", 1.0, 3.0, False), ("m5c", 0.0, 1.0, False), ("null", 1.0, 0.0, True)):
        for t in range(5):
            for s in range(3):
                _run(root, rows, f"{v}_{t}_{s}", {"arm": "a1", "val_fold": t % 4, "seed": s, "target_fold": t, "gamma": g, "shuffle_labels": sh}, k, rng)
        cells, _ = SM.collect(root, rows, "predictions_test_last.csv")
        r = SM.analyse(rows, "consolidation", cells, 50)
        if v != "null":
            assert r["verdict"].startswith("chưa hoàn tất")
    assert r["verdict"] == "có hiệu quả, LMMD là nguyên nhân"
    _run(root, rows, "short", {"arm": "a1", "val_fold": 0, "seed": 9, "target_fold": 0, "gamma": 1.0}, 1, rng, n_ep=22)
    with pytest.raises(SystemExit):
        SM.collect(root, rows, "predictions_test_last.csv")
