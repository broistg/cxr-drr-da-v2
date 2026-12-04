"""Suite M1/M5/M5c/B1 (make_lmmd_suite.py) và bảng tổng hợp (lmmd_summary.py); không cần torch."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import lmmd_summary as LS  # noqa: E402
from drr_pipeline import suite as S  # noqa: E402

spec = importlib.util.spec_from_file_location("mls", ROOT / "scripts/make_lmmd_suite.py")
MLS = importlib.util.module_from_spec(spec); spec.loader.exec_module(MLS)


def test_suite_flags_match_method_definitions(tmp_path):
    s = MLS.build_suite("consolidation", "Rm", "paired")
    p = tmp_path / "s.yaml"
    import yaml
    p.write_text(yaml.safe_dump(s, allow_unicode=True), encoding="utf8")
    jobs = S.expand(S.load_suite(p))
    assert len(jobs) == 4 * 5 * 3                                       # 4 biến thể × 5 fold đích × 3 seed
    def opts(f):                                                        # {--cờ: giá trị} (cờ trần -> True)
        out, k = {}, None
        for t in f:
            if t.startswith("--"):
                k = t; out[k] = True
            elif k:
                out[k] = t if out[k] is True else f"{out[k]} {t}"
        return out
    flags = {j["variant"]: opts(j["flags"]) for j in jobs}
    m5, m5c, b1 = flags["M5_f0_cf0"], flags["M5c_f1_cf1"], flags["B1_f0_cf4"]
    assert (m5["--arm"], m5["--gamma"], m5["--warmup-epochs"]) == ("a1", "1", "10")
    assert (m5c["--arm"], m5c["--gamma"], m5c["--warmup-epochs"]) == ("a1", "0", "10")
    assert b1["--shuffle-labels"] is True and (b1["--val-fold"], b1["--target-fold"]) == ("0", "4")
    assert "--gamma" not in flags["M1_f0_cf0"] and "--shuffle-labels" not in flags["M1_f0_cf0"]
    assert all(f["--select"] == "source_val" and f["--sign"] == "consolidation" for f in flags.values())
    assert len(MLS.build_suite("consolidation", "Rm", "full", only=["M5"])["variants"]) == 20


def _fake_run(d: Path, name, args, ids, y, s):
    (d / name).mkdir(parents=True)
    (d / name / "metrics.json").write_text(json.dumps({"run": name, "args": args}), encoding="utf8")
    with open(d / name / "predictions_test.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(["image_id", "role", "label", "score"])
        for i, yy, ss in zip(ids, y, s):
            w.writerow([i, "positive" if yy else "negative", yy, ss])


def test_summary_pools_target_folds_and_pairs_with_m1(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    ids, y = [f"im{i}" for i in range(n)], rng.integers(0, 2, n)
    fold = np.arange(n) % 5
    for v, args, strength in (("m1", {"arm": "a0"}, 0.5), ("m5", {"arm": "a1", "gamma": 1.0}, 1.5),
                              ("m5c", {"arm": "a1", "gamma": 0.0}, 0.5), ("b1", {"arm": "a0", "shuffle_labels": True}, 0.0)):
        for seed in range(2):
            for t in range(5):
                m = fold == t
                s = strength * y[m] + rng.standard_normal(m.sum())
                a = {**args, "seed": seed, "val_fold": t % 4, "target_fold": t, "select": "source_val", "sign": "consolidation",
                     "crossfit": "x.csv", "warmup_epochs": 10}
                _fake_run(tmp_path, f"{v}_s{seed}_cf{t}", a, [ids[i] for i in np.where(m)[0]], y[m], s)
    res = LS.summarize(LS.read_runs(tmp_path, "consolidation"), "paired", n_boot=200)
    V = res["variants"]
    assert res["n_images"] == n and set(V) == {"M1", "M5", "M5c", "B1"} and V["M1"]["n_rep"] == 2
    assert V["M5"]["delta_vs_M1"]["lo"] > 0 and V["M5"]["folds_ge_min_delta"] >= 4
    assert V["M1"]["real_minus_null"]["diff"] > 0 and abs(V["B1"]["mean"] - 0.5) < 0.1
    assert "| M5 |" in LS.to_markdown(res)


def test_suite_reads_drr_cache_where_sync_pull_writes_it():
    s = MLS.build_suite("consolidation", "Rm", "paired")
    assert s["defaults"]["drr-out"] == "data/processed/drr/consolidation"   # sync_drr_hf.py pull: data/processed/drr/<dấu hiệu>/cache/...
    assert MLS.build_suite("x", "Rm", "paired", drr_out="d")["defaults"]["drr-out"] == "d"


def test_summary_m5_vs_m5c_and_pseudo_collapse(tmp_path):
    rng = np.random.default_rng(1)
    n = 150
    ids, y = [f"im{i}" for i in range(n)], rng.integers(0, 2, n)
    fold = np.arange(n) % 5
    for v, args, strength, pseudo in (("m1", {"arm": "a0"}, 0.5, None), ("m5", {"arm": "a1", "gamma": 1.0}, 1.5, 0.995),
                                      ("m5c", {"arm": "a1", "gamma": 0.0}, 0.5, 0.4)):
        for seed in range(2):
            for t in range(5):
                m = fold == t
                a = {**args, "seed": seed, "val_fold": t % 4, "target_fold": t, "select": "source_val", "sign": "consolidation",
                     "crossfit": "x.csv", "warmup_epochs": 10}
                name = f"{v}_s{seed}_cf{t}"
                _fake_run(tmp_path, name, a, [ids[i] for i in np.where(m)[0]], y[m], strength * y[m] + rng.standard_normal(m.sum()))
                mp = tmp_path / name / "metrics.json"
                res = json.loads(mp.read_text(encoding="utf8"))
                res.update(best_epoch=12 + t, epochs=60, history=[{"epoch": 12 + t, "target_pseudo_pos_rate": pseudo}] if pseudo else [])
                mp.write_text(json.dumps(res), encoding="utf8")
    res = LS.summarize(LS.read_runs(tmp_path, "consolidation"), "paired", n_boot=200)
    d = res["m5_minus_m5c"]
    assert d["lo"] > 0 and len(d["delta_per_target_fold"]) == 5
    g = res["diagnostics"]
    assert g["M5"]["pseudo_collapse_warning"] and not g["M5c"]["pseudo_collapse_warning"] and "n_pseudo_collapsed" not in g["M1"]
    assert g["M5"]["best_epoch_min"] == 12 and g["M5"]["n_selected_in_warmup"] == 0
    md = LS.to_markdown(res)
    assert "Δ(M5 − M5c)" in md and "CẢNH BÁO" in md


def test_suite_out_dir_is_separate_per_arm():
    assert MLS.build_suite("consolidation", "Rm", "paired")["defaults"]["out-dir"] == "outputs/p1_lmmd"
    assert MLS.build_suite("consolidation", "N", "paired")["defaults"]["out-dir"] == "outputs/p1_lmmd_N"
    assert MLS.build_suite("consolidation", "N", "paired", out_dir="o")["defaults"]["out-dir"] == "o"


def _two_checkpoint_runs(d: Path, m5_best_epochs, write_last=True):
    """M1/M5/M5c, 1 seed × 5 fold; M5 tốt hơn M1 ở epoch được chọn và KÉM hơn ở epoch cuối (để thấy trái dấu)."""
    rng = np.random.default_rng(2)
    n = 150
    ids, y = [f"im{i}" for i in range(n)], rng.integers(0, 2, n)
    fold = np.arange(n) % 5
    for v, args, sel, last in (("m1", {"arm": "a0"}, 0.8, 0.8), ("m5", {"arm": "a1", "gamma": 1.0}, 2.0, 0.1),
                               ("m5c", {"arm": "a1", "gamma": 0.0}, 0.8, 0.8)):
        for t in range(5):
            m = fold == t
            a = {**args, "seed": 0, "val_fold": t % 4, "target_fold": t, "select": "source_val", "sign": "consolidation",
                 "crossfit": "x.csv", "warmup_epochs": 10}
            name = f"{v}_cf{t}"
            sub_ids = [ids[i] for i in np.where(m)[0]]
            noise = rng.standard_normal(m.sum())
            _fake_run(d, name, a, sub_ids, y[m], sel * y[m] + noise)
            if write_last:
                with open(d / name / "predictions_test_last.csv", "w", newline="", encoding="utf8") as f:
                    w = csv.writer(f); w.writerow(["image_id", "role", "label", "score"])
                    for i, yy, ss in zip(sub_ids, y[m], last * y[m] + noise):
                        w.writerow([i, "positive" if yy else "negative", yy, ss])
            mp = d / name / "metrics.json"
            res = json.loads(mp.read_text(encoding="utf8"))
            res.update(best_epoch=m5_best_epochs[t] if v == "m5" else 20, epochs=60)
            mp.write_text(json.dumps(res), encoding="utf8")
    return LS.summarize(LS.read_runs(d, "consolidation"), "paired", n_boot=100)


def test_fallback_to_last_epoch_when_most_m5_runs_select_before_lmmd(tmp_path):
    res = _two_checkpoint_runs(tmp_path, [0, 5, 10, 30, 40])             # 3/5 run <= 10 (epoch 10 còn λ = 0)
    assert res["reading"]["n_selected_in_warmup"] == 3 and res["reading"]["use_last_epoch"]
    assert res["variants"]["M5"]["delta_vs_M1"]["diff"] > 0 > res["last_epoch"]["variants"]["M5"]["delta_vs_M1"]["diff"]
    md = LS.to_markdown(res)
    assert "## Epoch cuối" in md and "quy tắc dự phòng" in md and "KHÔNG KẾT LUẬN" not in md


def test_source_val_kept_and_opposite_sign_is_flagged(tmp_path):
    res = _two_checkpoint_runs(tmp_path, [0, 10, 11, 30, 40])            # 2/5: không quá một nửa
    assert res["reading"]["n_selected_in_warmup"] == 2 and not res["reading"]["use_last_epoch"]
    assert res["reading"]["opposite_sign"] == ["M5 − M1", "M5 − M5c"]
    assert "KHÔNG KẾT LUẬN" in LS.to_markdown(res)


def test_summary_without_last_predictions_says_so(tmp_path):
    res = _two_checkpoint_runs(tmp_path, [0, 0, 0, 30, 40], write_last=False)
    assert res["last_epoch"] is None and len(res["runs_without_last"]) == 15
    assert "CHƯA ĐỌC ĐƯỢC" in LS.to_markdown(res)
