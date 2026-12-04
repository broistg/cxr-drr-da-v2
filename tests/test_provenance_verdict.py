"""Dấu vết nguồn gốc của run (provenance.py) và kết luận máy móc 3/4 fold nguồn (lmmd_summary.verdict)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import lmmd_summary as LS  # noqa: E402
from drr_pipeline import provenance as PV  # noqa: E402


# ---------------------------------------------------------------- provenance
def _fake_root(tmp_path):
    for rel, txt in (("src/drr_pipeline/a.py", "x=1\n"), ("scripts/b.py", "y=2\n"), ("configs/c.yaml", "k: 1\n"),
                     ("configs/experiments/s.yaml", "ignored: 1\n")):
        p = tmp_path / "root" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf8")
    return tmp_path / "root"


def test_code_tree_ignores_suite_files_and_line_endings(tmp_path):
    root = _fake_root(tmp_path)
    t = PV.code_tree(root)
    assert set(t) == {"src/drr_pipeline/a.py", "scripts/b.py", "configs/c.yaml"}          # configs/experiments không tính vào mã băm mã nguồn
    (root / "scripts/b.py").write_bytes(b"y=2\r\n")                                        # CRLF (Windows) cho cùng mã băm với LF (Modal/Linux)
    assert PV.code_tree(root) == t


def test_write_start_records_inputs_git_env_and_flags_code_change_on_resume(tmp_path, monkeypatch):
    root = _fake_root(tmp_path)
    monkeypatch.setenv("CXR_GIT_SHA", "abc123"); monkeypatch.setenv("CXR_GIT_DIRTY", "1"); monkeypatch.setenv("CXR_GIT_BRANCH", "main")
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1"); monkeypatch.setenv("MODAL_IDENTITY_TOKEN", "SECRET")
    split = tmp_path / "s.yaml"; split.write_text("folds: {}\n", encoding="utf8")
    out = tmp_path / "run"; out.mkdir()
    p = PV.write_start(out, {"seed": 1, "splits": split}, {"splits": split, "missing": tmp_path / "nope.csv", "none": None}, root=root)
    assert p["git"] == {"sha": "abc123", "branch": "main", "dirty": True, "status_sha256": None, "source": "env"}
    assert p["inputs"]["splits"]["sha256"] == PV.sha256_file(split, normalize_eol=True)      # cùng quy ước CRLF→LF với verify_splits.py
    assert p["inputs"]["missing"]["kind"] == "missing"
    assert p["environment"]["modal"] == {"MODAL_TASK_ID": "ta-1"} and "SECRET" not in json.dumps(p)   # không bao giờ ghi token
    assert p["code_changed_on_resume"] is False and p["n_code_files"] == 3
    PV.write_start(out, {"seed": 1}, {}, root=root)                                         # chạy tiếp, mã không đổi
    again = json.loads((out / "provenance.json").read_text(encoding="utf8"))
    assert len(again["resumes"]) == 1 and again["code_changed_on_resume"] is False
    (root / "src/drr_pipeline/a.py").write_text("x=2\n", encoding="utf8")                    # mã đổi giữa hai lần chạy
    PV.write_start(out, {"seed": 1}, {}, root=root)
    assert json.loads((out / "provenance.json").read_text(encoding="utf8"))["code_changed_on_resume"] is True


def test_dir_digest_changes_when_a_file_is_added_or_resized(tmp_path):
    d = tmp_path / "png"; d.mkdir(); (d / "a.png").write_bytes(b"12")
    a = PV.describe_input(d)
    (d / "b.png").write_bytes(b"3")
    b = PV.describe_input(d)
    assert a["n_files"] == 1 and b["n_files"] == 2 and a["listing_sha256"] != b["listing_sha256"]


def test_sums_are_sha256sum_format_and_detect_tampering(tmp_path):
    out = tmp_path / "run"; out.mkdir()
    (out / "metrics.json").write_text("{}", encoding="utf8"); (out / "predictions_test.csv").write_text("a\n", encoding="utf8")
    (out / "resume.pt").write_bytes(b"xx")                                                  # không băm resume.pt (tạm)
    sums = PV.write_sums(out)
    assert set(sums) == {"metrics.json", "predictions_test.csv"} and PV.verify_sums(out) == []
    first = (out / "SHA256SUMS").read_text(encoding="utf8").splitlines()[0]
    h, name = first.split("  ", 1)
    assert len(h) == 64 and name == "metrics.json"                                           # đúng định dạng `sha256sum -c`
    (out / "predictions_test.csv").write_text("changed\n", encoding="utf8")
    (out / "extra.txt").write_text("x", encoding="utf8")
    probs = PV.verify_sums(out)
    assert any("predictions_test.csv" in p and "bị đổi" in p for p in probs) and any("extra.txt" in p for p in probs)
    (out / "SHA256SUMS").unlink()
    assert "thiếu SHA256SUMS" in PV.verify_sums(out)[0]


# ---------------------------------------------------------------- kết luận 3/4 fold nguồn
def _build(d: Path, strengths: dict, n=1200, seeds=2, warm=10, best_epoch=None):
    """strengths[variant] = hàm (fold_nguồn) -> độ mạnh tín hiệu; nhiễu chung theo (seed, ảnh) để M1/M5 tương quan như thực tế."""
    rng = np.random.default_rng(7)
    ids = [f"im{i}" for i in range(n)]
    y = (np.arange(n) % 4 == 0).astype(int)                                  # ~25% dương
    fold = np.arange(n) % 5
    noise = {s: rng.standard_normal(n) for s in range(seeds)}
    arms = {"M1": {"arm": "a0"}, "M5": {"arm": "a1", "gamma": 1.0}, "M5c": {"arm": "a1", "gamma": 0.0},
            "B1": {"arm": "a0", "shuffle_labels": True}, "B1_M5": {"arm": "a1", "gamma": 1.0, "shuffle_labels": True}}
    for v, fn in strengths.items():
        for seed in range(seeds):
            for t in range(5):
                m = fold == t
                s = np.array([fn(t % 4) for _ in range(1)])[0] * y[m] + noise[seed][m] + 0.3 * np.random.default_rng(seed * 10 + t).standard_normal(m.sum()) * (v != "M1")
                a = {**arms[v], "seed": seed, "val_fold": t % 4, "target_fold": t, "select": "source_val", "sign": "consolidation",
                     "crossfit": "x.csv", "warmup_epochs": warm}
                name = f"{v}_s{seed}_cf{t}"
                (d / name).mkdir(parents=True)
                (d / name / "metrics.json").write_text(json.dumps({"run": name, "args": a, "best_epoch": best_epoch or 25, "epochs": 60,
                                                                   "history": [{"epoch": best_epoch or 25, "target_pseudo_pos_rate": 0.4}]}), encoding="utf8")
                with open(d / name / "predictions_test.csv", "w", newline="", encoding="utf8") as f:
                    w = csv.writer(f); w.writerow(["image_id", "role", "label", "score"])
                    for i in np.where(m)[0]:
                        w.writerow([ids[i], "positive" if y[i] else "negative", int(y[i]), s[np.where(np.where(m)[0] == i)[0][0]]])


def _run(tmp_path, strengths):
    _build(tmp_path, strengths)
    return LS.summarize(LS.read_runs(tmp_path, "consolidation"), "paired", n_boot=300)


NULL = lambda g: 0.0  # noqa: E731


def test_verdict_effective_when_3_of_4_source_folds_pass_and_lmmd_beats_bn_only(tmp_path):
    res = _run(tmp_path, {"M1": lambda g: 0.8, "M5": lambda g: 1.6, "M5c": lambda g: 0.8, "B1": NULL, "B1_M5": NULL})
    v = res["verdict"]
    assert v["m5_vs_m1"]["status"] == "CÓ HIỆU QUẢ" and v["m5_vs_m1"]["folds_ge_min_delta"] == 4
    assert v["attribution"].startswith("LMMD LÀ NGUYÊN NHÂN")
    md = LS.to_markdown(res)
    assert "Kết luận máy móc" in md and "CÓ HIỆU QUẢ" in md


def test_verdict_gain_from_batchnorm_when_m5c_equals_m5(tmp_path):
    res = _run(tmp_path, {"M1": lambda g: 0.8, "M5": lambda g: 1.6, "M5c": lambda g: 1.6, "B1": NULL, "B1_M5": NULL})
    assert res["verdict"]["m5_vs_m1"]["status"] == "CÓ HIỆU QUẢ"
    assert "BatchNorm" in res["verdict"]["attribution"]


def test_verdict_no_effect_when_m5_equals_m1(tmp_path):
    res = _run(tmp_path, {"M1": lambda g: 0.8, "M5": lambda g: 0.8, "M5c": lambda g: 0.8, "B1": NULL, "B1_M5": NULL})
    assert res["verdict"]["m5_vs_m1"]["status"] in ("KHÔNG CÓ HIỆU QUẢ", "KHÔNG KẾT LUẬN")
    assert res["verdict"]["m5_vs_m1"]["status"] != "CÓ HIỆU QUẢ" and res["verdict"]["attribution"] is None


def test_verdict_needs_three_of_four_source_folds_not_just_a_pooled_gain(tmp_path):
    res = _run(tmp_path, {"M1": lambda g: 0.8, "M5": lambda g: 1.8 if g in (0, 1) else 0.8, "M5c": lambda g: 0.8, "B1": NULL, "B1_M5": NULL})
    m = res["verdict"]["m5_vs_m1"]
    assert m["folds_ge_min_delta"] == 2 and m["status"] != "CÓ HIỆU QUẢ"                  # chỉ 2/4 fold nguồn đạt: không đủ dù Δ gộp dương


def test_verdict_cannot_be_read_without_the_m5_null(tmp_path):
    res = _run(tmp_path, {"M1": lambda g: 0.8, "M5": lambda g: 1.6, "M5c": lambda g: 0.8, "B1": NULL})
    assert res["verdict"]["m5_vs_m1"]["status"] == "CHƯA ĐỌC ĐƯỢC" and "B1_M5" in res["verdict"]["m5_vs_m1"]["why"]


def test_verdict_flags_collapsed_pseudo_labels_and_null_shortcut(tmp_path):
    _build(tmp_path, {"M1": lambda g: 0.8, "M5": lambda g: 1.6, "M5c": lambda g: 0.8, "B1": NULL, "B1_M5": lambda g: 0.8})
    for m in tmp_path.glob("M5_s*/metrics.json"):
        r = json.loads(m.read_text(encoding="utf8")); r["history"][0]["target_pseudo_pos_rate"] = 0.995
        r["selected_target_pseudo_pos_rate"] = 0.995; m.write_text(json.dumps(r), encoding="utf8")
    res = LS.summarize(LS.read_runs(tmp_path, "consolidation"), "paired", n_boot=300)
    w = " ".join(res["verdict"]["warnings"])
    assert "nhãn giả sụp" in w and "đường tắt" in w


# ---------------------------------------------------------------- cổng dừng của trình tự chạy từng bước
def _only(tmp_path, strengths, n=6000):
    _build(tmp_path, strengths, n=n)
    return LS.summarize(LS.read_runs(tmp_path, "consolidation"), "paired", n_boot=300)


def test_gate1_passes_when_m1_beats_b0_bound_and_null(tmp_path):
    res = _only(tmp_path, {"M1": lambda g: 1.2, "B1": NULL}, n=2400)                       # chưa có M5: bước 1 độc lập
    g = res["gates"]
    assert set(g) == {"bước1_M1"} and g["bước1_M1"]["pass"] and g["bước1_M1"]["m1_auroc"] > 0.688 and "TIẾP TỤC bước 2" in g["bước1_M1"]["action"]
    assert "bước 2" not in LS.to_markdown(res).split("Cổng dừng")[1].split("TIẾP TỤC bước 2")[0]    # không in cổng bước 2 khi chưa có M5


def test_gate1_stops_when_m1_has_no_signal_or_null_is_too_high(tmp_path):
    weak = _only(tmp_path / "weak", {"M1": lambda g: 0.3, "B1": NULL}, n=2400)["gates"]["bước1_M1"]
    assert not weak["pass"] and weak["action"].startswith("DỪNG: M1 không vượt")
    short = _only(tmp_path / "short", {"M1": lambda g: 1.2, "B1": lambda g: 1.0}, n=2400)["gates"]["bước1_M1"]
    assert not short["pass"] and short["null_shortcut"] and "đường tắt" in short["action"]


def test_no_effect_is_final_before_m5c_and_m5_null_are_run(tmp_path):
    res = _only(tmp_path, {"M1": lambda g: 1.2, "B1": NULL, "M5": lambda g: 1.2})          # đã chạy bước 1-2, chưa chạy bước 3
    m = res["verdict"]["m5_vs_m1"]
    assert m["status"] == "KHÔNG CÓ HIỆU QUẢ" and "folds_ge_min_delta" not in m           # không cần null để kết luận "không hiệu quả"
    assert "DỪNG, KẾT LUẬN CUỐI" in res["gates"]["bước2_M5"]["action"]


def test_effect_cannot_be_declared_before_step3(tmp_path):
    res = _only(tmp_path, {"M1": lambda g: 0.8, "B1": NULL, "M5": lambda g: 1.8}, n=2400)  # M5 tốt nhưng chưa có null của M5
    assert res["verdict"]["m5_vs_m1"]["status"] == "CHƯA ĐỌC ĐƯỢC"
    assert "TIẾP TỤC bước 3" in res["gates"]["bước2_M5"]["action"]
