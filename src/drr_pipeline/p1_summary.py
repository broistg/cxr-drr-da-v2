"""Tổng hợp P1-T1 (đường cong N, đông đặc) và P1-T3 (tràn dịch, NIH nhi) theo quy tắc đăng ký trước (numpy; không cần torch).

Quy tắc nằm ở ``docs/specs/P1-T1-consolidation-ncurve.md`` mục 5 và ``docs/specs/P1-T3-effusion-nih.md`` mục 5; các ngưỡng ở đây chép đúng
từ hai mục đó và KHÔNG được sửa sau khi thấy số (đổi ngưỡng = viết bản sửa đổi có ngày trong spec trước).

- Đơn vị lấy mẫu lại: ảnh (VinDr-PCXR; manifest chưa có patient_id nên CI có thể hẹp hơn thực tế) hoặc bệnh nhân (NIH nhi).
- Mọi so sánh ghép cặp dùng CÙNG một lần lấy mẫu lại cho mọi run của cả hai phía; run ghép theo (fold nguồn, seed).
- Chỉ số "trung bình" là trung bình theo run (fold x seed); CI chỉ phản ánh việc lấy mẫu tập chấm, còn dao động giữa các run là SD (``sd_runs``).
- Thiếu run (chưa đủ 4 fold x 3 seed = 12 cặp) thì kết luận được đánh dấu TẠM và không dùng để kết luận.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import metrics as Mx
from . import nih_eval as NE

MIN_PAIRS = 12                 # 4 fold nguồn x 3 seed
DELTA_MIN = 0.03               # T1 mục 5: Δ AUROC(N=200) - AUROC(N=10)
FOLDS_MIN = 3                  # T1: Δ >= DELTA_MIN ở >= 3/4 fold
B0_VINDR_UPPER = 0.688         # cận trên CI B0 crossfit consolidation (P1-B0 mục 4; spec T1 mục 5)
NULL_STOP = 0.60               # điều kiện dừng (b) của T1: null > 0,60
B0_NIH_UPPER = 0.697           # cận trên CI B0 metadata tràn dịch (P1-T3)
B0_NIH_LOWER = 0.619
CI_WIDE = 0.15                 # T3: độ rộng CI > 0,15 -> không kết luận
AP_MINUS_PA = 0.10             # T3: nghi đường tắt khi AUROC AP cao hơn PA > 0,10
MIN_POS_PATIENTS = NE.MIN_POS_PATIENTS


# ---------------------------------------------------------------------------------------------- bootstrap chung
def bootstrap(stat: Callable[[np.ndarray], float], size: int, n: int = 1000, seed: int = 0, groups=None, alpha: float = 0.05) -> Dict[str, float]:
    """stat(idx) -> số. Lấy mẫu lại ảnh (groups=None) hoặc theo nhóm (ví dụ bệnh nhân). Trả point, lo, hi."""
    rng = np.random.default_rng(seed)
    point = float(stat(np.arange(size)))
    if groups is None:
        def draw():
            return rng.integers(0, size, size)
    else:
        g = np.asarray(groups)
        uniq = np.unique(g)
        members = [np.where(g == u)[0] for u in uniq]

        def draw():
            return np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
    vals = []
    for _ in range(n):
        v = stat(draw())
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_valid": len(vals)}
    return {"point": point, "lo": float(np.quantile(vals, alpha / 2)), "hi": float(np.quantile(vals, 1 - alpha / 2)), "n_valid": len(vals)}


def run_level(diffs, n_boot: int = 5000, seed: int = 0) -> Dict[str, float]:
    """Thống kê MÔ TẢ ở mức run cho các hiệu ghép cặp (fold, seed): trung bình, SE, CI bootstrap theo run và số cặp dương. Khác CI theo ảnh/bệnh nhân
    ở chỗ tính cả dao động giữa các run huấn luyện; KHÔNG dùng để đổi kết luận đăng ký trước (spec chỉ định CI ghép cặp theo mẫu đánh giá)."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_pos": int((d > 0).sum())}
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(d, n).mean() for _ in range(n_boot)])
    return {"n": n, "mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(n)), "lo": float(np.quantile(bs, 0.025)),
            "hi": float(np.quantile(bs, 0.975)), "n_pos": int((d > 0).sum())}


def _mean_stat(metric, y, S, aux=None):
    """stat(idx) = trung bình theo run của metric trên mẫu idx."""
    def f(idx):
        if aux is None:
            return float(np.mean([metric(y[idx], s[idx]) for s in S]))
        return float(np.mean([metric(y[idx], s[idx], aux[idx]) for s in S]))
    return f


# ---------------------------------------------------------------------------------------------- tìm run
def n_label(args: dict):
    m = args.get("max_train_cases")
    return int(m) if m else "all"


def discover(out_root, sign: str, arm: str = "a0") -> List[dict]:
    """Mọi run của dấu hiệu/nhánh trong out_root: tên, thư mục, fold, seed, N, null, epoch chọn/epoch đã chạy."""
    runs = []
    for mp in sorted(Path(out_root).glob("*/metrics.json")):
        try:
            m = json.loads(mp.read_text(encoding="utf8"))
        except ValueError:
            continue
        a = m.get("args", {})
        if a.get("sign") != sign or a.get("arm") != arm:
            continue
        runs.append({"run": mp.parent.name, "dir": mp.parent, "fold": int(a.get("val_fold", 0)), "seed": int(a.get("seed", 0)),
                     "n": n_label(a), "null": bool(a.get("shuffle_labels")), "best_epoch": m.get("best_epoch"),
                     "epochs_run": m.get("epochs_run"), "patience": a.get("patience")})
    return runs


def cell(runs: Sequence[dict], n, null: bool) -> Dict[Tuple[int, int], dict]:
    """(fold, seed) -> run cho ô (N, thật/null). Nếu trùng (fold, seed) thì giữ run có tên đứng sau theo thứ tự chữ cái (ghi rõ trong báo cáo)."""
    return {(r["fold"], r["seed"]): r for r in runs if r["n"] == n and r["null"] == null}


def matched(*cells: Dict[Tuple[int, int], dict]) -> List[Tuple[int, int]]:
    keys = set(cells[0])
    for c in cells[1:]:
        keys &= set(c)
    return sorted(keys)


def sort_n(ns) -> list:
    return sorted(ns, key=lambda v: (v == "all", v if v != "all" else 0))


def load_vindr(run_dir: Path):
    """Điểm VinDr-PCXR trên ảnh chính (positive/negative) của một run, sắp theo image_id: ids, y, s."""
    ids, y, s = [], [], []
    with open(Path(run_dir) / "predictions_test.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["role"] in ("positive", "negative"):
                ids.append(r["image_id"]); y.append(int(r["label"])); s.append(float(r["score"]))
    o = np.argsort(ids, kind="mergesort")
    return np.array(ids)[o], np.array(y)[o], np.array(s)[o]


class _Stack:
    """Nạp và nhớ điểm của các run; kiểm mọi run cùng tập ảnh."""

    def __init__(self, loader):
        self.loader, self.cache, self.ref = loader, {}, None

    def get(self, run):
        if run["run"] not in self.cache:
            self.cache[run["run"]] = self.loader(run)
        return self.cache[run["run"]]

    def stack(self, cells: Dict[Tuple[int, int], dict], keys):
        ys, S = None, []
        for k in keys:
            ids, y, s = self.get(cells[k])
            if self.ref is None:
                self.ref = (ids, y)
            elif not (np.array_equal(ids, self.ref[0]) and np.array_equal(y, self.ref[1])):
                raise ValueError(f"run {cells[k]['run']} không cùng tập ảnh/nhãn với các run khác (chạy cùng --target-fold all?)")
            S.append(s)
        return self.ref[1], np.array(S)


# ---------------------------------------------------------------------------------------------- T1
def t1_analysis(runs: Sequence[dict], loader: Callable[[dict], tuple] = lambda r: load_vindr(r["dir"]), n_boot: int = 1000, seed: int = 0,
                b0_upper: float = B0_VINDR_UPPER, delta_min: float = DELTA_MIN) -> dict:
    st = _Stack(loader)
    real_ns = sort_n({r["n"] for r in runs if not r["null"]})
    null_ns = sort_n({r["n"] for r in runs if r["null"]})
    curve = []
    for n in real_ns:
        c = cell(runs, n, False)
        keys = sorted(c)
        y, S = st.stack(c, keys)
        per = np.array([Mx.auroc(y, s) for s in S])
        ci = bootstrap(_mean_stat(Mx.auroc, y, S), len(y), n_boot, seed)
        rs = [c[k] for k in keys]
        curve.append({"n": n, "null": False, "n_runs": len(keys), "auroc": float(per.mean()),
                      "sd_runs": float(per.std(ddof=1)) if len(per) > 1 else float("nan"), "lo": ci["lo"], "hi": ci["hi"],
                      "ap": float(np.mean([Mx.average_precision(y, s) for s in S])),
                      "sens_spec90": float(np.mean([Mx.sens_at_spec(y, s) for s in S])),
                      "best_epoch_mean": _mean([r["best_epoch"] for r in rs]), "epochs_run_mean": _mean([r["epochs_run"] for r in rs])})
    for n in null_ns:
        c = cell(runs, n, True)
        keys = sorted(c)
        y, S = st.stack(c, keys)
        per = np.array([Mx.auroc(y, s) for s in S])
        ci = bootstrap(_mean_stat(Mx.auroc, y, S), len(y), n_boot, seed)
        curve.append({"n": n, "null": True, "n_runs": len(keys), "auroc": float(per.mean()),
                      "sd_runs": float(per.std(ddof=1)) if len(per) > 1 else float("nan"), "lo": ci["lo"], "hi": ci["hi"],
                      "ap": float(np.mean([Mx.average_precision(y, s) for s in S])), "sens_spec90": float("nan"),
                      "best_epoch_mean": float("nan"), "epochs_run_mean": float("nan")})
    out = {"curve": curve, "deltas": [], "paired_null": [], "verdict": None, "n_boot": n_boot}
    base = cell(runs, 10, False)
    for n in real_ns:
        if n == 10 or not base:
            continue
        c = cell(runs, n, False)
        keys = matched(base, c)
        if not keys:
            continue
        y, A = st.stack(c, keys)
        _, B = st.stack(base, keys)
        stat = lambda idx: float(np.mean([Mx.auroc(y[idx], s[idx]) for s in A]) - np.mean([Mx.auroc(y[idx], s[idx]) for s in B]))  # noqa: E731
        d = bootstrap(stat, len(y), n_boot, seed)
        folds = sorted({k[0] for k in keys})
        per_fold = {}
        for f in folds:
            ix = [i for i, k in enumerate(keys) if k[0] == f]
            per_fold[f] = float(np.mean([Mx.auroc(y, A[i]) - Mx.auroc(y, B[i]) for i in ix]))
        out["deltas"].append({"n": n, "n_pairs": len(keys), "diff": d["point"], "lo": d["lo"], "hi": d["hi"], "per_fold": per_fold,
                              "folds_ge": int(sum(v >= delta_min for v in per_fold.values())), "n_folds": len(folds),
                              "run_level": run_level([Mx.auroc(y, a) - Mx.auroc(y, b) for a, b in zip(A, B)])})
    for n in null_ns:
        r_, z_ = cell(runs, n, False), cell(runs, n, True)
        keys = matched(r_, z_)
        if not keys:
            continue
        y, A = st.stack(r_, keys)
        _, Z = st.stack(z_, keys)
        stat = lambda idx: float(np.mean([Mx.auroc(y[idx], s[idx]) for s in A]) - np.mean([Mx.auroc(y[idx], s[idx]) for s in Z]))  # noqa: E731
        d = bootstrap(stat, len(y), n_boot, seed)
        out["paired_null"].append({"n": n, "n_pairs": len(keys), "diff": d["point"], "lo": d["lo"], "hi": d["hi"],
                                   "run_level": run_level([Mx.auroc(y, a) - Mx.auroc(y, z) for a, z in zip(A, Z)])})
    out["verdict"] = t1_verdict(out, b0_upper, delta_min)
    return out


def _mean(v):
    v = [float(x) for x in v if x is not None]
    return float(np.mean(v)) if v else float("nan")


def t1_verdict(res: dict, b0_upper: float = B0_VINDR_UPPER, delta_min: float = DELTA_MIN) -> dict:
    """Áp dụng spec T1 mục 5 (đăng ký trước) lên kết quả ``t1_analysis``."""
    d200 = next((d for d in res["deltas"] if d["n"] == 200), None)
    pn200 = next((d for d in res["paired_null"] if d["n"] == 200), None)
    nall = next((c for c in res["curve"] if c["n"] == "all" and not c["null"]), None)
    nulls = [c for c in res["curve"] if c["null"]]
    notes, status = [], "chưa đủ dữ liệu"
    complete = bool(d200 and pn200 and d200["n_pairs"] >= MIN_PAIRS and pn200["n_pairs"] >= MIN_PAIRS)
    if d200 is None:
        notes.append("thiếu run N=10 và/hoặc N=200")
    if pn200 is None:
        notes.append("thiếu run null N=200 (hoặc không ghép cặp được với N=200)")
    if d200:
        helpful = (d200["diff"] >= delta_min and d200["folds_ge"] >= FOLDS_MIN and d200["lo"] > 0
                   and pn200 is not None and pn200["diff"] > 0)
        saturated = d200["diff"] < delta_min and d200["lo"] <= 0 <= d200["hi"]
        if helpful:
            status = "CT thêm có ích"
        elif saturated:
            status = "không có ích (bão hoà)"
        else:
            status = "không kết luận (thêm seed 3 -> 5 trước khi đọc lại; không đổi ngưỡng)"
    stops = []
    for c in nulls:
        if c["auroc"] > NULL_STOP:
            stops.append(f"điều kiện dừng (b): null N={c['n']} cho AUROC {c['auroc']:.3f} > {NULL_STOP}")
    indep = None
    if nall is not None:
        indep = {"auroc_nall": nall["auroc"], "b0_upper": b0_upper, "above_b0": bool(nall["auroc"] > b0_upper),
                 "real_minus_null_200_positive": bool(pn200 is not None and pn200["diff"] > 0)}
    return {"status": status, "complete": complete, "notes": notes, "stops": stops, "independent": indep,
            "provisional": not complete}


def nih_t1_cells(runs: Sequence[dict], nih_dir) -> list:
    """Mô tả (không dùng để đổi kết luận): trung bình theo run của AUROC trọng số/PA/AP trên NIH nhi cho từng ô, từ ``<nih_dir>/<run>.json``."""
    rows = []
    nih_dir = Path(nih_dir)
    for null in (False, True):
        for n in sort_n({r["n"] for r in runs if r["null"] == null}):
            vals = {"auroc_weighted": [], "auroc_PA": [], "auroc_AP": [], "pa_pos": []}
            for r in runs:
                if r["n"] != n or r["null"] != null:
                    continue
                jp = nih_dir / f"{r['run']}.json"
                if not jp.exists():
                    continue
                res = json.loads(jp.read_text(encoding="utf8"))
                for k in ("auroc_weighted", "auroc_PA", "auroc_AP"):
                    vals[k].append(res["point"][k])
                vals["pa_pos"].append(res["counts"]["PA"]["pos_patients"])
            if vals["pa_pos"]:
                rows.append({"n": n, "null": null, "n_runs": len(vals["pa_pos"]),
                             **{k: float(np.mean(vals[k])) for k in ("auroc_weighted", "auroc_PA", "auroc_AP")},
                             "sd_weighted": float(np.std(vals["auroc_weighted"], ddof=1)) if len(vals["pa_pos"]) > 1 else float("nan"),
                             "pa_pos_patients": int(min(vals["pa_pos"]))})
    return rows


def nih_confirmation(res: dict, nih_rows: list) -> str:
    """Spec T1 mục 5: chỉ nói 'xác nhận trên NIH nhi' khi tầng PA có >= 30 bệnh nhân dương và AUROC PA cùng chiều với đích chính."""
    d200 = next((d for d in res["deltas"] if d["n"] == 200), None)
    r10 = next((r for r in nih_rows if r["n"] == 10 and not r["null"]), None)
    r200 = next((r for r in nih_rows if r["n"] == 200 and not r["null"]), None)
    if not (d200 and r10 and r200):
        return "không đủ dữ liệu NIH (cần run N=10 và N=200 đã chấm bằng eval_nih.py --all)"
    if min(r10["pa_pos_patients"], r200["pa_pos_patients"]) < MIN_POS_PATIENTS:
        return f"không kết luận trên NIH (tầng PA < {MIN_POS_PATIENTS} bệnh nhân dương)"
    same = (r200["auroc_PA"] - r10["auroc_PA"]) * d200["diff"] > 0
    return "xác nhận hướng trên NIH nhi (PA cùng chiều với đích chính)" if same else "không xác nhận: PA không cùng chiều với đích chính"


def t1_markdown(res: dict, nih_rows: Optional[list] = None) -> str:
    v = res["verdict"]
    L = ["# P1-T1: đường cong N (đông đặc), đích chính VinDr-PCXR", "",
         f"CI 95% bootstrap theo ảnh ({res['n_boot']} lần); trung bình theo run (fold x seed); SD là giữa các run. Quy tắc: spec P1-T1 mục 5.", "",
         "| N | thật/null | số run | AUROC [CI95] | SD run | AP | sens@spec90 | epoch chọn (TB) | epoch chạy (TB) |", "|---|---|---|---|---|---|---|---|---|"]
    for c in res["curve"]:
        L.append(f"| {c['n']} | {'null' if c['null'] else 'thật'} | {c['n_runs']} | {c['auroc']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | "
                 f"{c['sd_runs']:.3f} | {c['ap']:.3f} | {_f(c['sens_spec90'])} | {_f(c['best_epoch_mean'], 1)} | {_f(c['epochs_run_mean'], 1)} |")
    L += ["", "## Δ AUROC so với N = 10 (ghép cặp theo fold, seed)", "",
          "CI95 theo ảnh là CI của quy tắc đăng ký (chỉ tính lấy mẫu ảnh đánh giá). Cột 'mức run' tính cả dao động giữa các run (mô tả, không đổi kết luận).", "",
          "| N | cặp | Δ [CI95 theo ảnh] | mức run: TB ± SE [CI95], cặp dương | Δ theo fold | fold có Δ ≥ +0,03 |", "|---|---|---|---|---|---|"]
    for d in res["deltas"]:
        pf = ", ".join(f"f{k}: {x:+.3f}" for k, x in sorted(d["per_fold"].items()))
        L.append(f"| {d['n']} | {d['n_pairs']} | {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {_rl(d.get('run_level'))} | {pf} | {d['folds_ge']}/{d['n_folds']} |")
    L += ["", "## Thật − null (ghép cặp)", "", "| N | cặp | thật − null [CI95 theo ảnh] | mức run: TB ± SE [CI95], cặp dương |", "|---|---|---|---|"]
    for d in res["paired_null"]:
        L.append(f"| {d['n']} | {d['n_pairs']} | {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {_rl(d.get('run_level'))} |")
    L += ["", "## Kết luận theo quy tắc đăng ký trước", "",
          f"- **{'[TẠM, chưa đủ 12 cặp] ' if v['provisional'] else ''}{v['status']}**"]
    L += [f"- {n}" for n in v["notes"]] + [f"- **{s}**" for s in v["stops"]]
    if v["independent"]:
        i = v["independent"]
        L.append(f"- Điều kiện độc lập (DRR học được tổn thương): AUROC(N=tất cả) = {i['auroc_nall']:.3f} so với cận trên B0 crossfit {i['b0_upper']:.3f}: "
                 f"{'vượt' if i['above_b0'] else 'KHÔNG vượt'}; thật − null (N=200) {'> 0' if i['real_minus_null_200_positive'] else 'không > 0'}.")
    if nih_rows:
        L += ["", "## NIH nhi (xác nhận, mô tả; không đổi kết luận chính)", "",
              "| N | thật/null | số run | AUROC trọng số tư thế | PA | AP | bệnh nhân dương PA (min) |", "|---|---|---|---|---|---|---|"]
        for r in nih_rows:
            L.append(f"| {r['n']} | {'null' if r['null'] else 'thật'} | {r['n_runs']} | {r['auroc_weighted']:.3f} ± {_f(r['sd_weighted'])} | "
                     f"{r['auroc_PA']:.3f} | {r['auroc_AP']:.3f} | {r['pa_pos_patients']} |")
        L += ["", f"- {nih_confirmation(res, nih_rows)}"]
    return "\n".join(L) + "\n"


def _rl(r):
    if not r:
        return "-"
    return f"{r['mean']:+.3f} ± {_f(r['se'])} [{r['lo']:+.3f}, {r['hi']:+.3f}], {r['n_pos']}/{r['n']}"


def _f(x, d=3):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


# ---------------------------------------------------------------------------------------------- T3
def load_nih(run: dict, nih_dir) -> tuple:
    """Điểm NIH nhi của một run (``<nih_dir>/<run>_predictions.csv`` do eval_nih.py ghi), sắp theo ảnh: ids, y, s, views, patient_ids."""
    rows = []
    with open(Path(nih_dir) / f"{run['run']}_predictions.csv", encoding="utf8") as f:
        for r in csv.DictReader(f):
            rows.append((r["image"], r["patient_id"], r["view"], int(r["label"]), float(r["score"])))
    rows.sort(key=lambda t: t[0])
    return (np.array([r[0] for r in rows]), np.array([r[3] for r in rows]), np.array([r[4] for r in rows]),
            np.array([r[2] for r in rows]), np.array([r[1] for r in rows]))


def nih_metric(key: str) -> Callable:
    if key == "auroc_weighted":
        return lambda y, s, v: NE.weighted_auroc(y, s, NE.view_weights(v, y))
    if key == "auroc":
        return lambda y, s, v: NE.weighted_auroc(y, s)
    view = key.split("_")[1]

    def f(y, s, v):
        m = v == view
        return NE.weighted_auroc(y[m], s[m]) if m.any() else float("nan")
    return f


def t3_analysis(runs: Sequence[dict], nih_dir, n_boot: int = 1000, seed: int = 0, loader=None,
                b0_upper: float = B0_NIH_UPPER, b0_lower: float = B0_NIH_LOWER) -> dict:
    loader = loader or (lambda r: load_nih(r, nih_dir))
    real = {(r["fold"], r["seed"]): r for r in runs if not r["null"]}
    null = {(r["fold"], r["seed"]): r for r in runs if r["null"]}
    cache = {}

    def get(r):
        if r["run"] not in cache:
            cache[r["run"]] = loader(r)
        return cache[r["run"]]

    def stack(cells, keys):
        ref, S = None, []
        for k in keys:
            ids, y, s, v, p = get(cells[k])
            if ref is None:
                ref = (ids, y, v, p)
            elif not (np.array_equal(ids, ref[0]) and np.array_equal(y, ref[1])):
                raise ValueError(f"run {cells[k]['run']} không cùng tập ảnh NIH với các run khác")
            S.append(s)
        return ref, np.array(S)

    keys_r = sorted(real)
    out = {"n_boot": n_boot, "n_real": len(keys_r), "n_null": len(null), "metrics": {}, "paired_null": {}, "counts": None, "verdict": None}
    if not keys_r:
        out["verdict"] = {"status": "chưa đủ dữ liệu (không có run M1 đã chấm NIH)", "provisional": True, "flags": [], "notes": []}
        return out
    (ids, y, v, p), S = stack(real, keys_r)
    cnt = {}
    for name, m in (("all", np.ones(len(y), bool)), ("PA", v == "PA"), ("AP", v == "AP")):
        pos = m & (y == 1)
        cnt[name] = {"pos_patients": len(set(p[pos])), "pos_images": int(pos.sum()), "neg_images": int((m & (y == 0)).sum())}
    out["counts"] = cnt
    for key in ("auroc_weighted", "auroc", "auroc_PA", "auroc_AP"):
        met = nih_metric(key)
        per = np.array([met(y, s, v) for s in S])
        ci = bootstrap(_mean_stat(met, y, S, v), len(y), n_boot, seed, groups=p)
        out["metrics"][key] = {"mean": float(per.mean()), "sd_runs": float(per.std(ddof=1)) if len(per) > 1 else float("nan"),
                               "lo": ci["lo"], "hi": ci["hi"]}
    keys_n = matched(real, null) if null else []
    if keys_n:
        _, A = stack(real, keys_n)
        _, Z = stack(null, keys_n)
        for key in ("auroc_weighted", "auroc_PA"):
            met = nih_metric(key)
            d = bootstrap(lambda idx: float(np.mean([met(y[idx], s[idx], v[idx]) for s in A]) - np.mean([met(y[idx], s[idx], v[idx]) for s in Z])),
                          len(y), n_boot, seed, groups=p)
            zper = np.array([met(y, s, v) for s in Z])
            rper = [met(y, s, v) for s in A]
            out["paired_null"][key] = {"n_pairs": len(keys_n), "diff": d["point"], "lo": d["lo"], "hi": d["hi"], "null_mean": float(zper.mean()),
                                       "run_level": run_level(np.array(rper) - zper)}
    out["verdict"] = t3_verdict(out, b0_upper, b0_lower)
    return out


def t3_verdict(res: dict, b0_upper: float = B0_NIH_UPPER, b0_lower: float = B0_NIH_LOWER) -> dict:
    """Spec T3 mục 5 (đăng ký trước)."""
    m, c, pn = res["metrics"], res["counts"], res["paired_null"]
    w, pa, ap = m["auroc_weighted"], m["auroc_PA"], m["auroc_AP"]
    flags, notes = [], []
    pa_n = c["PA"]["pos_patients"]
    complete = res["n_real"] >= MIN_PAIRS and pn.get("auroc_weighted", {}).get("n_pairs", 0) >= MIN_PAIRS
    if not pn:
        notes.append("thiếu run null ghép cặp: không đánh giá được 'thật − null'")
    nz = pn.get("auroc_weighted", {}).get("null_mean")
    if nz is not None and nz > NULL_STOP:
        flags.append(f"nghi đường tắt: null cho AUROC {nz:.3f} > {NULL_STOP}")
    if np.isfinite(pa["mean"]) and np.isfinite(ap["mean"]) and ap["mean"] - pa["mean"] > AP_MINUS_PA and pa["lo"] <= 0.5 <= pa["hi"]:
        flags.append(f"nghi đường tắt: AUROC AP ({ap['mean']:.3f}) cao hơn PA ({pa['mean']:.3f}) > {AP_MINUS_PA} và CI PA chứa 0,5")
    width = w["hi"] - w["lo"] if np.isfinite(w["lo"]) else float("nan")
    if pa_n < MIN_POS_PATIENTS or not (np.isfinite(width) and width <= CI_WIDE):
        why = []
        if pa_n < MIN_POS_PATIENTS:
            why.append(f"tầng PA chỉ {pa_n} bệnh nhân dương (< {MIN_POS_PATIENTS})")
        if not (np.isfinite(width) and width <= CI_WIDE):
            why.append(f"CI quá rộng ({_f(width)} > {CI_WIDE})")
        status = "không kết luận: " + "; ".join(why) + " (báo cáo số, không kết luận hướng; không nới ngưỡng)"
    else:
        real_minus_null = pn.get("auroc_weighted", {}).get("diff")
        if (w["mean"] > b0_upper and w["lo"] > 0.5 and real_minus_null is not None and real_minus_null > 0
                and pa["mean"] > 0.5 and pa["lo"] > 0.5):
            status = "có tín hiệu"
        else:
            status = (f"chưa chứng minh (AUROC {w['mean']:.3f} không vượt cận trên B0 metadata {b0_upper:.3f} cùng các điều kiện còn lại; "
                      f"không tách được khỏi metadata)")
    return {"status": status, "provisional": not complete, "flags": flags, "notes": notes}


def t3_markdown(res: dict) -> str:
    v = res["verdict"]
    L = ["# P1-T3: tràn dịch, đích NIH nhi", ""]
    if not res.get("metrics"):
        return "\n".join(L + [f"- {v['status']}"]) + "\n"
    L += [f"M1: {res['n_real']} run; null: {res['n_null']} run. CI 95% bootstrap theo bệnh nhân ({res['n_boot']} lần), trung bình theo run; SD giữa run. Quy tắc: spec P1-T3 mục 5.", "",
          "| chỉ số | AUROC trung bình [CI95] | SD run |", "|---|---|---|"]
    names = {"auroc_weighted": "gộp, trọng số tư thế (chính)", "auroc": "gộp, không trọng số", "auroc_PA": "chỉ PA", "auroc_AP": "chỉ AP"}
    for k, lab in names.items():
        m = res["metrics"][k]
        L.append(f"| {lab} | {m['mean']:.3f} [{_f(m['lo'])}, {_f(m['hi'])}] | {_f(m['sd_runs'])} |")
    c = res["counts"]
    L += ["", f"Bệnh nhân dương: tất cả {c['all']['pos_patients']}, PA {c['PA']['pos_patients']}, AP {c['AP']['pos_patients']}.", ""]
    if res["paired_null"]:
        L += ["| thật − null (ghép cặp) | cặp | Δ [CI95 theo bệnh nhân] | mức run: TB ± SE [CI95], cặp dương (mô tả) | AUROC null |", "|---|---|---|---|---|"]
        for k, d in res["paired_null"].items():
            L.append(f"| {names[k]} | {d['n_pairs']} | {d['diff']:+.3f} [{_f(d['lo'])}, {_f(d['hi'])}] | {_rl(d.get('run_level'))} | {d['null_mean']:.3f} |")
        L.append("")
    L += ["## Kết luận theo quy tắc đăng ký trước", "", f"- **{'[TẠM, chưa đủ 12 cặp] ' if v['provisional'] else ''}{v['status']}**"]
    L += [f"- **{f}**" for f in v["flags"]] + [f"- {n}" for n in v["notes"]]
    return "\n".join(L) + "\n"
