"""Tổng hợp run M1/M5/M5c/B1 chạy theo cross-fit (numpy; không cần torch). Dùng bởi scripts/summarize_lmmd.py.

Một "lần lặp" (replicate) = các run cùng biến thể, cùng seed (và cùng fold nguồn khi ghép 'full') trên ĐỦ các fold đích; ghép
predictions_test.csv của các fold đích thành MỘT vector điểm trên tập gộp (mỗi ảnh được chấm đúng một lần, D59).
Δ so với M1 tính trên cùng ảnh (CI bootstrap theo ảnh, cùng lần lấy mẫu cho mọi run); SD giữa lần lặp báo riêng (PROTOCOL mục 4).
Thêm theo spec P1-LMMD mục 4–6: Δ(M5 − M5c) (LMMD hay chỉ BatchNorm), cảnh báo sụp nhãn giả (target_pseudo_pos_rate ở epoch được chọn
< 0,02 hoặc > 0,98 ở đa số run), và cùng bảng ở epoch cuối (predictions_test_last.csv). Quy tắc dự phòng (spec mục 5): nếu hơn một nửa số
run M5 chọn epoch <= warm-up (λ = 0 ở epoch 0..warm-up, vì ramp tại warm-up cũng bằng 0) thì M5 được đọc ở epoch cuối.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import metrics as Mx


def variant_of(args: dict) -> Optional[str]:
    arm, sh = args.get("arm"), bool(args.get("shuffle_labels"))
    if args.get("pixel_adapt", "none") != "none" or args.get("adabn") or args.get("seed_labels"):
        return None                                                  # biến thể khác (M2–M4, E13): không thuộc bảng này
    if arm == "a0":
        return "B1" if sh else "M1"
    if arm == "a1":
        g = float(args.get("gamma", 1.0))
        if g == 0:
            return "B1_M5c" if sh else "M5c"
        return "B1_M5" if sh else "M5"
    return None


def read_runs(out_dir, sign: Optional[str] = None) -> List[dict]:
    runs = []
    for m in sorted(Path(out_dir).glob("*/metrics.json")):
        res = json.loads(m.read_text(encoding="utf8"))
        a = res["args"]
        v = variant_of(a)
        if v is None or a.get("select") != "source_val" or (sign and a.get("sign") != sign) or not a.get("crossfit"):
            continue
        pred = _read_pred(m.parent / "predictions_test.csv")
        last = m.parent / "predictions_test_last.csv"
        pred_last = _read_pred(last) if last.exists() else None
        hist = res.get("history") or []
        be = res.get("best_epoch")
        sel = next((h for h in hist if h.get("epoch") == be), {})
        runs.append({"variant": v, "seed": int(a["seed"]), "val_fold": int(a["val_fold"]), "target_fold": int(a["target_fold"]),
                     "warmup": int(a.get("warmup_epochs", 0)), "pred": pred, "pred_last": pred_last, "run": res["run"],
                     "best_epoch": be, "n_epochs": res.get("epochs"),
                     "pseudo_sel": res.get("selected_target_pseudo_pos_rate", sel.get("target_pseudo_pos_rate"))})
    return runs


def _read_pred(path: Path) -> Dict[str, Tuple[int, float]]:
    with open(path, encoding="utf8", newline="") as f:
        return {r["image_id"]: (int(r["label"]), float(r["score"])) for r in csv.DictReader(f) if r["role"] in ("positive", "negative")}


def run_diagnostics(runs: List[dict], lo: float = 0.02, hi: float = 0.98) -> Dict[str, dict]:
    """Theo biến thể: epoch được chọn (min/trung vị/max), số run chọn epoch <= warm-up (λ còn bằng 0), số run nhãn giả sụp ở epoch được chọn."""
    out: Dict[str, dict] = {}
    for v in sorted({r["variant"] for r in runs}):
        rs = [r for r in runs if r["variant"] == v]
        be = [r["best_epoch"] for r in rs if r.get("best_epoch") is not None]
        row = {"n_runs": len(rs)}
        if be:
            row.update(best_epoch_min=int(min(be)), best_epoch_median=float(np.median(be)), best_epoch_max=int(max(be)),
                       n_epochs=rs[0].get("n_epochs"), n_selected_in_warmup=int(sum(r["best_epoch"] <= r["warmup"] for r in rs
                                                                                  if r.get("best_epoch") is not None)))
        ps = [r["pseudo_sel"] for r in rs if r.get("pseudo_sel") is not None]
        if ps:
            n_col = int(sum(p < lo or p > hi for p in ps))
            row.update(pseudo_pos_rate_median=float(np.median(ps)), n_pseudo_collapsed=n_col, pseudo_collapse_warning=n_col > len(ps) / 2)
        out[v] = row
    return out


def replicates(runs: List[dict], pairing: str) -> Dict[str, Dict[Tuple, Dict[str, Tuple[int, float, int]]]]:
    """{variant: {replicate key: {image_id: (label, score, target_fold)}}}; key = (seed,) khi 'paired', (seed, val_fold) khi 'full'."""
    out: Dict[str, Dict[Tuple, Dict]] = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        key = (r["seed"],) if pairing == "paired" else (r["seed"], r["val_fold"])
        dst = out[r["variant"]][key]
        for i, (y, s) in r["pred"].items():
            assert i not in dst, f"ảnh {i} được chấm hai lần trong {r['variant']} {key}: kiểm tra --pairing"
            dst[i] = (y, s, r["target_fold"], r["val_fold"])
    return out


def matrix(reps: Dict[Tuple, Dict], ids: List[str]):
    keys = sorted(reps)
    S = np.array([[reps[k][i][1] for i in ids] for k in keys])
    return S, keys


def summarize(runs: List[dict], pairing: str = "paired", n_boot: int = 2000, min_delta: float = 0.03) -> dict:
    """Bảng chính (checkpoint source_val) + ``last_epoch`` (cùng cách tính; None nếu có run thiếu predictions_test_last.csv) + ``reading``."""
    res = _table(runs, pairing, n_boot, min_delta)
    res["diagnostics"] = run_diagnostics(runs)
    missing = sorted(r["run"] for r in runs if r.get("pred_last") is None)
    res["runs_without_last"] = missing
    res["last_epoch"] = None if missing else _table([dict(r, pred=r["pred_last"]) for r in runs], pairing, n_boot, min_delta)
    res["reading"] = reading_rule(res)
    res["verdict"] = verdict(res, min_delta)
    res["gates"] = gates(res)
    return res


def reading_rule(res: dict) -> Optional[dict]:
    """Spec P1-LMMD mục 5: bảng nào dùng để đọc M5, và Δ nào trái dấu giữa hai bảng. None nếu không có run M5 ghi best_epoch."""
    g = res["diagnostics"].get("M5") or {}
    if "n_selected_in_warmup" not in g:
        return None
    fallback = g["n_selected_in_warmup"] > g["n_runs"] / 2
    opposite = []
    last = res.get("last_epoch")
    if last:
        pairs = [("M5 − M1", res["variants"].get("M5", {}).get("delta_vs_M1"), last["variants"].get("M5", {}).get("delta_vs_M1")),
                 ("M5 − M5c", res.get("m5_minus_m5c"), last.get("m5_minus_m5c"))]
        opposite = [name for name, a, b in pairs if a and b and a["diff"] * b["diff"] < 0]
    return {"n_selected_in_warmup": g["n_selected_in_warmup"], "n_runs": g["n_runs"], "use_last_epoch": bool(fallback),
            "opposite_sign": opposite}


def _decide(table: dict, min_delta: float, need: int, n_groups: int, null_name: str) -> dict:
    """PROTOCOL mục 4 cho M5 so với M1 trên MỘT bảng: có hiệu quả khi Δ ≥ min_delta ở ≥ need/n_groups fold nguồn VÀ CI ghép cặp của Δ gộp không
    chứa 0 VÀ "thật − null" dương ở chính các fold đó. Không có hiệu quả khi CI của Δ gộp nằm trong (−min_delta, +min_delta). Còn lại: không kết luận."""
    row = (table.get("variants") or {}).get("M5")
    if not row or "delta_vs_M1" not in row:
        return {"status": "CHƯA ĐỌC ĐƯỢC", "why": "thiếu M5 hoặc M1"}
    d, per, nul = row["delta_vs_M1"], row.get("delta_per_source_fold") or {}, row.get("null_per_source_fold")
    out = {"delta": d["diff"], "ci": [d["lo"], d["hi"]], "delta_per_source_fold": per, "n_groups": len(per),
           "ci_excludes_zero": bool(d["lo"] > 0 or d["hi"] < 0)}
    none_effect = d["lo"] > -min_delta and d["hi"] < min_delta     # chỉ cần Δ gộp: không đòi null hay đủ fold, nên đọc được khi chưa chạy M5c / null M5
    ready = len(per) >= n_groups and nul is not None
    if ready:
        good = [g for g, x in per.items() if x >= min_delta]
        good_null = [g for g in good if nul.get(g, -1) > 0]
        out.update(folds_ge_min_delta=len(good), folds_ge_min_delta_and_real_gt_null=len(good_null))
        if len(good_null) >= need and d["lo"] > 0:
            return {**out, "status": "CÓ HIỆU QUẢ"}
    if none_effect:
        return {**out, "status": "KHÔNG CÓ HIỆU QUẢ"}
    if not ready:
        why = (f"chỉ có {len(per)}/{n_groups} fold nguồn đủ dữ liệu" if len(per) < n_groups
               else f"thiếu {null_name} (null của M5): không kiểm được 'thật − null'")
        return {**out, "status": "CHƯA ĐỌC ĐƯỢC", "why": why}
    return {**out, "status": "KHÔNG KẾT LUẬN"}


def gates(res: dict, b0_upper: float = 0.688, null_max: float = 0.60) -> dict:
    """Cổng dừng của trình tự chạy từng bước (spec P1-LMMD-m5-v2 mục 3b), tính từ ĐÚNG những run đã có. Ngưỡng viết trước, lấy từ tài liệu:
    b0_upper = cận trên CI của B0 cross-fit đông đặc (P1-NEG mục 4, P1-T5), null_max = ngưỡng dừng của T1 mục 5(b)."""
    V = res.get("variants") or {}
    g: Dict[str, dict] = {}
    m1, b1 = V.get("M1"), V.get("B1")
    if m1 and b1 and m1.get("real_minus_null"):
        rn = m1["real_minus_null"]
        sig = m1["mean"] > b0_upper and rn["lo"] > 0
        short = b1["mean"] > null_max
        g["bước1_M1"] = {"m1_auroc": m1["mean"], "b0_upper": b0_upper, "m1_minus_b1": rn["diff"], "m1_minus_b1_ci": [rn["lo"], rn["hi"]],
                         "b1_auroc": b1["mean"], "null_shortcut": short, "pass": bool(sig and not short),
                         "action": ("TIẾP TỤC bước 2 (M5)" if sig and not short else
                                    "DỪNG: null > " + f"{null_max:g} (đường tắt chưa hiểu)" if short else
                                    "DỪNG: M1 không vượt cận trên B0 hoặc không thắng null; thích nghi miền không diễn giải được (PLAN_PHASE1: DA chỉ mở khi M1 có tín hiệu)")}
    vd = res.get("verdict") or {}
    st = (vd.get("m5_vs_m1") or {}).get("status")
    if st and "M5" in V:
        done3 = "M5c" in V and "B1_M5" in V
        g["bước2_M5"] = {"status": st, "pass": st != "CHƯA ĐỌC ĐƯỢC", "action": (
            "DỪNG, KẾT LUẬN CUỐI: không có hiệu quả (CI của Δ(M5 − M1) trong ±ngưỡng; M5c và null M5 không đổi được kết luận này)"
            if st == "KHÔNG CÓ HIỆU QUẢ" else "ĐÃ ĐỦ bước 3: đọc kết luận" if done3 else "TIẾP TỤC bước 3 (M5c và null của M5)")}
    return g


def verdict(res: dict, min_delta: float = 0.03, need: int = 3, n_groups: int = 4) -> dict:
    """Kết luận máy móc theo spec P1-LMMD-v2 mục 6 (ngưỡng viết trước; không có đối số nào được chỉnh sau khi thấy số). Chọn bảng theo ``reading``
    (dự phòng epoch cuối nếu hơn nửa M5 chọn epoch ≤ warm-up), Δ trái dấu giữa hai checkpoint thì "không kết luận"."""
    rd = res.get("reading") or {}
    use_last = bool(rd.get("use_last_epoch"))
    table = res.get("last_epoch") if use_last else res
    if table is None:
        return {"status": "CHƯA ĐỌC ĐƯỢC", "why": "quy tắc dự phòng cần bảng epoch cuối nhưng thiếu predictions_test_last.csv", "table": "epoch cuối"}
    v = {"table": "epoch cuối (dự phòng)" if use_last else "source_val", "min_delta": min_delta, "need": f"{need}/{n_groups} fold nguồn",
         "m5_vs_m1": _decide(table, min_delta, need, n_groups, "B1_M5")}
    opp = rd.get("opposite_sign") or []
    if not use_last and "M5 − M1" in opp and v["m5_vs_m1"]["status"] != "CHƯA ĐỌC ĐƯỢC":
        v["m5_vs_m1"]["status"] = "KHÔNG KẾT LUẬN"
        v["m5_vs_m1"]["why"] = "Δ(M5 − M1) trái dấu giữa source_val và epoch cuối"
    d = table.get("m5_minus_m5c")
    attr = None
    if v["m5_vs_m1"]["status"] == "CÓ HIỆU QUẢ" and d:
        if not use_last and "M5 − M5c" in opp:
            attr = "KHÔNG KẾT LUẬN (Δ(M5 − M5c) trái dấu giữa hai checkpoint)"
        elif d["lo"] > 0:
            attr = "LMMD LÀ NGUYÊN NHÂN (CI của Δ(M5 − M5c) không chứa 0, dương)"
        elif d["hi"] < 0:
            attr = "M5c TỐT HƠN M5 (CI của Δ(M5 − M5c) âm): lợi không đến từ LMMD"
        else:
            attr = "LỢI ĐẾN TỪ BatchNorm/ảnh đích, không phân biệt được LMMD (CI của Δ(M5 − M5c) chứa 0)"
    v["attribution"] = attr
    v["delta_m5_minus_m5c"] = None if not d else {"diff": d["diff"], "ci": [d["lo"], d["hi"]]}
    warns = []
    dg = (res.get("diagnostics") or {}).get("M5") or {}
    if dg.get("pseudo_collapse_warning"):
        warns.append("nhãn giả sụp (tỉ lệ dương < 0,02 hoặc > 0,98) ở đa số run M5")
    b1, b1m = (table["variants"].get(k) for k in ("B1", "B1_M5"))
    if b1 and b1m and b1m["mean"] - b1["mean"] > min_delta:
        warns.append(f"null của M5 cao hơn null của M1 {b1m['mean'] - b1['mean']:+.3f}: LMMD tự tạo tín hiệu từ cấu trúc ảnh đích (đường tắt)")
    v["warnings"] = warns
    return v


def _table(runs: List[dict], pairing: str, n_boot: int, min_delta: float) -> dict:
    reps = replicates(runs, pairing)
    if "M1" not in reps:
        raise ValueError("chưa có run M1: không tính được Δ")
    full = [set(d) for v in reps.values() for d in v.values()]
    ids = sorted(set.intersection(*full))                     # chỉ ảnh mọi lần lặp đều chấm (lần lặp thiếu fold sẽ làm tập này nhỏ lại)
    if not ids:
        raise ValueError("không có ảnh chung giữa các lần lặp")
    any_rep = next(iter(reps["M1"].values()))
    y = np.array([any_rep[i][0] for i in ids])
    tf = np.array([any_rep[i][2] for i in ids])
    vf = np.array([any_rep[i][3] for i in ids])
    mats = {v: matrix(d, ids) for v, d in reps.items()}
    res = {"n_images": len(ids), "n_pos": int(y.sum()), "pairing": pairing, "variants": {}}
    S1 = mats["M1"][0]

    def per_source_delta(S, S0, keys):
        """PROTOCOL mục 4: "fold" = fold CT nguồn. Δ theo từng fold nguồn g (trung bình các seed). 'paired': ảnh có fold nguồn g (các fold đích
        ghép với g); 'full': các lần lặp có val_fold g trên mọi ảnh. Nhóm không có đủ cả hai lớp bị bỏ."""
        out = {}
        for g in sorted({k[1] for k in keys} if pairing == "full" else set(vf.tolist())):
            if pairing == "full":
                rows, m = [i for i, k in enumerate(keys) if k[1] == g], np.ones(len(ids), bool)
            else:
                rows, m = list(range(len(keys))), vf == g
            if not (0 < y[m].sum() < m.sum()):
                continue
            out[str(g)] = float(np.mean([Mx.auroc(y[m], S[i][m]) for i in rows]) - np.mean([Mx.auroc(y[m], S0[i][m]) for i in rows]))
        return out

    def per_fold_delta(S, S0):
        out = []
        for f in sorted(set(tf.tolist())):
            m = tf == f
            if 0 < y[m].sum() < m.sum():
                out.append(float(np.mean([Mx.auroc(y[m], s[m]) for s in S]) - np.mean([Mx.auroc(y[m], s[m]) for s in S0])))
        return out

    for v, (S, keys) in mats.items():
        row = {"n_rep": len(keys), **Mx.seed_mean_bootstrap(Mx.auroc, y, S, n_boot)}
        if v != "M1":
            row["delta_vs_M1"] = Mx.paired_seed_mean_diff(Mx.auroc, y, S, S1, n_boot)
            per_fold = per_fold_delta(S, S1)
            row["delta_per_target_fold"] = per_fold
            row["folds_ge_min_delta"] = int(sum(d >= min_delta for d in per_fold))     # fold ĐÍCH: chỉ mô tả
            row["delta_per_source_fold"] = per_source_delta(S, S1, keys)               # fold NGUỒN: quy tắc PROTOCOL mục 4
        null = {"M1": "B1", "M5": "B1_M5", "M5c": "B1_M5c"}.get(v)
        if null in mats:
            row["real_minus_null"] = Mx.paired_seed_mean_diff(Mx.auroc, y, S, mats[null][0], n_boot)
            row["null_per_source_fold"] = per_source_delta(S, mats[null][0], keys)
        res["variants"][v] = row
    if "M5" in mats and "M5c" in mats:                       # spec mục 5: "LMMD là nguyên nhân" cần CI của Δ(M5 − M5c) không chứa 0
        d = Mx.paired_seed_mean_diff(Mx.auroc, y, mats["M5"][0], mats["M5c"][0], n_boot)
        res["m5_minus_m5c"] = {**d, "delta_per_target_fold": per_fold_delta(mats["M5"][0], mats["M5c"][0])}
    return res


def _table_markdown(res: dict, checkpoint: str, min_delta: float) -> List[str]:
    L = [f"Tập gộp: {res['n_images']} ảnh ({res['n_pos']} dương); ghép fold '{res['pairing']}'. Checkpoint: {checkpoint}.", "",
         "| Biến thể | số lần lặp | AUROC TB [CI 95% theo ảnh] | SD giữa lần lặp | Δ so với M1 [CI ghép cặp] | fold đích Δ ≥ "
         f"{min_delta:g} | thật − null [CI] |", "|---|---|---|---|---|---|---|"]
    order = ["M1", "M5", "M5c", "B1", "B1_M5", "B1_M5c"]
    for v in sorted(res["variants"], key=lambda k: order.index(k) if k in order else 99):
        r = res["variants"][v]
        d = r.get("delta_vs_M1")
        n = r.get("real_minus_null")
        L.append(f"| {v} | {r['n_rep']} | {r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {r['sd_runs']:.3f} | "
                 + (f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if d else "-") + " | "
                 + (f"{r['folds_ge_min_delta']}/{len(r['delta_per_target_fold'])}" if d else "-") + " | "
                 + (f"{n['diff']:+.3f} [{n['lo']:+.3f}, {n['hi']:+.3f}]" if n else "-") + " |")
    d = res.get("m5_minus_m5c")
    if d:
        L += ["", f"Δ(M5 − M5c) = {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] (CI ghép cặp theo ảnh); theo fold đích: "
              + ", ".join(f"{x:+.3f}" for x in d["delta_per_target_fold"])]
    return L


def to_markdown(res: dict, min_delta: float = 0.03) -> str:
    order = ["M1", "M5", "M5c", "B1", "B1_M5", "B1_M5c"]
    L = ["## Epoch được chọn (kết quả chính)", ""] + _table_markdown(res, "source_val", min_delta)
    L += ["", "## Epoch cuối (báo kèm)", ""]
    if res.get("last_epoch"):
        L += _table_markdown(res["last_epoch"], "epoch cuối", min_delta)
    else:
        L += [f"Không lập được: {len(res.get('runs_without_last') or [])} run thiếu predictions_test_last.csv."]
    rd = res.get("reading")
    if rd:
        L += ["", f"**Quy tắc đọc (spec mục 5):** {rd['n_selected_in_warmup']}/{rd['n_runs']} run M5 chọn epoch ≤ warm-up. "
              + ("Hơn một nửa: đọc Δ(M5 − M1) và Δ(M5 − M5c) ở bảng EPOCH CUỐI (quy tắc dự phòng)."
                 if rd["use_last_epoch"] else "Không quá một nửa: đọc theo bảng source_val.")]
        if rd["use_last_epoch"] and not res.get("last_epoch"):
            L += ["**CHƯA ĐỌC ĐƯỢC:** quy tắc dự phòng cần bảng epoch cuối."]
        if not rd["use_last_epoch"] and rd["opposite_sign"]:
            L += [f"**KHÔNG KẾT LUẬN** cho {', '.join(rd['opposite_sign'])}: trái dấu giữa source_val và epoch cuối."]
    diag = res.get("diagnostics") or {}
    if diag:
        L += ["", "| Biến thể | run | epoch chọn (min / trung vị / max; tổng) | chọn epoch ≤ warm-up | nhãn giả dương (trung vị) | run sụp nhãn giả |",
              "|---|---|---|---|---|---|"]
        for v in sorted(diag, key=lambda k: order.index(k) if k in order else 99):
            g = diag[v]
            ep = (f"{g['best_epoch_min']} / {g['best_epoch_median']:g} / {g['best_epoch_max']}; {g['n_epochs']}"
                  if "best_epoch_min" in g else "-")
            ps = f"{g['pseudo_pos_rate_median']:.3f}" if "pseudo_pos_rate_median" in g else "-"
            col = (f"{g['n_pseudo_collapsed']}/{g['n_runs']}" + (" **CẢNH BÁO**" if g["pseudo_collapse_warning"] else "")
                   if "n_pseudo_collapsed" in g else "-")
            L.append(f"| {v} | {g['n_runs']} | {ep} | {g.get('n_selected_in_warmup', '-')} | {ps} | {col} |")
    vd = res.get("verdict")
    if vd:
        m = vd.get("m5_vs_m1") or {}
        L += ["", "## Kết luận máy móc (quy tắc đăng ký trước, PROTOCOL mục 4; bảng đọc: " + str(vd.get("table")) + ")", ""]
        L += [f"- **M5 so với M1: {m.get('status', vd.get('status'))}**" + (f" ({m['why']})" if m.get("why") else vd.get("why", ""))]
        if "delta" in m:
            L += [f"- Δ gộp = {m['delta']:+.3f} [{m['ci'][0]:+.3f}, {m['ci'][1]:+.3f}]; Δ theo fold nguồn: "
                  + ", ".join(f"f{g}: {x:+.3f}" for g, x in m["delta_per_source_fold"].items())
                  + (f"; fold nguồn có Δ ≥ {vd['min_delta']:g}: {m['folds_ge_min_delta']}/{m['n_groups']}, "
                     f"trong đó thật − null > 0: {m['folds_ge_min_delta_and_real_gt_null']} (cần {vd['need']})"
                     if "folds_ge_min_delta" in m else "")]
        if vd.get("attribution"):
            L += [f"- Nguồn gốc: **{vd['attribution']}**"]
        L += [f"- CẢNH BÁO: {w}" for w in vd.get("warnings", [])]
    gt = res.get("gates") or {}
    if gt:
        L += ["", "## Cổng dừng của trình tự chạy từng bước (spec mục 3b)", ""]
        for k, x in gt.items():
            L += [f"- **{k}: {'ĐẠT' if x['pass'] else 'KHÔNG ĐẠT'}** → {x['action']}"]
    L += ["", "Đọc theo quy tắc đăng ký trước (docs/specs/P1-LMMD-m5-v2.md), không theo bảng này một mình. M5c không phải source-only sạch."]
    return "\n".join(L)
