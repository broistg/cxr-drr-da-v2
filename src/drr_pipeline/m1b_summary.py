"""Tổng hợp P1-M1b (biến thể phía nguồn của M1, đông đặc) theo quy tắc đăng ký trước của docs/specs/P1-M1b-source-side-variants.md mục 5 (numpy; không cần torch).

Mọi so sánh là ghép cặp theo (fold nguồn, seed) với M1 gốc (`nall` của T1) và dùng CÙNG lần lấy mẫu lại ảnh. CI của Δ ở mức Bonferroni cho ``n_variants`` biến thể
(sửa đổi 1, 2026-12-06: 2 biến thể => CI 97,5%). Ngưỡng chép từ spec và KHÔNG được sửa sau khi thấy số. Chưa đủ cặp thì kết luận ghi TẠM.
AUROC ensemble (trung bình điểm các run) của biến thể và của M1 cùng số run chỉ để MÔ TẢ (spec mục 4), không vào kết luận hay cổng.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import metrics as Mx
from . import p1_summary as S

VARIANTS = ("m1_vis_onepose", "m1_vis")    # sửa đổi 1 (2026-12-06): gói chính + một ablation; m1_w113, m1_onepose không chạy
N_VARIANTS = len(VARIANTS)                 # hiệu chỉnh Bonferroni (spec mục 5)
EXPECTED_PAIRS = 12                        # 4 fold nguồn x 3 seed (seed 3, 4 chỉ thêm khi "không kết luận": khi đó 20)
MIN_PA_POS = S.MIN_POS_PATIENTS            # tầng PA của NIH cần >= 30 bệnh nhân dương mới xác nhận được
SIGN_OF_VARIANT = {"m1": "consolidation", "m1_onepose": "consolidation", "m1_w113": "consolidation_w113", "m1_vis": "consolidation_vis", "m1_vis_onepose": "consolidation_vis"}
_SIGN_BASE = {"consolidation": "m1", "consolidation_w113": "m1_w113", "consolidation_vis": "m1_vis"}


def variant_of(args: dict) -> Optional[str]:
    """Tên biến thể (hoặc "m1" cho M1 gốc) của một run từ ``metrics.json["args"]``; None nếu cấu hình không thuộc spec."""
    ppc, aug = int(args.get("poses_per_case") or 0), args.get("aug") or "default"
    base = _SIGN_BASE.get(args.get("sign"))
    if base is None:
        return None
    if ppc == 0 and aug == "default":
        return base
    if ppc == 1 and aug == "strong":
        return {"m1": "m1_onepose", "m1_vis": "m1_vis_onepose"}.get(base)        # w113 + onepose không đăng ký
    return None


def discover_m1b(dirs: Sequence) -> List[dict]:
    """Mọi run a0 `--target-fold all`, N tất cả, thuộc một biến thể của spec, trong các thư mục ``dirs`` (M1 gốc: outputs/p1_t1; biến thể: outputs/p1_m1b)."""
    runs = []
    for d in dirs:
        for mp in sorted(Path(d).glob("*/metrics.json")):
            try:
                m = json.loads(mp.read_text(encoding="utf8"))
            except ValueError:
                continue
            a = m.get("args", {})
            if a.get("arm") != "a0" or str(a.get("target_fold")) != "all" or a.get("max_train_cases"):
                continue
            v = variant_of(a)
            if v is None:
                continue
            runs.append({"run": mp.parent.name, "dir": mp.parent, "variant": v, "sign": a.get("sign"), "fold": int(a.get("val_fold", 0)),
                         "seed": int(a.get("seed", 0)), "null": bool(a.get("shuffle_labels")), "best_epoch": m.get("best_epoch"),
                         "epochs_run": m.get("epochs_run")})
    return runs


def _cell(runs, variant: str, null: bool) -> Dict[tuple, dict]:
    out: Dict[tuple, dict] = {}
    for r in sorted(runs, key=lambda r: str(r["dir"]) + r["run"]):        # trùng (fold, seed): giữ run đứng sau (như p1_summary.cell)
        if r["variant"] == variant and r["null"] == null:
            out[(r["fold"], r["seed"])] = r
    return out


def _nih_pa(runs: Sequence[dict], nih_root) -> Optional[dict]:
    """TB AUROC PA trên NIH nhi và số bệnh nhân dương PA (min) của các run, từ ``<nih_root>/<sign>/<run>.json`` (eval_nih.py); None nếu thiếu."""
    vals, pos = [], []
    for r in runs:
        jp = Path(nih_root) / r["sign"] / f"{r['run']}.json"
        if not jp.exists():
            return None
        res = json.loads(jp.read_text(encoding="utf8"))
        vals.append(res["point"]["auroc_PA"]); pos.append(res["counts"]["PA"]["pos_patients"])
    return {"auroc_PA": float(np.mean(vals)), "pa_pos_patients": int(min(pos)), "n_runs": len(vals)} if vals else None


def m1b_analysis(runs: Sequence[dict], loader: Callable[[dict], tuple] = lambda r: S.load_vindr(r["dir"]), n_boot: int = 2000, seed: int = 0,
                 n_variants: int = N_VARIANTS, nih_root=None, expected_pairs: int = EXPECTED_PAIRS, b0_upper: float = S.B0_VINDR_UPPER) -> dict:
    st = S._Stack(loader)
    alpha = 0.05 / max(1, n_variants)
    base = _cell(runs, "m1", False)
    out = {"alpha": alpha, "n_variants": n_variants, "n_boot": n_boot, "baseline_runs": len(base), "variants": []}
    for v in VARIANTS:
        vc = _cell(runs, v, False)
        if not vc:
            continue
        keys = S.matched(base, vc)
        row = {"variant": v, "n_runs": len(vc), "n_pairs": len(keys)}
        if not keys:
            row["verdict"] = {"status": "không có cặp với M1 gốc cùng (fold, seed)", "provisional": True, "notes": [], "stops": []}
            out["variants"].append(row)
            continue
        y, A = st.stack(vc, keys)
        _, B = st.stack(base, keys)
        stat = lambda i: float(np.mean([Mx.auroc(y[i], s[i]) for s in A]) - np.mean([Mx.auroc(y[i], s[i]) for s in B]))   # noqa: E731
        d = S.bootstrap(stat, len(y), n_boot, seed, alpha=alpha)
        per_fold = {}
        for f in sorted({k[0] for k in keys}):
            ix = [i for i, k in enumerate(keys) if k[0] == f]
            per_fold[f] = float(np.mean([Mx.auroc(y, A[i]) - Mx.auroc(y, B[i]) for i in ix]))
        auc_v = np.array([Mx.auroc(y, s) for s in A]); auc_b = np.array([Mx.auroc(y, s) for s in B])
        row.update({"auroc": float(auc_v.mean()), "sd_runs": float(auc_v.std(ddof=1)) if len(auc_v) > 1 else float("nan"), "auroc_m1": float(auc_b.mean()),
                    "diff": d["point"], "lo": d["lo"], "hi": d["hi"], "per_fold": per_fold, "folds_ge": int(sum(x >= S.DELTA_MIN for x in per_fold.values())),
                    "n_folds": len(per_fold), "run_level": S.run_level(list(auc_v - auc_b)),
                    "best_epoch_mean": S._mean([vc[k]["best_epoch"] for k in keys]), "best_epoch_m1": S._mean([base[k]["best_epoch"] for k in keys]),
                    "ap": float(np.mean([Mx.average_precision(y, s) for s in A])),
                    "auroc_ens": float(Mx.auroc(y, np.mean(A, axis=0))), "auroc_ens_m1": float(Mx.auroc(y, np.mean(B, axis=0)))})
        nc = _cell(runs, v, True)
        nkeys = S.matched(vc, nc)
        row["null"] = None
        if nkeys:
            yn, Av = st.stack(vc, nkeys)
            _, Z = st.stack(nc, nkeys)
            ns = lambda i: float(np.mean([Mx.auroc(yn[i], s[i]) for s in Av]) - np.mean([Mx.auroc(yn[i], s[i]) for s in Z]))   # noqa: E731
            nd = S.bootstrap(ns, len(yn), n_boot, seed)
            row["null"] = {"n_pairs": len(nkeys), "auroc_null": float(np.mean([Mx.auroc(yn, z) for z in Z])), "diff": nd["point"], "lo": nd["lo"], "hi": nd["hi"]}
        row["nih"] = None
        if nih_root is not None:
            nv, nb = _nih_pa([vc[k] for k in keys], nih_root), _nih_pa([base[k] for k in keys], nih_root)
            if nv and nb:
                row["nih"] = {"variant": nv, "m1": nb}
        row["verdict"] = m1b_verdict(row, expected_pairs, b0_upper)
        out["variants"].append(row)
    return out


def m1b_verdict(row: dict, expected_pairs: int = EXPECTED_PAIRS, b0_upper: float = S.B0_VINDR_UPPER) -> dict:
    """Quy tắc spec mục 5: "cải thiện" khi Δ chung >= +0,03, Δ >= +0,03 ở >= 3/4 fold, CI (Bonferroni) không chứa 0, thật − null > 0, và NIH PA cùng chiều (nếu đủ bệnh nhân)."""
    notes, stops = [], []
    prov = row["n_pairs"] < expected_pairs
    fold_ok = row["folds_ge"] >= S.FOLDS_MIN
    ci_pos = row["lo"] > 0
    nl = row.get("null")
    if nl and nl["auroc_null"] > S.NULL_STOP:
        stops.append(f"DỪNG: null của {row['variant']} cho AUROC {nl['auroc_null']:.3f} > {S.NULL_STOP} (nghi đường tắt)")
    if fold_ok and ci_pos and row["diff"] >= S.DELTA_MIN:          # (1) đòi cả Δ chung >= +0,03 (sửa đổi 2), không chỉ số fold
        if nl is None:
            status = "chờ null (đủ điều kiện Δ và CI; chưa thể gọi là cải thiện)"
        elif nl["diff"] <= 0:
            status = "không cải thiện (đạt Δ và CI nhưng thật − null không > 0: hàng C, không thêm seed)"
        else:
            nih = row.get("nih")
            if nih is None or nih["variant"]["pa_pos_patients"] < MIN_PA_POS:
                status = "cải thiện trên VinDr, chưa xác nhận trên NIH (thiếu kết quả NIH hoặc tầng PA < 30 bệnh nhân dương)"
            elif nih["variant"]["auroc_PA"] > nih["m1"]["auroc_PA"]:
                status = "cải thiện (cùng chiều trên NIH PA)"
            else:
                status = "không xác nhận (NIH PA ngược chiều: hàng C, không thêm seed)"
    elif row["diff"] < S.DELTA_MIN:
        # Δ chung dưới ngưỡng thực tế: không cải thiện, kể cả khi CI > 0 (sửa đổi 1: trước đây ca 0 < Δ < 0,03 với CI > 0 rơi vào "tăng seed")
        status = "không cải thiện" + (" (Δ > 0 có ý nghĩa nhưng dưới ngưỡng +0,03)" if row["lo"] > 0 else "")
    else:
        status = ("không kết luận (đã đủ 5 seed: dừng, ghi là không kết luận; không đổi ngưỡng)" if row["n_pairs"] >= 20 else
                  "không kết luận (thêm seed 3, 4 MỘT lần: p1_m1b_consolidation_seeds34.yaml + p1_t1_nall_seeds34.yaml; không đổi ngưỡng)")
    gate = row["auroc"] > b0_upper
    notes.append(f"AUROC {row['auroc']:.3f} {'vượt' if gate else 'KHÔNG vượt'} cận trên B0 {b0_upper} (điều kiện cổng DA; không tự mở cổng)")
    return {"status": status, "provisional": prov, "notes": notes, "stops": stops, "above_b0": gate}


def _f(x, d=3):
    return S._f(x, d)


def m1b_markdown(res: dict) -> str:
    L = ["# P1-M1b: biến thể phía nguồn của M1 (đông đặc), đích VinDr-PCXR cross-fit", "",
         f"Ghép cặp theo (fold nguồn, seed) với M1 gốc ({res['baseline_runs']} run). CI của Δ: bootstrap theo ảnh, mức {100 * (1 - res['alpha']):.2f}% "
         f"(Bonferroni cho {res['n_variants']} biến thể, {res['n_boot']} lần). Quy tắc: spec P1-M1b mục 5.", "",
         "| biến thể | cặp | AUROC (SD run) | M1 | Δ [CI] | mức run: TB ± SE [CI95], cặp dương | Δ theo fold | fold Δ ≥ +0,03 | thật − null [CI95] | epoch chọn (biến thể / M1) | ensemble: biến thể / M1 (mô tả) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["variants"]:
        if "diff" not in r:
            L.append(f"| {r['variant']} | {r['n_pairs']} | - | - | - | - | - | - | - | - | - |")
            continue
        pf = ", ".join(f"f{k}: {x:+.3f}" for k, x in sorted(r["per_fold"].items()))
        nl = r["null"]
        nls = f"{nl['diff']:+.3f} [{nl['lo']:+.3f}, {nl['hi']:+.3f}] ({nl['n_pairs']} cặp; null {nl['auroc_null']:.3f})" if nl else "chưa có"
        L.append(f"| {r['variant']} | {r['n_pairs']} | {r['auroc']:.3f} ({_f(r['sd_runs'])}) | {r['auroc_m1']:.3f} | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                 f"{S._rl(r['run_level'])} | {pf} | {r['folds_ge']}/{r['n_folds']} | {nls} | {_f(r['best_epoch_mean'], 1)} / {_f(r['best_epoch_m1'], 1)} | "
                 f"{r['auroc_ens']:.3f} / {r['auroc_ens_m1']:.3f} |")
    L += ["", "## NIH nhi (điều kiện 4: AUROC tầng PA cùng chiều)", ""]
    any_nih = False
    for r in res["variants"]:
        if r.get("nih"):
            any_nih = True
            n = r["nih"]
            L.append(f"- {r['variant']}: PA {n['variant']['auroc_PA']:.3f} so với M1 {n['m1']['auroc_PA']:.3f} (bệnh nhân dương PA, min: {n['variant']['pa_pos_patients']}).")
    if not any_nih:
        L.append("- chưa có kết quả NIH (chạy `eval_nih.py --sign <dấu hiệu> --all --out-root outputs/p1_m1b` cho từng dấu hiệu, và cho M1 gốc), hoặc không đủ run.")
    L += ["", "## Kết luận theo quy tắc đăng ký trước", ""]
    for r in res["variants"]:
        v = r["verdict"]
        L.append(f"- **{r['variant']}: {'[TẠM, chưa đủ cặp] ' if v['provisional'] else ''}{v['status']}**")
        L += [f"  - {n}" for n in v["notes"]] + [f"  - **{s}**" for s in v["stops"]]
    L += ["", f"Số biến thể đã thử: {res['n_variants']} (sửa đổi 1; bản nháp đăng ký 4, đã bỏ m1_w113 và m1_onepose TRƯỚC khi chạy; phải ghi trong báo cáo). "
              "Epoch của biến thể onepose là epoch ngắn (một tư thế/CT), không so trực tiếp với epoch của M1. Báo cáo theo tầng MONOCHROME1/tuổi là bắt buộc: "
              "`scripts/diagnose.py m1-strata --variant <tên> --out-root outputs/p1_m1b --image-stats` (mô tả, không đổi kết luận)."]
    return "\n".join(L) + "\n"
