"""P1-K1: tiền huấn luyện DRR rồi tinh chỉnh với K nhãn đích (docs/specs/P1-K1-drr-pretrain-klabels.md, sửa đổi 1).

Phần numpy (không cần torch): hằng số đăng ký, ghép checkpoint cho ô, chọn bộ K nhãn, logistic cho các nhánh probe, kiểm gần trùng, tổng hợp và luật đọc.
Phần torch (``finetune``, ``features``) nhập torch bên trong hàm.

Ô thí nghiệm = (fold đích k, seed s), k in 0..4, s in 0..2. Mọi nhánh trong cùng (k, s, K) dùng CÙNG bộ ảnh có nhãn và CÙNG chuỗi batch (ghép cặp).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import metrics as Mx

# ---- cấu hình đăng ký (spec mục 3), không đổi sau khi thấy số
K_VALUES: Tuple = (10, 20, 40, "all")
K_MAIN = 20
NEG_RATIO = 3
STEPS = 300
BATCH = 32
LR = 1e-4
WD = 1e-4
POS_WEIGHT = 3.0
LOGREG_C = 1.0
TARGET_FOLDS = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)
N_SOURCE_FOLDS = 4
SPLIT_SEED = 0                 # val của split_for_fold cố định (chỉ ngưỡng phụ); bộ K nhãn lấy từ train_labeled
SUBSET_SEED = 2026_12_11       # gốc rng của bộ K nhãn (cố định trước khi chạy)
# ---- luật đọc (spec mục 5)
DELTA_MIN = 0.03
FOLDS_MIN = 3                  # >= 3/5 fold đích
SK_MARGIN = -0.02              # (d) cận dưới CI của P-K - S-K > -0,02
NOREAD_MAX = 0.60              # T-K và L-K ở K = tất cả đều < 0,60 -> không đọc
NEARDUP_R = 0.98
NEARDUP_WARN = 0.05

FINETUNE_ARMS = ("P", "N", "T")          # khởi tạo M1 / null / ImageNet, tinh chỉnh toàn mạng
PROBE_ARMS = ("L", "PL", "B0", "S")      # ImageNet đóng băng, M1 đóng băng, 7 yếu tố B0, [logit M1 + B0]
ARM_NAMES = {"P": "P-K (M1 → tinh chỉnh)", "N": "N-K (null → tinh chỉnh)", "T": "T-K (ImageNet → tinh chỉnh)", "L": "L-K (ImageNet đóng băng + logistic)",
             "PL": "PL-K (M1 đóng băng + logistic, mô tả)", "B0": "B0-K (7 yếu tố B0)", "S": "S-K (logit M1 + B0)"}
COMPARE = ("T", "L", "N", "B0", "S")     # Δ = P-K - X-K

# ---- P1-K2 (docs/specs/P1-K2-r1-init-klabels.md): nhánh A = khởi tạo từ best.pt của R1 (NIH người lớn thật), tinh chỉnh cùng cách; KHÔNG nằm trong FINETUNE_ARMS
# để suite K1 (mặc định mọi nhánh) không đổi và không đòi checkpoint R1.
K2_ARMS = ("A",)
ARM_NAMES["A"] = "A-K (R1 thật → tinh chỉnh)"
K2_EQ = 0.03                             # ngưỡng tương đương (cùng R1)
K2_COMPARE = ("P", "T", "N")             # Δ = A-K - X-K; chính là A - P

# ---- P1-K3b (docs/specs/P1-K3-complementarity-nullinit.md): nhánh AN = khởi tạo từ Null-R1 (nhãn NIH xáo), tinh chỉnh cùng cách. Chỉ có Null-R1 seed 0, fold giữ ra 0..3:
# ô (k, s) dùng ``r1_consolidation_f{k mod 4}_s0_shuffled`` cho MỌI seed s (quy tắc cố định trước); seed s chỉ đổi chuỗi batch tinh chỉnh.
K3B_ARMS = ("AN",)
ARM_NAMES["AN"] = "AN-K (Null-R1 → tinh chỉnh)"
NULL_R1_SEED = 0

# ---- P1-K3a2 (docs/specs/P1-K3-complementarity-nullinit.md mục 2b): đối chứng ensemble CÔNG BẰNG = cùng bộ K nhãn và cùng chuỗi batch của ô (k, s), chỉ đổi checkpoint khởi tạo:
# P2 / A2 khởi tạo từ M1 / R1 seed (s + 1) mod 3 (cùng fold nguồn k mod 4). KHÔNG nằm trong mặc định của K1/K2.
K3A2_ARMS = ("P2", "A2")
ARM_NAMES["P2"] = "P2-K (M1 seed khác → tinh chỉnh)"
ARM_NAMES["A2"] = "A2-K (R1 seed khác → tinh chỉnh)"
INIT_SHIFT = 1


def shifted_seed(seed: int, n_seeds: int = 3) -> int:
    """Seed của checkpoint khởi tạo cho nhánh P2/A2 của ô seed ``seed`` (quy tắc cố định trước)."""
    return (int(seed) + INIT_SHIFT) % n_seeds


def k_label(K) -> str:
    return "all" if K == "all" else str(int(K))


def init_run_name(target_fold: int, seed: int, null: bool, sign: str = "consolidation") -> str:
    """Run M1 (hoặc null) N = tất cả của T1 dùng làm khởi tạo cho ô (k, s): fold CT nguồn = k mod 4, cùng seed (quy tắc cố định trước, spec mục 2)."""
    return f"a0_moderate_ap_f{target_fold % N_SOURCE_FOLDS}_s{seed}_{sign}_cfall" + ("_shuffled" if null else "") + "_selsrc"


def check_init_run(run_dir: Path, null: bool) -> dict:
    """Kiểm checkpoint khởi tạo đúng loại (a0, N tất cả, crossfit all, nhãn xáo đúng). Trả args để ghi vào metrics."""
    run_dir = Path(run_dir)
    if not (run_dir / "best.pt").exists():
        raise FileNotFoundError(f"thiếu {run_dir / 'best.pt'}: cần checkpoint M1/null N = tất cả của T1 (hoặc bản chạy lại, spec mục 2)")
    a = json.loads((run_dir / "metrics.json").read_text(encoding="utf8"))["args"]
    bad = []
    if a.get("arm") != "a0":
        bad.append(f"arm={a.get('arm')}")
    if a.get("max_train_cases"):
        bad.append(f"max_train_cases={a.get('max_train_cases')}")
    if bool(a.get("shuffle_labels")) != null:
        bad.append(f"shuffle_labels={a.get('shuffle_labels')}")
    if str(a.get("target_fold")) != "all":
        bad.append(f"target_fold={a.get('target_fold')}")
    if a.get("select") != "source_val":
        bad.append(f"select={a.get('select')}")
    if bad:
        raise ValueError(f"{run_dir.name}: không phải run M1/null N = tất cả đúng cấu hình T1 ({', '.join(bad)})")
    return {"run": run_dir.name, "dir": str(run_dir), "patience": a.get("patience"), "val_fold": a.get("val_fold"), "seed": a.get("seed")}


def r1_run_name(target_fold: int, seed: int, sign: str = "consolidation", null: bool = False) -> str:
    """Run R1 (train_real_src.py) dùng làm khởi tạo nhánh A của ô (k, s): fold NIH giữ ra = k mod 4, cùng seed (quy tắc cố định trước, spec K2 mục 2).
    ``null`` (nhánh AN, K3b): run Null-R1 ``..._s0_shuffled``, seed của run luôn là NULL_R1_SEED bất kể seed của ô."""
    if null:
        return f"r1_{sign}_f{target_fold % N_SOURCE_FOLDS}_s{NULL_R1_SEED}_shuffled"
    return f"r1_{sign}_f{target_fold % N_SOURCE_FOLDS}_s{seed}"


def check_r1_run(run_dir: Path, target_fold: int, seed: int, null: bool = False) -> dict:
    """Kiểm checkpoint R1 đúng loại (R1 thật, không xáo nhãn, không giới hạn ảnh, đúng fold giữ ra và seed). Trả mô tả để ghi vào metrics."""
    run_dir = Path(run_dir)
    if not (run_dir / "best.pt").exists():
        raise FileNotFoundError(f"thiếu {run_dir / 'best.pt'}: cần checkpoint R1 (outputs/p1_r1, spec K2 mục 6)")
    a = json.loads((run_dir / "metrics.json").read_text(encoding="utf8"))["args"]
    bad = []
    if a.get("arm") != "r1":
        bad.append(f"arm={a.get('arm')}")
    if bool(a.get("shuffle_labels")) != null:
        bad.append(f"shuffle_labels={a.get('shuffle_labels')} (cần {null})")
    if a.get("max_train"):
        bad.append(f"max_train={a.get('max_train')}")
    if int(a.get("val_fold", -1)) != target_fold % N_SOURCE_FOLDS:
        bad.append(f"val_fold={a.get('val_fold')}")
    if int(a.get("seed", -1)) != (NULL_R1_SEED if null else seed):
        bad.append(f"seed={a.get('seed')}")
    if bad:
        raise ValueError(f"{run_dir.name}: không phải run R1 đúng cấu hình cho ô (k={target_fold}, s={seed}) ({', '.join(bad)})")
    return {"run": run_dir.name, "dir": str(run_dir), "val_fold": a.get("val_fold"), "seed": a.get("seed")}


def select_labeled(y: np.ndarray, target_fold: int, seed: int, K, neg_ratio: int = NEG_RATIO) -> np.ndarray:
    """Chỉ số (trong train_labeled) của bộ K nhãn: K ảnh dương + neg_ratio x (số dương) ảnh âm, ngẫu nhiên theo (k, s).
    Lồng nhau theo K (cùng một hoán vị cho mọi K của một ô) để đường cong theo K ít nhiễu; K = 'all' lấy mọi ảnh dương."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng([SUBSET_SEED, int(target_fold), int(seed)])
    pos, neg = rng.permutation(np.where(y == 1)[0]), rng.permutation(np.where(y == 0)[0])
    kp = len(pos) if K == "all" else int(K)
    if kp > len(pos):
        raise ValueError(f"K = {kp} > {len(pos)} ảnh dương có nhãn")
    kn = neg_ratio * kp
    if kn > len(neg):
        raise ValueError(f"cần {kn} ảnh âm, chỉ có {len(neg)}")
    return np.sort(np.concatenate([pos[:kp], neg[:kn]]))


def batch_seed(target_fold: int, seed: int, K) -> int:
    """Một số nguyên cho torch.manual_seed và rng lấy batch: như nhau cho mọi nhánh trong (k, s, K) (ghép cặp)."""
    return int(np.random.default_rng([SUBSET_SEED, int(target_fold), int(seed), 999 if K == "all" else int(K)]).integers(0, 2**31 - 1))


# ---------------------------------------------------------------------------------------------- logistic (CPU)
def logreg_scores(Xtr, ytr, Xte_list: Sequence[np.ndarray], C: float = LOGREG_C, return_fit: bool = False):
    """Logistic L2 (C cố định), đặc trưng chuẩn hoá bằng trung bình/độ lệch của TẬP K NHÃN; trả logit cho từng mảng trong Xte_list."""
    from . import probe as Pr
    Xtr = np.asarray(Xtr, float)
    mu, sd = Pr.standardize_fit(Xtr)
    w, b = Pr.fit_logreg(Pr.standardize(Xtr, mu, sd), np.asarray(ytr, float), C)
    scores = [Pr.predict_logit(Pr.standardize(np.asarray(X, float), mu, sd), w, b) for X in Xte_list]
    if return_fit:
        return scores, {"mu": mu, "sd": sd, "w": w, "b": b}
    return scores


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------------------------- torch
def features(net, x_uint8: np.ndarray, bs: int = 64) -> np.ndarray:
    """GAP 512-d của Net (eval, không tăng cường)."""
    import torch
    net.model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_uint8), bs):
            with torch.autocast(**net.amp):
                out.append(net.features(net.to_input(net.tensor(x_uint8[i:i + bs]))).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def finetune(net, x: np.ndarray, y: np.ndarray, bseed: int, steps: int = STEPS, batch: int = BATCH, lr: float = LR, wd: float = WD,
             pos_weight: float = POS_WEIGHT, log_every: int = 10) -> List[float]:
    """Tinh chỉnh toàn mạng ``steps`` bước cố định; batch lấy mẫu CÓ HOÀN LẠI từ (x, y); AdamW + cosine theo bước; checkpoint = bước cuối.
    Trả loss trung bình mỗi ``log_every`` bước (để kiểm 'loss có giảm')."""
    import torch
    import torch.nn as nn
    dev, model = net.dev, net.model
    torch.manual_seed(bseed)
    rng = np.random.default_rng(bseed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=dev))
    yt = np.asarray(y, np.float32)
    losses, acc = [], []
    model.train()
    for step in range(steps):
        idx = rng.integers(0, len(x), batch)
        xb, yb = net.tensor(x[idx]), torch.from_numpy(yt[idx]).to(dev)
        with torch.autocast(**net.amp):
            loss = lossf(model(net.to_input(net.augment(xb))).squeeze(1).float(), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        acc.append(float(loss.detach()))
        if len(acc) == log_every:
            losses.append(float(np.mean(acc))); acc = []
    if acc:
        losses.append(float(np.mean(acc)))
    model.eval()
    return losses


def loss_decreased(losses: Sequence[float], n: int = 3) -> bool:
    """Loss TB của n mốc cuối < n mốc đầu (kiểm lỗi huấn luyện, spec mục 5 'không đọc')."""
    L = np.asarray(losses, float)
    return bool(len(L) >= 2 * n and L[-n:].mean() < L[:n].mean())


# ---------------------------------------------------------------------------------------------- kiểm gần trùng
def neardup(X: np.ndarray, is_pos: np.ndarray, fold: np.ndarray, thr: float = NEARDUP_R) -> dict:
    """Tương quan Pearson giữa ảnh thu nhỏ của mỗi ảnh dương và mọi ảnh của fold KHÁC (và cùng fold, mô tả)."""
    X = np.asarray(X, np.float64)
    Z = X - X.mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    is_pos, fold = np.asarray(is_pos, bool), np.asarray(fold)
    pos = np.where(is_pos)[0]
    R = Z[pos] @ Z.T                                   # (n_pos, n)
    other = fold[pos][:, None] != fold[None, :]
    same = ~other
    same[np.arange(len(pos)), pos] = False             # bỏ chính nó
    r_other = np.where(other, R, -np.inf)
    r_same = np.where(same, R, -np.inf)
    max_other, max_same = r_other.max(1), r_same.max(1)
    pairs = [(int(pos[a]), int(b), float(R[a, b])) for a, b in zip(*np.where(r_other > thr))]
    pairs.sort(key=lambda t: -t[2])
    return {"n_pos": int(len(pos)), "n_images": int(len(X)), "n_pos_with_dup": int((max_other > thr).sum()),
            "frac": float((max_other > thr).mean()) if len(pos) else float("nan"), "n_pos_with_dup_same_fold": int((max_same > thr).sum()),
            "max_other": max_other, "pairs": pairs,
            "quantiles": {q: float(np.quantile(max_other, q)) for q in (0.5, 0.9, 0.99, 1.0)} if len(pos) else {},
            "n_over": {t: int((max_other > t).sum()) for t in (0.95, 0.97, 0.98, 0.99)}}


def neardup_markdown(res: dict, thr: float, pairs_file: str) -> str:
    warn = res["frac"] > NEARDUP_WARN
    concl = ("> 5 %: mọi kết luận 'vượt đường tắt' của K1 phải kèm CẢNH BÁO rò rỉ theo bệnh nhân." if warn
             else "≤ 5 %: không cần cảnh báo rò rỉ (vẫn ghi số này cạnh bảng K1).")
    L = ["# P1-K1: kiểm ảnh gần trùng giữa các fold đích (VinDr-PCXR, đông đặc)", "",
         f"Ảnh thu nhỏ 32 × 32, tương quan Pearson; ngưỡng gần trùng r > {thr:g} (đăng ký, spec K1 mục 2). {res['n_images']} ảnh crossfit, {res['n_pos']} ảnh dương.", "",
         f"- Ảnh dương có ít nhất một ảnh gần trùng ở **fold khác**: **{res['n_pos_with_dup']} / {res['n_pos']} ({100 * res['frac']:.1f} %)**.",
         f"- (mô tả) ảnh dương có ảnh gần trùng trong **cùng fold**: {res['n_pos_with_dup_same_fold']}.",
         f"- Số ảnh dương theo r lớn nhất với fold khác: " + ", ".join(f"> {t:g}: {n}" for t, n in res["n_over"].items()) + ".",
         f"- Phân vị r lớn nhất (fold khác): " + ", ".join(f"q{int(100 * q)} = {v:.3f}" for q, v in res["quantiles"].items()) + ".", "",
         f"**Kết luận theo luật đăng ký:** {concl}",
         "", f"Danh sách {len(res['pairs'])} cặp (r giảm dần) ở `{pairs_file}`: nên xem mắt vài cặp đầu để biết là cùng bệnh nhân hay chỉ giống nhau do tư thế/thiết bị.",
         "Không loại ảnh nào (crossfit.csv giữ nguyên). Ngưỡng tương quan trên ảnh 32 × 32 có thể bắt cả ảnh khác bệnh nhân nhưng rất giống nhau (nhũ nhi cùng máy); "
         "con số là cận trên thô của rò rỉ."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------- tổng hợp
def load_cells(root: Path) -> List[dict]:
    """Đọc mọi ô ``<root>/cell_k*_s*/`` (metrics.json + predictions.csv)."""
    import csv
    cells = []
    for mp in sorted(Path(root).glob("cell_k*_s*/metrics.json")):
        m = json.loads(mp.read_text(encoding="utf8"))
        with open(mp.parent / "predictions.csv", encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        cols = [c for c in rows[0] if c not in ("image_id", "label", "photometric")] if rows else []
        cells.append({"k": int(m["target_fold"]), "s": int(m["seed"]), "meta": m, "ids": np.array([r["image_id"] for r in rows]),
                      "y": np.array([int(r["label"]) for r in rows]), "photometric": np.array([r.get("photometric", "") for r in rows]),
                      "scores": {c: np.array([float(r[c]) for r in rows]) for c in cols}})
    return cells


def col(arm: str, K) -> str:
    return f"{arm}_{k_label(K)}"


def arm_table(cells: Sequence[dict], arms: Sequence[str], ks: Sequence) -> Dict[Tuple[str, str], dict]:
    """AUROC TB 15 ô ± SD giữa ô, AP TB, cho mỗi (nhánh, K) có đủ ô."""
    out = {}
    for arm in arms:
        for K in ks:
            c = col(arm, K)
            au = [Mx.auroc(cl["y"], cl["scores"][c]) for cl in cells if c in cl["scores"]]
            ap = [Mx.average_precision(cl["y"], cl["scores"][c]) for cl in cells if c in cl["scores"]]
            if au:
                out[(arm, k_label(K))] = {"n": len(au), "auroc": float(np.mean(au)), "sd": float(np.std(au, ddof=1)) if len(au) > 1 else float("nan"),
                                          "ap": float(np.mean(ap))}
    return out


def paired_delta(cells: Sequence[dict], a: str, b: str, n_boot: int = 1000, seed: int = 0) -> dict:
    """Δ = AUROC(a) - AUROC(b), TB qua các ô có cả hai cột. CI bootstrap theo ảnh chấm: mỗi lần lấy mẫu lại ảnh TRONG từng fold đích (cùng chỉ số cho mọi seed
    và mọi nhánh của fold đó), tính Δ từng ô rồi lấy TB. Kèm Δ theo fold đích (TB 3 seed) và SD giữa ô."""
    cs = [c for c in cells if a in c["scores"] and b in c["scores"]]
    if not cs:
        return {"n": 0}
    for c in cs:                                       # các ô cùng fold phải chấm cùng ảnh, cùng thứ tự
        ref = next(d for d in cs if d["k"] == c["k"])
        if not np.array_equal(ref["ids"], c["ids"]):
            raise ValueError(f"ô k{c['k']} s{c['s']} chấm tập ảnh khác ô cùng fold")

    def d_cell(c, i=None):
        y = c["y"] if i is None else c["y"][i]
        sa, sb = (c["scores"][a], c["scores"][b]) if i is None else (c["scores"][a][i], c["scores"][b][i])
        return Mx.auroc(y, sa) - Mx.auroc(y, sb)

    per = np.array([d_cell(c) for c in cs])
    folds = sorted({c["k"] for c in cs})
    by_fold = {k: float(np.mean([p for p, c in zip(per, cs) if c["k"] == k])) for k in folds}
    rng = np.random.default_rng(seed)
    n_k = {k: len(next(c for c in cs if c["k"] == k)["y"]) for k in folds}
    vals = []
    for _ in range(n_boot):
        pick = {k: rng.integers(0, n_k[k], n_k[k]) for k in folds}
        v = np.mean([d_cell(c, pick[c["k"]]) for c in cs])
        if np.isfinite(v):
            vals.append(v)
    lo, hi = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if len(vals) >= 20 else (float("nan"), float("nan"))
    return {"n": len(cs), "delta": float(per.mean()), "lo": lo, "hi": hi, "sd_cells": float(per.std(ddof=1)) if len(per) > 1 else float("nan"),
            "by_fold": by_fold, "n_folds_ge": int(sum(v >= DELTA_MIN for v in by_fold.values())), "n_pos_cells": int((per > 0).sum())}


def verdict(d: Dict[str, dict], table: Dict[Tuple[str, str], dict], losses_ok: bool) -> dict:
    """Luật spec K1 mục 5 ở K = 20. ``d[X]`` = paired_delta(P_20, X_20); ``table`` = arm_table (cần T và L ở K = tất cả)."""
    t_all, l_all = table.get(("T", "all"), {}).get("auroc", np.nan), table.get(("L", "all"), {}).get("auroc", np.nan)
    pt, pl, pn, pb, ps = (d.get(x, {}) for x in ("T", "L", "N", "B0", "S"))
    cond = {
        "(a) P−T: Δ ≥ +0,03, CI loại 0, ≥ 3/5 fold Δ ≥ +0,03": bool(pt.get("delta", -1) >= DELTA_MIN and pt.get("lo", -1) > 0 and pt.get("n_folds_ge", 0) >= FOLDS_MIN),
        "(a') P−L: CI loại 0 (dương)": bool(pl.get("lo", -1) > 0),
        "(b) P−N: CI loại 0 (dương)": bool(pn.get("lo", -1) > 0),
        "(c) P−B0: CI loại 0 (dương)": bool(pb.get("lo", -1) > 0),
        "(d) P−S: cận dưới CI > −0,02": bool(ps.get("lo", -1) > SK_MARGIN),
    }
    if not losses_ok:
        label = "không đọc (loss huấn luyện P-K/T-K không giảm: lỗi)"
    elif np.isfinite(t_all) and np.isfinite(l_all) and t_all < NOREAD_MAX and l_all < NOREAD_MAX:
        label = "không đọc (T-K và L-K ở K = tất cả đều < 0,60: nhãn/dữ liệu đích là giới hạn)"
    elif not (np.isfinite(t_all) and np.isfinite(l_all)):
        label = "chưa đủ dữ liệu (thiếu T-K hoặc L-K ở K = tất cả)"
    elif all(cond.values()):
        label = "DRR có giá trị khi có K nhãn"
    elif (pt.get("hi", 1) < DELTA_MIN) or (pl.get("hi", 1) < 0) or not cond["(b) P−N: CI loại 0 (dương)"]:
        label = "không có giá trị"
    elif cond["(a) P−T: Δ ≥ +0,03, CI loại 0, ≥ 3/5 fold Δ ≥ +0,03"] and cond["(a') P−L: CI loại 0 (dương)"] and cond["(b) P−N: CI loại 0 (dương)"] \
            and not cond["(d) P−S: cận dưới CI > −0,02"]:
        label = "chỉ bổ sung metadata (M1 bổ sung cho metadata; không nói tinh chỉnh toàn mạng có ích)"
    else:
        label = "không kết luận"
    return {"label": label, "conditions": cond, "t_all": t_all, "l_all": l_all}


def verdict_k2(d: Dict[str, dict], losses_ok: bool, t_all: float) -> dict:
    """Luật spec K2 mục 4 ở K = 20. ``d["P"]`` = paired_delta(A_20, P_20), ``d["T"]`` = paired_delta(A_20, T_20) (mô tả); ``t_all`` = AUROC T-K ở K = tất cả."""
    ap = d.get("P", {})
    cond = {"thật hơn DRR: cận dưới CI của A−P > 0 và Δ ≥ +0,03 ở ≥ 3/5 fold": bool(ap.get("lo", -1) > 0 and ap.get("n_folds_ge", 0) >= FOLDS_MIN),
            "DRR không kém thật: cận trên CI của A−P < +0,03": bool(ap.get("hi", 1) < K2_EQ)}
    if not losses_ok:
        label = "không đọc (loss huấn luyện A-K không giảm: lỗi)"
    elif np.isfinite(t_all) and t_all < NOREAD_MAX:
        label = "không đọc (T-K ở K = tất cả < 0,60)"
    elif not ap.get("n"):
        label = "chưa đủ dữ liệu (thiếu A-K hoặc P-K)"
    elif list(cond.values())[0]:
        label = "thật hơn DRR (khởi tạo từ nguồn X-quang người lớn thật tốt hơn DRR khi có K nhãn đích)"
    elif list(cond.values())[1]:
        label = "DRR không kém thật (A-K không hơn P-K đủ nhiều)"
    else:
        label = "không kết luận"
    return {"label": label, "conditions": cond, "t_all": t_all}
