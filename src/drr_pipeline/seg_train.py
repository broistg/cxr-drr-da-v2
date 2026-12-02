"""Vòng huấn luyện U-Net phân vùng (và đa nhiệm) trên DRR cho P1-T5. Cần torch.

Nhánh: s = chỉ mask; j = mask + đầu phân loại (loss 1:1, `--cls-weight`); null_s = như s nhưng mask hoán vị vòng giữa các ảnh dương huấn luyện
(phá khớp ảnh-mask, giữ phân bố kích thước mask). Chọn checkpoint theo Dice trung bình của source_val tại ngưỡng 0,5 (một quy tắc cho mọi nhánh).
CHƯA chạy trên GPU thật: dán traceback nếu có.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from . import localization as L
from .stopping import should_stop
from . import metrics as Mx
from .seg_net import SegNet, augment_pair, soft_dice_loss

THRS = tuple(np.round(np.arange(0.1, 0.95, 0.1), 2))


def seg_run_name(a) -> str:
    s = f"{a.arm}_{a.profile}_{'+'.join(a.views)}_f{a.val_fold}_s{a.seed}_{a.sign}"
    if a.max_train_cases:
        s += f"_n{a.max_train_cases}"
    if a.mask_t2 is not None:
        s += f"_mt{a.mask_t2:g}"
    if getattr(a, "dense_hu", None) is not None:
        s += f"_dh{a.dense_hu:g}"
    return s


def cyclic_partner(pos_idx: np.ndarray, rng: np.random.Generator) -> dict:
    """Ánh xạ vòng trên các chỉ số dương theo thứ tự ngẫu nhiên: không ảnh nào nhận mask của chính nó (cần >= 2 ảnh dương)."""
    assert len(pos_idx) >= 2, "null_s cần ít nhất 2 ảnh dương"
    order = rng.permutation(pos_idx)
    return {int(a): int(b) for a, b in zip(order, np.roll(order, -1))}


def evaluate_source(net: SegNet, ds, bs: int = 32) -> dict:
    """Dice theo ảnh dương ở các ngưỡng, điểm và AUROC trên source_val (không giữ bản đồ trong bộ nhớ)."""
    dice = {t: [] for t in THRS}
    scores, labels = [], []
    for i in range(0, len(ds), bs):
        items = [ds.get(k, with_mask=True) for k in range(i, min(len(ds), i + bs))]
        x = np.stack([it[0] for it in items])
        s, maps = net.infer(x, bs=bs, keep_maps=True)
        scores.append(s)
        for it, p in zip(items, maps):
            labels.append(it[1])
            if it[1] == 1:
                for t in THRS:
                    dice[t].append(L.dice(p > t, it[2] > 0))
    mean = {t: float(np.mean(v)) if v else float("nan") for t, v in dice.items()}
    bt = max(mean, key=lambda t: -1 if np.isnan(mean[t]) else mean[t])
    y, s = np.array(labels), np.concatenate(scores)
    return {"dice@0.5": mean[0.5], "best_thr": float(bt), "best_dice": mean[bt], "auroc": Mx.auroc(y, s) if len(set(y)) > 1 else float("nan")}


def fit(net: SegNet, a, src_tr, src_val, epochs: int, rng: np.random.Generator):
    """Huấn luyện; trả (hist, best_state, last_state, best_thr). Chọn checkpoint theo Dice@0,5 của source_val."""
    dev, model = net.dev, net.model
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    n, labels = len(src_tr), src_tr.labels()
    partner = cyclic_partner(np.where(labels == 1)[0], rng) if a.arm == "null_s" else None
    hist, best, best_state, best_thr, last_improve = [], -1.0, None, 0.5, -1
    for ep in range(epochs):
        model.train()
        t0, perm, tot, n_it = time.time(), rng.permutation(n), 0.0, 0
        for i in range(0, n - a.batch_size + 1, a.batch_size):
            xs, ms, ys = [], [], []
            for k in perm[i:i + a.batch_size]:
                k = int(k)
                img, y, m = src_tr.get(k, rng, with_mask=True)
                if partner is not None and y == 1:
                    m = src_tr.get(partner[k], rng, with_mask=True)[2]
                xs.append(img); ms.append(m); ys.append(y)
            x = net.tensor(np.stack(xs))
            m = torch.from_numpy(np.stack(ms)).to(dev).float().unsqueeze(1)
            x, m = augment_pair(x, m)
            with torch.autocast(**net.amp):
                seg, cls = model(net.to_input(x))
            seg = seg.float()
            loss = F.binary_cross_entropy_with_logits(seg, m) + soft_dice_loss(seg, m)
            if cls is not None:
                loss = loss + a.cls_weight * F.binary_cross_entropy_with_logits(cls.float(), torch.tensor(ys, device=dev).float())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss.detach()); n_it += 1
        sched.step()
        v = evaluate_source(net, src_val)
        h = {"epoch": ep, "loss": tot / max(1, n_it), **{f"source_val_{k}": r for k, r in v.items()}, "sec": round(time.time() - t0, 1)}
        hist.append(h)
        if v["dice@0.5"] > best:
            best, best_state, best_thr, last_improve = v["dice@0.5"], net.state(), v["best_thr"], ep
            h["best"] = True
        print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in h.items()})
        if should_stop(ep, last_improve, getattr(a, "patience", None)):
            print(f"dừng sớm sau epoch {ep}: Dice không cải thiện {a.patience} epoch (tốt nhất ở epoch {last_improve})")
            break
    return hist, best_state, net.state(), best_thr
