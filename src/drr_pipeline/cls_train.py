"""Vòng huấn luyện phân loại nhị phân cho các nhánh a0 (chỉ nguồn DRR), a1 (+LMMD), a2 (giám sát trên đích). Cần torch.

Tách từ scripts/train_cls.py (Giai đoạn 0). Đã bỏ các cờ chẩn đoán/không dùng: oracle-pseudo, prior-correct, seg-weight.
CHƯA chạy trên GPU sau khi tách (sandbox không có torch): chạy lại một run ngắn và dán traceback nếu có.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import lmmd as Lm
from . import metrics as Mx
from .stopping import should_stop
from . import pixel_adapt as PA
from .cls_net import Net
from .pose_sampling import sample_epoch


@dataclass
class Data:
    arm: str
    n_tr: int
    ytr: np.ndarray                       # nhãn huấn luyện (nguồn hoặc đích tuỳ nhánh)
    src_val: object                       # SourceDRR (eval_mode)
    xv: np.ndarray                        # target_val uint8
    yv: np.ndarray
    src_tr: object = None                 # a0/a1
    xtr: Optional[np.ndarray] = None      # a2
    xpool: Optional[np.ndarray] = None    # pool đích không nhãn (a1, pixel-adapt, AdaBN)
    ypool: Optional[np.ndarray] = None    # CHỈ cho E13 seed labels
    seed_idx: Optional[np.ndarray] = None
    is_seed: Optional[np.ndarray] = None
    sup_pw: Optional[float] = None
    mix: Optional[dict] = None            # P1-K3c: nguồn NIH thật {x, y, xv, yv, pa_v} (mixsrc.load_nih_mix); chỉ nhánh a0


def make_seed_labels(data: Data, a, ) -> None:
    """E13 (a1): K ảnh đích có nhãn thật. Bán giám sát: báo cáo như vậy."""
    assert a.arm == "a1" and a.seed_labels > 0, "--seed-labels/--seed-supervised cần --arm a1 và K > 0"
    assert 0.0 <= a.seed_frac < 1.0
    idx = np.random.default_rng(2000 + a.seed).choice(len(data.xpool), a.seed_labels, replace=False)
    data.seed_idx = idx
    data.is_seed = np.zeros(len(data.xpool), bool)
    data.is_seed[idx] = True
    n1 = int(data.ypool[idx].sum())
    data.sup_pw = (a.seed_labels - n1) / max(1, n1)
    print(f"E13: {a.seed_labels} ảnh đích có nhãn thật ({n1} dương)")


@torch.no_grad()
def fda_torch(src: np.ndarray, ref: np.ndarray, beta: float, dev: torch.device, bs: int = 256) -> np.ndarray:
    """Bản batch GPU/torch của pixel_adapt.fda (thay biên độ tần số thấp theo cửa sổ beta); cùng toán học, sai khác tối đa 1/255 do float32."""
    assert src.shape == ref.shape and src.ndim == 3
    h, w = src.shape[1], src.shape[2]
    b = int(np.floor(min(h, w) * beta))
    if b < 1:
        return src.copy()
    cy, cx = h // 2, w // 2
    out = np.empty_like(src, dtype=np.uint8)
    for i in range(0, len(src), bs):
        s = torch.from_numpy(np.ascontiguousarray(src[i:i + bs])).to(dev, dtype=torch.float32)
        r = torch.from_numpy(np.ascontiguousarray(ref[i:i + bs])).to(dev, dtype=torch.float32)
        fs = torch.fft.fftshift(torch.fft.fft2(s), dim=(-2, -1))
        fr = torch.fft.fftshift(torch.fft.fft2(r), dim=(-2, -1))
        amp, pha = torch.abs(fs), torch.angle(fs)
        amp[:, cy - b:cy + b + 1, cx - b:cx + b + 1] = torch.abs(fr)[:, cy - b:cy + b + 1, cx - b:cx + b + 1]
        y = torch.fft.ifft2(torch.fft.ifftshift(torch.polar(amp, pha), dim=(-2, -1))).real
        out[i:i + bs] = y.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    return out


def save_atomic(obj, path) -> None:
    """torch.save qua tệp tạm rồi os.replace: bị ngắt giữa chừng thì tệp đích vẫn là bản cũ đầy đủ."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(net: Net, a, d: Data, epochs: int, rng: np.random.Generator, ckpt_path=None, ckpt_meta: Optional[dict] = None):
    """Huấn luyện; trả (hist, best_state, last_state). Chọn checkpoint theo a.select.

    ckpt_path: ghi checkpoint tiếp tục sau mỗi epoch (trọng số, AdamW, lịch lr, GradScaler, trạng thái rng, lịch sử, bản tốt nhất); tệp đã có và
    ``ckpt_meta`` khớp thì chạy tiếp từ epoch kế. Việc ghi không rút rng nên quỹ đạo huấn luyện không đổi."""
    dev, model = net.dev, net.model
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ytr = d.ytr
    pos_weight = torch.tensor([(ytr == 0).sum() / max(1, (ytr == 1).sum())], device=dev) if d.arm == "a2" else None
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    augment = net.augment_strong if getattr(a, "aug", "default") == "strong" else net.augment
    ppc = int(getattr(a, "poses_per_case", 0) or 0)
    groups = None
    if ppc:
        assert d.arm == "a0", "--poses-per-case chỉ cho nhánh a0"
        from .pose_sampling import groups_by_case
        groups = groups_by_case(d.src_tr.items)

    def src_transform(x, r):             # suy giảm DRR rồi thích nghi pixel; không rút rng khi cả hai tắt
        x = PA.degrade_batch(x, r, a.drr_blur, a.drr_noise)
        if a.pixel_adapt == "fda" and dev.type == "cuda":
            ref = d.xpool[r.integers(0, len(d.xpool), len(x))]
            return fda_torch(x, ref, a.fda_beta, dev)
        return PA.adapt_batch(x, d.xpool, r, a.pixel_adapt, a.fda_beta) if a.pixel_adapt != "none" else x

    src_val_cache = {}

    def predict_source():
        # Ảnh source-val không đổi giữa các epoch (get() không rng + rng cố định 777), nên ghép MỘT lần rồi giữ lại (P1-M1b sửa đổi 1).
        # Với SegDRR (mặc định) ảnh đã dựng sẵn nên chỉ bỏ được việc ghép lại mỗi epoch; với --no-img-cache (SourceDRR) bỏ được việc dựng lại. Kết quả không đổi.
        if "x" not in src_val_cache:
            ds = d.src_val
            x = np.stack([ds.get(k)[0] for k in range(len(ds))])
            src_val_cache["x"] = src_transform(x, np.random.default_rng(777))    # rng cố định: cùng ảnh source-val mỗi epoch
            src_val_cache["y"] = ds.labels()
        return net.predict(src_val_cache["x"]), src_val_cache["y"]

    def batch(idx):
        if d.arm in ("a0", "a1"):
            x = src_transform(np.stack([d.src_tr.get(int(k), rng)[0] for k in idx]), rng)
        else:
            x = d.xtr[idx]
        return net.tensor(x), torch.from_numpy(ytr[idx]).to(dev).float()

    mix = d.mix is not None
    if mix:                                                  # P1-K3c: batch 1:1 NIH thật + DRR; epoch = một lượt qua NIH huấn luyện
        from . import mixsrc as MXS
        assert d.arm == "a0" and not ppc and a.pixel_adapt == "none" and not getattr(a, "adabn", False), "nguồn trộn chỉ cho a0 thuần (không poses-per-case/pixel-adapt/adabn)"
        half = MXS.half_batch(a.batch_size)
        n_nih = len(d.mix["x"])

        def mix_batch(perm_nih, i):
            bn = perm_nih[i:i + half]
            bd = rng.integers(0, d.n_tr, a.batch_size - half)
            xs = src_transform(np.stack([d.src_tr.get(int(k), rng)[0] for k in bd]), rng)
            yb_np = np.concatenate([d.mix["y"][bn], ytr[bd]]).astype(np.float32)
            is_nih = np.r_[np.ones(len(bn), bool), np.zeros(len(bd), bool)]
            return (net.tensor(np.concatenate([d.mix["x"][bn], xs])), torch.from_numpy(yb_np).to(dev),
                    torch.from_numpy(MXS.loss_weights(yb_np, is_nih)).to(dev))

    patience = getattr(a, "patience", None)
    min_epoch = (a.warmup_epochs + patience) if d.arm == "a1" and patience else 0

    hist, best, best_state, last_improve, start = [], -1.0, None, -1, 0
    if ckpt_path is not None and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["meta"] != ckpt_meta:
            raise RuntimeError(f"{ckpt_path} thuộc cấu hình khác ({ck['meta']} != {ckpt_meta}); xoá tệp này nếu muốn chạy lại từ đầu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if dev.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        hist, best, best_state, last_improve, start = ck["hist"], ck["best"], ck["best_state"], ck["last_improve"], ck["epoch"] + 1
        print(f"RESUME: đã xong {start}/{epochs} epoch, tốt nhất {best:.4f} ở epoch {last_improve}")
        if should_stop(start - 1, last_improve, patience, min_epoch=min_epoch):      # bị ngắt đúng sau epoch dừng sớm: không huấn luyện thêm
            start = epochs
    for ep in range(start, epochs):
        model.train()
        perm = sample_epoch(groups, ppc, rng) if groups is not None else rng.permutation(n_nih if mix else d.n_tr)    # mặc định không đổi (cùng rng)
        step = half if mix else a.batch_size
        t0, tot, lm_tot, tp_tot, n_it = time.time(), 0.0, 0.0, 0.0, 0
        lam = a.gamma * Lm.ramp(ep, a.warmup_epochs, epochs) if d.arm == "a1" else 0.0
        for i in range(0, len(perm) - step + 1, step):
            if mix:
                xb, yb, wb = mix_batch(perm, i)
            else:
                xb, yb = batch(perm[i:i + a.batch_size])
            if d.arm == "a1":
                tidx = rng.integers(0, len(d.xpool), a.batch_size)
                if a.seed_frac and d.seed_idx is not None:           # E13: lấy mẫu quá mức ảnh seed
                    m_ = int(round(a.seed_frac * a.batch_size))
                    tidx[:m_] = rng.choice(d.seed_idx, m_)
                xtb = net.tensor(d.xpool[tidx])
                with torch.autocast(**net.amp):
                    fs = net.features(net.to_input(augment(xb)))    # nguồn và đích đi riêng, như DSAN
                    ft = net.features(net.to_input(augment(xtb)))
                    ls, lt = model.fc(fs).squeeze(1).float(), model.fc(ft).squeeze(1).float()
                    cls = lossf(ls, yb)
                pt = torch.sigmoid(lt.detach())                          # nhãn giả mềm từ chính mô hình
                if d.is_seed is not None:                                # E13: nhãn thật cho K ảnh seed
                    pt = torch.where(torch.from_numpy(d.is_seed[tidx]).to(dev), torch.from_numpy(d.ypool[tidx]).to(dev).float(), pt)
                lm = Lm.lmmd(fs.float(), ft.float(), yb, pt) if lam > 0 else torch.zeros((), device=dev)
                loss = cls + lam * lm
                if a.seed_supervised:                                    # đối chứng E13: loss giám sát trên K ảnh có nhãn
                    sidx = rng.choice(d.seed_idx, min(8, len(d.seed_idx)), replace=False)
                    with torch.autocast(**net.amp):
                        lsb = model(net.to_input(augment(net.tensor(d.xpool[sidx])))).squeeze(1).float()
                    loss = loss + F.binary_cross_entropy_with_logits(
                        lsb, torch.from_numpy(d.ypool[sidx]).to(dev).float(), pos_weight=torch.tensor([d.sup_pw], device=dev))
                lm_tot += float(lm.detach()); tp_tot += float(pt.mean())
            elif mix:
                with torch.autocast(**net.amp):
                    lg = model(net.to_input(augment(xb))).squeeze(1).float()
                loss = (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * wb).mean()
            else:
                with torch.autocast(**net.amp):
                    loss = lossf(model(net.to_input(augment(xb))).squeeze(1).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss.detach()) * len(yb)
            n_it += 1
        sched.step()
        sv, yv_s = predict_source()
        tv = net.predict(d.xv)
        h = {"epoch": ep, "loss": tot / max(1, len(perm)), "n_images": len(perm), "pos_frac": float(np.mean(ytr[perm])) if (len(perm) and not mix) else float("nan"), "source_val_auroc": Mx.auroc(yv_s, sv), "target_val_auroc": Mx.auroc(d.yv, tv),
             "sec": round(time.time() - t0, 1)}
        if d.arm == "a1":
            h.update({"lambda": lam, "lmmd": lm_tot / max(1, n_it), "target_pseudo_pos_rate": tp_tot / max(1, n_it)})
        if mix:                                                  # AUROC NIH người lớn giữ ra (mọi tư thế = tiêu chí; PA = điều kiện đọc)
            sn = net.predict(d.mix["xv"])
            h["nih_val_auroc"] = Mx.auroc(d.mix["yv"], sn)
            h["nih_val_auroc_PA"] = Mx.auroc(d.mix["yv"][d.mix["pa_v"]], sn[d.mix["pa_v"]])
        hist.append(h)
        if a.select == "mix_mean":
            assert mix, "--select mix_mean cần --mix-nih"
            crit = MXS.select_crit(h["source_val_auroc"], h["nih_val_auroc"])
        else:
            crit = h["target_val_auroc"] if a.select == "target_val" else h["source_val_auroc"]
        if crit > best:
            best, best_state, last_improve = crit, net.state(), ep
            h["best"] = True
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()})
        if ckpt_path is not None:
            save_atomic({"meta": ckpt_meta, "epoch": ep, "model": net.state(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                         "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None,
                         "hist": hist, "best": best, "best_state": best_state, "last_improve": last_improve}, ckpt_path)
        if should_stop(ep, last_improve, patience, min_epoch=min_epoch):
            print(f"dừng sớm sau epoch {ep}: không cải thiện {a.patience} epoch (tốt nhất ở epoch {last_improve})")
            break
    return hist, best_state, net.state()
