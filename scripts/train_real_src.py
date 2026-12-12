"""P1-R1: ResNet-18 học trên X-quang NGƯỜI LỚN thật (NIH ChestX-ray14, đông đặc), chấm VinDr-PCXR (mọi ảnh) và NIH nhi. Spec: docs/specs/P1-R1-real-adult-source.md.

  python scripts/prep_nih_adults.py --csv data/raw/nih/Data_Entry_2017.csv --mode r1        # mẫu cố định (seed 0) -> data/processed/nih_r1
  python scripts/fetch_nih_hf.py --manifest data/processed/nih_r1/manifest.csv              # tải ảnh (công khai)
  python scripts/train_real_src.py --val-fold 0 --seed 0 [--shuffle-labels]                 # một run (GPU; L4 ~10 phút)
  modal run --detach cloud/modal_suite.py::suite --suite-file configs/suites/p1_r1.yaml      # 12 R1 + 4 Null-R1

Cấu hình (spec mục 3, cố định): ImageNet, ảnh 256 px xám -> 3 kênh, tiền xử lý như eval_nih.py (cắt phân vị 1-99, đệm vuông, resize; giống prep_vindr), tăng cường
mặc định của M1 (Net.augment), AdamW 1e-4, wd 1e-4, batch 32, tối đa 30 epoch cosine, pos_weight 3. Chọn checkpoint: AUROC trên fold NIH người lớn giữ ra
(chỉ dữ liệu nguồn), dừng sớm patience 5. Null-R1: nhãn huấn luyện bị xáo (nhãn fold giữ ra giữ nguyên, như null của T1).
Không dùng nhãn VinDr ở bất kỳ bước nào. Mỗi epoch ghi thêm AUROC giữ ra chỉ PA (mô tả: nguồn có lệch tư thế dương AP 52 % / âm AP 16 %).

Đầu ra <out-dir>/<run>/: metrics.json, predictions_test.csv (VinDr, cùng định dạng run M1 của T1), nih_peds_predictions.csv, best.pt.
Cache ảnh: <manifest dir>/x256.npz (dựng từ --images lần đầu; trên Modal chỉ cần cache). Tổng hợp: python scripts/summarize_r1.py.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from drr_pipeline import cls_eval as CE  # noqa: E402
from drr_pipeline import metrics as Mx  # noqa: E402
from drr_pipeline import nih_eval as N  # noqa: E402
from drr_pipeline.stopping import should_stop  # noqa: E402

EPOCHS, PATIENCE, BATCH, LR, WD, POS_WEIGHT = 30, 5, 32, 1e-4, 1e-4, 3.0


def run_name(a) -> str:
    return f"r1_{a.sign}_f{a.val_fold}_s{a.seed}" + (f"_max{a.max_train}" if a.max_train else "") + ("_shuffled" if a.shuffle_labels else "")


def load_cache(manifest_rows, images: Path, cache: Path) -> np.ndarray:
    import eval_nih
    return eval_nih.load_cached(images, [r["image"] for r in manifest_rows], cache)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-fold", type=int, required=True, choices=[0, 1, 2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--arm", default="r1", help="chỉ để suite đọc; không đổi gì")
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/processed/nih_r1/manifest.csv")
    ap.add_argument("--images", type=Path, default=ROOT / "data/raw/nih/images")
    ap.add_argument("--cache", type=Path, default=None, help="mặc định <thư mục manifest>/x256.npz")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--max-train", type=int, default=0, help="CHẠY THỬ: giới hạn số ảnh huấn luyện (0 = tất cả)")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--annotations-train", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_train.csv")
    ap.add_argument("--annotations-test", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_test.csv")
    ap.add_argument("--no-vindr", action="store_true", help="CHẠY THỬ trên máy không có VinDr: bỏ phần chấm VinDr")
    ap.add_argument("--nih-peds-manifest", type=Path, default=ROOT / "data/processed/nih_peds/manifest.csv")
    ap.add_argument("--nih-peds-cache", type=Path, default=ROOT / "data/processed/nih_peds/x256.npz")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/p1_r1"))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--skip-if-done", action="store_true")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from drr_pipeline.cls_net import Net

    run = run_name(a)
    out = a.out_dir / run
    print(f"RUN_NAME={run}")
    if a.skip_if_done and (out / "metrics.json").exists():
        print("already done, skipping:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- nguồn NIH người lớn
    rows = N.read_manifest(a.manifest)
    x = load_cache(rows, a.images, a.cache or a.manifest.parent / "x256.npz")
    y = np.array([1 if r[a.sign] == "positive" else 0 for r in rows])
    views = np.array([r["view"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    tr, va = np.where(fold != a.val_fold)[0], np.where(fold == a.val_fold)[0]
    if a.max_train:
        tr = np.sort(rng.choice(tr, min(a.max_train, len(tr)), replace=False))
    ytr = y[tr].copy()
    if a.shuffle_labels:
        ytr = rng.permutation(ytr)
        print("SANITY CONTROL: training labels shuffled")
    pa_va = views[va] == "PA"
    print(f"{run}: train {len(tr)} ({int(y[tr].sum())} dương), giữ ra fold {a.val_fold}: {len(va)} ({int(y[va].sum())} dương, PA {int(pa_va.sum())}) | {dev}")

    net = Net(dev, pretrained=True)
    model = net.model
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT], device=dev))
    hist, best, best_state, last_improve = [], -1.0, None, -1
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        perm = rng.permutation(len(tr))
        for i in range(0, len(perm) - BATCH + 1, BATCH):
            b = perm[i:i + BATCH]
            xb, yb = net.tensor(x[tr[b]]), torch.from_numpy(ytr[b].astype(np.float32)).to(dev)
            with torch.autocast(**net.amp):
                loss = lossf(model(net.to_input(net.augment(xb))).squeeze(1).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss.detach()) * len(b)
        sched.step()
        sv = net.predict(x[va])
        h = {"epoch": ep, "loss": tot / max(1, len(perm)), "heldout_auroc": Mx.auroc(y[va], sv),
             "heldout_auroc_PA": Mx.auroc(y[va][pa_va], sv[pa_va]), "sec": round(time.time() - t0, 1)}
        if h["heldout_auroc"] > best:
            best, best_state, last_improve = h["heldout_auroc"], net.state(), ep
            h["best"] = True
        hist.append(h)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()}, flush=True)
        if should_stop(ep, last_improve, a.patience):
            print(f"dừng sớm sau epoch {ep} (tốt nhất epoch {last_improve})")
            break
    model.load_state_dict(best_state)
    torch.save(best_state, out / "best.pt")
    be = hist[last_improve]
    res = {"run": run, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           "config": {"epochs": a.epochs, "patience": a.patience, "batch": BATCH, "lr": LR, "wd": WD, "pos_weight": POS_WEIGHT, "select": "heldout_nih_adult_auroc"},
           "n_train": int(len(tr)), "n_heldout": int(len(va)), "best_epoch": last_improve, "epochs_run": len(hist),
           "heldout_auroc": be["heldout_auroc"], "heldout_auroc_PA": be["heldout_auroc_PA"], "history": hist}

    # ---- VinDr-PCXR: mọi ảnh dương/âm (giống M1 --target-fold all); không dùng nhãn để chọn gì
    if not a.no_vindr:
        from drr_pipeline import sign_labels as SL
        from drr_pipeline import signs as SG
        from drr_pipeline import target_crossfit as TC
        from drr_pipeline import target_data as TD
        vrows = TD.read_manifest(a.vindr_dir)
        by_image = {}
        for p in (a.annotations_train, a.annotations_test):
            by_image.update(SL.classes_by_image(p))
        cf = TC.split_all(vrows, by_image, SG.load_sign(a.sign)["target"]["box_classes"], seed=a.seed)
        xv, yv, _, _ = TD.load_png_split(a.vindr_dir, cf["val"], TD.MAIN)
        xt, yt, idt, rolet = TD.load_png_split(a.vindr_dir, cf["eval"], TD.MAIN)
        st = net.predict(xt)
        res["test"] = CE.evaluate_scores(yv, net.predict(xv), yt, st, rolet, a.bootstrap, a.seed)
        CE.write_outputs(out, res, idt, rolet, yt, st)
        print(f"SELECTED (epoch {last_improve}, giữ ra NIH {best:.4f}) VinDr AUROC {res['test']['auroc']:.4f} "
              f"(95% CI {res['test']['auroc_ci95'][0]:.4f}-{res['test']['auroc_ci95'][1]:.4f})")
    # ---- NIH nhi (mô tả; cùng bệnh viện với nguồn: không so với M1)
    if a.nih_peds_cache.exists():
        prow = N.select(N.read_manifest(a.nih_peds_manifest), a.sign, 18.0)
        z = np.load(a.nih_peds_cache, allow_pickle=False)
        pos_of = {n: i for i, n in enumerate(z["names"])}
        if all(r["image"] in pos_of for r in prow):
            sp = net.predict(z["x"][[pos_of[r["image"]] for r in prow]])
            res["nih_peds"] = N.evaluate(prow, sp, a.sign, a.bootstrap)
            with open(out / "nih_peds_predictions.csv", "w", newline="", encoding="utf8") as f:
                w = csv.writer(f); w.writerow(["image", "patient_id", "view", "label", "score"])
                for r, v in zip(prow, sp):
                    w.writerow([r["image"], r["patient_id"], r["view"], int(r[a.sign] == "positive"), f"{v:.6f}"])
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
    print("saved:", out)


if __name__ == "__main__":
    main()
