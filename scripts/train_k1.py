"""P1-K1: một ô (fold đích k, seed s) = mọi nhánh x mọi K, trong MỘT tiến trình (nạp ảnh một lần). Spec: docs/specs/P1-K1-drr-pretrain-klabels.md.

  python scripts/train_k1.py --target-fold 0 --seed 0 --init-root outputs/p1_t1_rerun          # GPU (L4: ~5 phút/ô)
  python scripts/run_suite.py configs/suites/p1_k1.yaml --dry-run                               # 15 ô (5 fold đích x 3 seed)
  modal run --detach cloud/modal_suite.py::suite --suite-file configs/suites/p1_k1.yaml

Nhánh (spec mục 3): P (khởi tạo best.pt M1 N = tất cả của T1, fold nguồn k mod 4, seed s), N (best.pt null tương ứng), T (ImageNet): tinh chỉnh toàn mạng
300 bước cố định, batch 32 lấy có hoàn lại, AdamW 1e-4, wd 1e-4, cosine, pos_weight 3, checkpoint = bước cuối. L (ResNet-18 ImageNet đóng băng, GAP 512-d)
và PL (M1 đóng băng): logistic L2 C = 1, đặc trưng chuẩn hoá trên tập K nhãn. B0: logistic 7 yếu tố B0 (b0.b0_strict). S: B0 trên [7 yếu tố, logit điểm M1].
Mọi nhánh của (k, s, K) dùng CÙNG bộ K nhãn (K dương + 3K âm từ train_labeled của split_for_fold(k), ngoài fold k) và cùng chuỗi batch.
Ảnh fold k chỉ được chấm, không bao giờ dùng để học hay chọn. Cột M1_init / NULL_init = điểm của checkpoint khởi tạo chưa tinh chỉnh (mô tả).

Đầu ra <out-dir>/cell_k{k}_s{s}/: predictions.csv (mỗi ảnh fold k x mỗi cột nhánh_K), metrics.json (AUROC/AP/độ nhạy tại đặc hiệu 90 % với ngưỡng từ val,
loss theo bước, danh sách ảnh có nhãn, checkpoint khởi tạo), nih_peds_predictions.csv (P/T ở K = 20, mô tả; khi có --nih-cache).
Tổng hợp: python scripts/summarize_k1.py.

P1-K2 (docs/specs/P1-K2-r1-init-klabels.md): nhánh A = khởi tạo best.pt của run R1 (outputs/p1_r1, fold giữ ra k mod 4, seed s), tinh chỉnh cùng cách; cùng bộ K nhãn và chuỗi batch
nên ghép cặp với P/T/N của K1. Chỉ chạy riêng: python scripts/train_k1.py --target-fold 0 --seed 0 --arms A --out-dir outputs/p1_k2 (suite configs/suites/p1_k2.yaml). Cần VinDr-PCXR (DUA: máy đã ký hoặc Volume Modal đã ghi ở ACCESS_REGISTER).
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
from drr_pipeline import b0 as B  # noqa: E402
from drr_pipeline import k1  # noqa: E402
from drr_pipeline import metrics as Mx  # noqa: E402
from drr_pipeline import sign_labels as SL  # noqa: E402
from drr_pipeline import signs as SG  # noqa: E402
from drr_pipeline import target_crossfit as TC  # noqa: E402
from drr_pipeline import target_data as TD  # noqa: E402


def parse_k(v):
    return "all" if v == "all" else int(v)


def col_metrics(y, s, yv, sv) -> dict:
    thr = Mx.threshold_at_specificity(yv, sv, 0.90)
    return {"auroc": Mx.auroc(y, s), "ap": Mx.average_precision(y, s), "sens_at_spec90_val_thr": Mx.sensitivity_at_threshold(y, s, thr)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-fold", type=int, required=True, choices=list(k1.TARGET_FOLDS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="k1", help="chỉ để run_suite/modal_suite đọc (suite bắt buộc có 'arm'); không đổi gì")
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--init-root", type=Path, default=Path("outputs/p1_t1"), help="thư mục chứa run M1/null N = tất cả (best.pt) của T1 hoặc bản chạy lại")
    ap.add_argument("--init-root-r1", type=Path, default=Path("outputs/p1_r1"), help="thư mục chứa run R1 (best.pt); chỉ dùng cho nhánh A (K2), AN (K3b), A2 (K3a2)")
    ap.add_argument("--ks", nargs="+", type=parse_k, default=list(k1.K_VALUES))
    ap.add_argument("--arms", nargs="+", default=list(k1.FINETUNE_ARMS + k1.PROBE_ARMS),
                    choices=list(k1.FINETUNE_ARMS + k1.PROBE_ARMS + k1.K2_ARMS + k1.K3B_ARMS + k1.K3A2_ARMS),
                    help="mặc định = nhánh của K1; thêm A cho K2, AN cho K3b, P2/A2 cho K3a2 (không nằm trong mặc định)")
    ap.add_argument("--steps", type=int, default=k1.STEPS, help="đăng ký 300; chỉ đổi khi chạy thử (smoke)")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--crossfit", type=Path, default=ROOT / "data/processed/vindr_pcxr/crossfit.csv")
    ap.add_argument("--annotations-train", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_train.csv")
    ap.add_argument("--annotations-test", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_test.csv")
    ap.add_argument("--nih-manifest", type=Path, default=ROOT / "data/processed/nih_peds/manifest.csv")
    ap.add_argument("--nih-cache", type=Path, default=ROOT / "data/processed/nih_peds/x256.npz", help="ảnh NIH nhi 256 px (eval_nih.py ghi); không có thì bỏ phần mô tả NIH")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/p1_k1"))
    ap.add_argument("--skip-if-done", action="store_true")
    a = ap.parse_args()

    import torch
    from drr_pipeline.cls_net import Net

    k, s = a.target_fold, a.seed
    name = f"cell_k{k}_s{s}"
    out = a.out_dir / name
    print(f"RUN_NAME={name}")
    if a.skip_if_done and (out / "metrics.json").exists():
        print("already done, skipping:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    # ---- checkpoint khởi tạo (kiểm đúng loại trước khi nạp ảnh)
    init = {}
    if any(x in a.arms for x in ("P", "PL", "S")):
        init["P"] = k1.check_init_run(a.init_root / k1.init_run_name(k, s, False, a.sign), null=False)
    if "N" in a.arms:
        init["N"] = k1.check_init_run(a.init_root / k1.init_run_name(k, s, True, a.sign), null=True)
    if "A" in a.arms:
        init["A"] = k1.check_r1_run(a.init_root_r1 / k1.r1_run_name(k, s, a.sign), k, s)
    s2 = k1.shifted_seed(s)
    if "P2" in a.arms:
        init["P2"] = k1.check_init_run(a.init_root / k1.init_run_name(k, s2, False, a.sign), null=False)
    if "A2" in a.arms:
        init["A2"] = k1.check_r1_run(a.init_root_r1 / k1.r1_run_name(k, s2, a.sign), k, s2)
    if "AN" in a.arms:
        init["AN"] = k1.check_r1_run(a.init_root_r1 / k1.r1_run_name(k, s, a.sign, null=True), k, s, null=True)
    print("khởi tạo:", {x: v["run"] for x, v in init.items()})

    # ---- dữ liệu đích: fold k chỉ để chấm
    rows = TD.read_manifest(a.vindr_dir)
    by_image = {}
    for p in (a.annotations_train, a.annotations_test):
        by_image.update(SL.classes_by_image(p))
    classes = SG.load_sign(a.sign)["target"]["box_classes"]
    cf = TC.split_for_fold(rows, TC.read_folds(a.crossfit), by_image, classes, k, seed=k1.SPLIT_SEED)
    ev, val, tl = cf["eval"], cf["val"], cf["train_labeled"]
    assert not ({r["image_id"] for r in ev} & {r["image_id"] for r in tl + val}), "rò rỉ: ảnh fold chấm nằm trong tập có nhãn"
    ytl = np.array([1 if r["role"] == "positive" else 0 for r in tl])
    subsets = {k1.k_label(K): k1.select_labeled(ytl, k, s, K) for K in a.ks}
    union = np.unique(np.concatenate(list(subsets.values())))
    pos_in = {kl: np.searchsorted(union, idx) for kl, idx in subsets.items()}          # vị trí trong mảng ảnh đã nạp
    lab_rows = [tl[i] for i in union]
    xe, ye, ide, _ = TD.load_png_split(a.vindr_dir, ev, TD.MAIN)
    xv, yv, _, _ = TD.load_png_split(a.vindr_dir, val, TD.MAIN)
    xl = np.stack([TD.load_png(a.vindr_dir, r) for r in lab_rows])
    yl = ytl[union]
    print(f"fold đích {k}: chấm {len(ye)} ảnh ({int(ye.sum())} dương); val {len(yv)}; có nhãn {len(tl)} ({int(ytl.sum())} dương), nạp {len(union)} ảnh cho "
          + ", ".join(f"K={kl}: {int(ytl[i].sum())}+/{int((1 - ytl[i]).sum())}-" for kl, i in subsets.items()))
    ev_by = {r["image_id"]: r for r in ev}
    Xb_e, Xb_v, Xb_l = (B.factor_matrix(rr, a.vindr_dir) for rr in ([ev_by[i] for i in ide], [r for r in val if r["role"] in TD.MAIN], lab_rows))

    cols, cols_v, info = {}, {}, {"losses": {}, "loss_ok": {}}
    nih = None
    if a.nih_cache.exists():
        from drr_pipeline import nih_eval as N
        nrows = N.select(N.read_manifest(a.nih_manifest), a.sign, 18.0)
        z = np.load(a.nih_cache, allow_pickle=False)
        pos_of = {n: i for i, n in enumerate(z["names"])}
        if all(r["image"] in pos_of for r in nrows):
            nih = {"rows": nrows, "x": z["x"][[pos_of[r["image"]] for r in nrows]], "scores": {}}
        else:
            print("cache NIH nhi không khớp manifest: bỏ phần mô tả NIH")

    # ---- điểm và đặc trưng của checkpoint khởi tạo, ImageNet đóng băng
    feats = {}
    m1_scores = None
    net = None                                              # K3a2 (chỉ P2/A2) không nạp mạng nào ở bước này; `del net` bên dưới vẫn hợp lệ
    if "P" in init:
        net = Net(dev, pretrained=False)
        net.model.load_state_dict(torch.load(Path(init["P"]["dir"]) / "best.pt", map_location="cpu"))
        m1_scores = (net.predict(xe), net.predict(xv), net.predict(xl))
        cols["M1_init"], cols_v["M1_init"] = m1_scores[0], m1_scores[1]
        if "PL" in a.arms:
            feats["PL"] = (k1.features(net, xe), k1.features(net, xv), k1.features(net, xl))
        if nih is not None:
            nih["scores"]["M1_init"] = net.predict(nih["x"])
    if "N" in init:
        net = Net(dev, pretrained=False)
        net.model.load_state_dict(torch.load(Path(init["N"]["dir"]) / "best.pt", map_location="cpu"))
        cols["NULL_init"], cols_v["NULL_init"] = net.predict(xe), net.predict(xv)
    if "A" in init:
        net = Net(dev, pretrained=False)
        net.model.load_state_dict(torch.load(Path(init["A"]["dir"]) / "best.pt", map_location="cpu"))
        cols["R1_init"], cols_v["R1_init"] = net.predict(xe), net.predict(xv)
    if "AN" in init:
        net = Net(dev, pretrained=False)
        net.model.load_state_dict(torch.load(Path(init["AN"]["dir"]) / "best.pt", map_location="cpu"))
        cols["NULLR1_init"], cols_v["NULLR1_init"] = net.predict(xe), net.predict(xv)
    if "L" in a.arms:
        net = Net(dev, pretrained=True)
        feats["L"] = (k1.features(net, xe), k1.features(net, xv), k1.features(net, xl))
    del net

    for K in a.ks:
        kl = k1.k_label(K)
        i = pos_in[kl]
        yk = yl[i]
        bseed = k1.batch_seed(k, s, K)
        # ---- nhánh probe (CPU)
        for arm in ("L", "PL"):
            if arm in feats:
                fe, fv, fl = feats[arm]
                cols[k1.col(arm, K)], cols_v[k1.col(arm, K)] = k1.logreg_scores(fl[i], yk, [fe, fv])
        if "B0" in a.arms:
            se_v = B.b0_strict(Xb_l[i], yk, np.r_[Xb_e, Xb_v])
            cols[k1.col("B0", K)], cols_v[k1.col("B0", K)] = se_v[:len(ye)], se_v[len(ye):]
        if "S" in a.arms and m1_scores is not None:
            Zl = np.c_[Xb_l, k1.logit(m1_scores[2])]
            Ze = np.c_[np.r_[Xb_e, Xb_v], k1.logit(np.r_[m1_scores[0], m1_scores[1]])]
            se_v = B.b0_strict(Zl[i], yk, Ze)
            cols[k1.col("S", K)], cols_v[k1.col("S", K)] = se_v[:len(ye)], se_v[len(ye):]
        # ---- nhánh tinh chỉnh (GPU)
        for arm in k1.FINETUNE_ARMS + k1.K2_ARMS + k1.K3B_ARMS + k1.K3A2_ARMS:
            if arm not in a.arms:
                continue
            net = Net(dev, pretrained=arm == "T")
            if arm in ("P", "N", "A", "AN", "P2", "A2"):
                net.model.load_state_dict(torch.load(Path(init[arm]["dir"]) / "best.pt", map_location="cpu"))
            t1 = time.time()
            losses = k1.finetune(net, xl[i], yk, bseed, steps=a.steps)
            c = k1.col(arm, K)
            cols[c], cols_v[c] = net.predict(xe), net.predict(xv)
            info["losses"][c], info["loss_ok"][c] = losses, k1.loss_decreased(losses)
            if nih is not None and K == k1.K_MAIN and arm in ("P", "T", "A", "AN"):
                nih["scores"][c] = net.predict(nih["x"])
            print(f"  {c}: {time.time() - t1:.0f}s, loss {losses[0]:.3f} -> {losses[-1]:.3f}, AUROC {Mx.auroc(ye, cols[c]):.3f}", flush=True)
            del net
        print(f"K={kl}: " + ", ".join(f"{c} {Mx.auroc(ye, v):.3f}" for c, v in cols.items() if c.endswith('_' + kl)), flush=True)

    # ---- ghi
    phot = [ev_by[i].get("photometric", "") for i in ide]
    names = list(cols)
    with open(out / "predictions.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "label", "photometric", *names])
        for j in range(len(ye)):
            w.writerow([ide[j], int(ye[j]), phot[j], *(f"{cols[c][j]:.6f}" for c in names)])
    if nih is not None and nih["scores"]:
        with open(out / "nih_peds_predictions.csv", "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            nn_ = list(nih["scores"])
            w.writerow(["image", "patient_id", "view", "label", *nn_])
            for j, r in enumerate(nih["rows"]):
                w.writerow([r["image"], r["patient_id"], r["view"], int(r[a.sign] == "positive"), *(f"{nih['scores'][c][j]:.6f}" for c in nn_)])
    res = {"target_fold": k, "seed": s, "sign": a.sign, "args": {kk: (str(v) if isinstance(v, Path) else v) for kk, v in vars(a).items()},
           "config": {"steps": a.steps, "batch": k1.BATCH, "lr": k1.LR, "wd": k1.WD, "pos_weight": k1.POS_WEIGHT, "neg_ratio": k1.NEG_RATIO, "C": k1.LOGREG_C,
                      "split_seed": k1.SPLIT_SEED, "subset_seed": k1.SUBSET_SEED, "checkpoint": "last_step"},
           "init": init, "n_eval": int(len(ye)), "n_eval_pos": int(ye.sum()), "n_val": int(len(yv)), "n_train_labeled": int(len(tl)),
           "labeled_ids": {kl: [tl[j]["image_id"] for j in idx] for kl, idx in subsets.items()},
           "metrics": {c: col_metrics(ye, cols[c], yv, cols_v[c]) for c in names}, **info, "sec": round(time.time() - t0)}
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(f"SELECTED K={k1.K_MAIN}: " + ", ".join(f"{c} {res['metrics'][c]['auroc']:.3f}" for c in names if c.endswith(f"_{k1.K_MAIN}")))
    print("saved:", out, f"({res['sec']} s)")


if __name__ == "__main__":
    main()
