"""Kiểm cache DRR nguồn ReX/CT-RATE TRƯỚC khi huấn luyện (không cần GPU, không cần CT).

Kiểm đúng như `train_cls.py` sẽ đọc cache: theo yaml chia fold (`roles`, `folds`, `pairs`) và luật nhãn của configs/signs/<dấu hiệu>.yaml.

    python scripts/qc_drr_rex.py check --sign consolidation --splits data/processed/source_splits/consolidation_Rm.yaml
    python scripts/qc_drr_rex.py check --sign consolidation --splits ... --sample 100           # chạy nhanh trên 100 ca ngẫu nhiên
    python scripts/qc_drr_rex.py check ... --vindr-dir data/processed/vindr_pcxr                # thêm hàng ảnh VinDr-PCXR thật vào bảng ảnh để so hướng
    python scripts/qc_drr_rex.py check ... --manifest data/processed/drr/drr_manifest.json      # kiểm thêm sha256 với manifest của sync_drr_hf.py
    python scripts/qc_drr_rex.py compare --a data/processed/drr --b data/processed/drr_recheck --sign consolidation   # tái lập

`check` ghi outputs/qc/<dấu hiệu>_<tên yaml>.md (+ .json, _sheet.png) và thoát mã 1 nếu có LỖI (không nên huấn luyện); CẢNH BÁO không làm thoát mã 1.
LỖI: ca thiếu/hỏng/NaN/hình dạng không khớp; ca âm có nhãn tổn thương; ảnh trắng/đen; quá 2% CT dương không có pose nào qua luật nhãn (ít hơn: cảnh báo); trung vị tỉ lệ pose dương
qua luật dưới 0,5; ca trong `pairs` thiếu; sha256 lệch manifest.
CẢNH BÁO: ca ngoại lai; AUROC của một đặc trưng thô DRR (độ sáng, độ phủ, độ dài tia, tham số pose) giữa ca dương và âm >= 0,70 (đường tắt có
thể học, kiểm soát ở docs/specs/P1-NEG-negative-source-ablation.md mục 4); fold thiếu ca dương dùng được; hướng ảnh không đồng nhất giữa các ca.
Các ngưỡng cảnh báo là mặc định đề xuất, chưa đăng ký trước. Kiểm bằng mắt (bảng ảnh) vẫn là bước bắt buộc: script không phát hiện được DRR bị lật trái-phải
đồng loạt hoặc tổn thương sai vị trí; chỉ so sánh bằng mắt với ảnh thật (hàng VinDr) mới thấy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

KEYS = ("M", "R", "rot", "trans")
FEATURES = ["mean_u8", "std_u8", "body_frac", "ray_len", "rot_abs", "trans_abs", "border_touch"]


def pose_keys(role: str) -> str:
    """Tư thế dùng cho huấn luyện: CT dương dùng pose 'positive', CT âm dùng pose 'normal' (SourceDRR, case_roles)."""
    return "positive" if role == "positive" else "normal"


def check_arrays(z: dict) -> list:
    """Lỗi cấu trúc của một cache: thiếu khoá, NaN/Inf, âm, hình dạng/dtype sai. Trả về danh sách chuỗi (rỗng nếu ổn)."""
    errs = []
    for kind in ("normal", "positive"):
        for k in KEYS:
            if f"{k}_{kind}" not in z:
                errs.append(f"thiếu {k}_{kind}")
        if any(f"{k}_{kind}" not in z for k in KEYS):
            continue
        M, R, rot, tr = (z[f"{k}_{kind}"] for k in KEYS)
        if M.ndim != 4 or M.shape[1] != 3 or R.shape != M.shape:
            errs.append(f"hình dạng M/R_{kind} {M.shape}/{R.shape} (cần (n, 3, H, W) giống nhau)")
            continue
        if len(rot) != len(M) or len(tr) != len(M) or rot.shape[-1] != 3 or tr.shape[-1] != 3:
            errs.append(f"số pose không khớp ở {kind}: M {len(M)}, rot {rot.shape}, trans {tr.shape}")
        for k in KEYS:
            a = z[f"{k}_{kind}"]
            if not np.isfinite(a).all():
                errs.append(f"{k}_{kind} có NaN/Inf")
        if (M < -1e-6).any() or (R < -1e-6).any():
            errs.append(f"M/R_{kind} có giá trị âm")
    return errs


def pose_stats(M, R, w, thresholds_T2, min_px):
    """Đặc trưng cho từng pose của một ca: (ảnh uint8 pose đầu, mảng (n, len(FEATURES)-2) đặc trưng ảnh, số pixel nhãn mỗi pose, ảnh nhãn pose đầu)."""
    from drr_pipeline import dataset as D
    from drr_pipeline.weighted import weighted_from_projections
    feats, npx, first = [], [], None
    for i in range(len(M)):
        p, _, pi2, _ = weighted_from_projections(M[i], R[i], tuple(w), 0.0, 0.0)
        img = D.to_uint8(p)
        mask = pi2 > thresholds_T2[0]
        body = p > 0
        L = M[i].sum(axis=0)
        edge = np.concatenate([body[0], body[-1], body[:, 0], body[:, -1]])
        feats.append([img[body].mean() if body.any() else 0.0, img[body].std() if body.any() else 0.0, body.mean(),
                      L[body].mean() if body.any() else 0.0, edge.mean()])
        npx.append(int(mask.sum()))
        if first is None:
            first = (img, mask.astype(np.uint8))
    return first, np.array(feats), np.array(npx)


def lr_sign(img_first_rows) -> float:
    """Chênh lệch sáng nửa phải trừ nửa trái ở 1/3 dưới ảnh (chỉ để so đồng nhất hướng giữa các ca; chưa hiệu chỉnh)."""
    h, w = img_first_rows.shape
    low = img_first_rows[int(h * 0.55):int(h * 0.9)].astype(float)
    return float(low[:, w // 2:].mean() - low[:, :w // 2].mean())


def vindr_lr_values(vindr_dir, n=300, seed=0):
    """Giá trị lr_sign trên tối đa n ảnh VinDr-PCXR thật vai trò 'negative' (để hiệu chỉnh đặc trưng hướng ảnh)."""
    import csv
    from PIL import Image
    d = Path(vindr_dir)
    if not (d / "manifest.csv").exists():
        return None
    rows = [r for r in csv.DictReader(open(d / "manifest.csv", encoding="utf8")) if r.get("role") == "negative"]
    rng = np.random.default_rng(seed)
    vals = []
    for i in rng.permutation(len(rows))[:n * 2]:
        p = d / rows[i]["split"] / f"{rows[i]['image_id']}.png"
        if p.exists():
            vals.append(lr_sign(np.array(Image.open(p).convert("L"))))
        if len(vals) >= n:
            break
    return np.array(vals) if vals else None


def orientation_note(drr_lr, vindr_lr, min_consistency=0.85, max_minority=0.15):
    """Hiệu chỉnh đặc trưng hướng ảnh (dấu của chênh sáng phải trừ trái ở 1/3 dưới) trên ảnh thật rồi so với DRR.
    Chỉ cảnh báo khi ảnh thật cho dấu nhất quán (>= min_consistency cùng dấu): khi đó (a) đa số DRR ngược dấu: có thể lật đồng loạt;
    (b) thiểu số DRR > max_minority: hướng không đồng nhất. Nếu ảnh thật không nhất quán thì đặc trưng không phân biệt được hướng: bỏ qua."""
    out = {"warning": None, "note": "", "drr_pos_frac": None, "vindr_pos_frac": None}
    if len(drr_lr) < 10:
        return out
    dpos = float((np.asarray(drr_lr) > 0).mean())
    out["drr_pos_frac"] = dpos
    if vindr_lr is None or len(vindr_lr) < 30:
        out["note"] = f"hướng ảnh: chưa hiệu chỉnh (không có --vindr-dir); {dpos:.0%} ca âm có chênh dương, không dùng để kết luận"
        return out
    vpos = float((np.asarray(vindr_lr) > 0).mean())
    out["vindr_pos_frac"] = vpos
    cons = max(vpos, 1 - vpos)
    if cons < min_consistency:
        out["note"] = (f"hướng ảnh: đặc trưng KHÔNG phân biệt được hướng (ảnh VinDr thật chỉ {cons:.0%} cùng dấu); bỏ qua, chỉ dựa vào bảng ảnh")
        return out
    v_sign_pos = vpos > 0.5
    agree = dpos if v_sign_pos else 1 - dpos
    out["note"] = f"hướng ảnh: VinDr thật {cons:.0%} cùng dấu; DRR âm cùng dấu với ảnh thật ở {agree:.0%} ca"
    if agree < 0.5:
        out["warning"] = out["note"] + ": đa số DRR NGƯỢC dấu với ảnh thật, có thể bị lật trái-phải đồng loạt (kiểm bảng ảnh)"
    elif 1 - agree > max_minority:
        out["warning"] = out["note"] + ": một phần đáng kể DRR ngược dấu, hướng có thể không đồng nhất (kiểm bảng ảnh)"
    return out


def auroc_feature(y, x) -> float:
    from drr_pipeline.metrics import auroc
    return auroc(y, x)


def robust_outliers(values: dict, z_thr: float = 4.0) -> list:
    """Ca có |z| > z_thr theo trung vị/MAD trên một đặc trưng (values: {ca: giá trị})."""
    v = np.array(list(values.values()), float)
    if len(v) < 8:
        return []
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-9
    return [c for c, x in values.items() if abs(x - med) / mad > z_thr]


def check_cases(cache_root, profile, view, cases, roles, w, T2, min_px, normal_w=None):
    """Đọc từng ca; trả về (per_case dict, errors list). per_case[ca] = {role, pose_kind, n_poses, kept_frac, feats (mean), lr_sign, first (img, mask)}."""
    from drr_pipeline import dataset as D
    per, errors = {}, []
    for c in cases:
        f = D.cache_path(cache_root, profile, view, c)
        if not Path(f).exists():
            errors.append(f"{c}: THIẾU cache {f}")
            continue
        try:
            z = D.load_cache(f)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{c}: không đọc được ({e})")
            continue
        e = check_arrays(z)
        if e:
            errors += [f"{c}: {x}" for x in e]
            continue
        role = roles[c]
        kind = pose_keys(role)
        M, R = z[f"M_{kind}"], z[f"R_{kind}"]
        first, feats, npx = pose_stats(M, R, (normal_w if role == "negative" and normal_w else w), [T2], min_px)
        rot, tr = z[f"rot_{kind}"], z[f"trans_{kind}"]
        kept = float((npx >= max(min_px, 1)).mean())
        if role == "negative" and npx.max() > 0:
            errors.append(f"{c}: CT ÂM có nhãn tổn thương (tối đa {int(npx.max())} pixel)")
        if (feats[:, 2] < 0.05).any() or first[0].max() == first[0].min():
            errors.append(f"{c}: ảnh trắng/đen hoặc thân gần như vắng (body_frac < 5%)")
        per[c] = dict(role=role, pose_kind=kind, n_poses=len(M), kept_frac=kept,
                      feats=np.concatenate([feats.mean(0), [np.abs(rot).mean(), np.abs(tr).mean()]]),
                      lr=lr_sign(first[0]), first=first, npx_mean=float(npx.mean()))
    return per, errors


def shortcut_table(per):
    """AUROC (ca dương so với ca âm) cho từng đặc trưng thô DRR theo ca."""
    cs = sorted(per)
    y = np.array([1 if per[c]["role"] == "positive" else 0 for c in cs])
    names = ["mean_u8", "std_u8", "body_frac", "ray_len", "border_touch", "rot_abs", "trans_abs"]
    idx = {"mean_u8": 0, "std_u8": 1, "body_frac": 2, "ray_len": 3, "border_touch": 4, "rot_abs": 5, "trans_abs": 6}
    out = {}
    for n in names:
        x = np.array([per[c]["feats"][idx[n]] for c in cs])
        out[n] = auroc_feature(y, x)
    return out


def fold_table(folds, per, roles):
    rows = []
    for k, cs in sorted(folds.items()):
        pos = [c for c in cs if roles.get(c) == "positive"]
        neg = [c for c in cs if roles.get(c) == "negative"]
        pos_ok = [c for c in pos if c in per and per[c]["kept_frac"] > 0]
        neg_ok = [c for c in neg if c in per]
        rows.append(dict(fold=k, pos=len(pos), neg=len(neg), pos_usable=len(pos_ok), neg_usable=len(neg_ok)))
    return rows


def contact_sheet(per, path, n_each=12, seed=0, vindr_dir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    pos = sorted(c for c in per if per[c]["role"] == "positive")
    neg = sorted(c for c in per if per[c]["role"] == "negative")
    pick = [(c, "dương") for c in rng.permutation(pos)[:n_each]] + [(c, "âm") for c in rng.permutation(neg)[:n_each]]
    real = []
    if vindr_dir:
        import csv
        from PIL import Image
        rows = [r for r in csv.DictReader(open(Path(vindr_dir) / "manifest.csv", encoding="utf8")) if r.get("role") == "negative"]
        for r in [rows[i] for i in rng.permutation(len(rows))[:6]] if rows else []:
            p = Path(vindr_dir) / r["split"] / f"{r['image_id']}.png"
            if p.exists():
                real.append((np.array(Image.open(p).convert("L")), f"VinDr thật, {r.get('age_months', '?')} th"))
    cols = 6
    n = len(pick) + len(real)
    rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(cols * 2.3, rws * 2.5), squeeze=False)
    for a in axs.ravel():
        a.axis("off")
    for k, (c, lab) in enumerate(pick):
        img, mask = per[c]["first"]
        ax = axs[k // cols][k % cols]
        ax.imshow(img, cmap="gray")
        if mask.any():
            ax.contour(mask, levels=[0.5], colors="r", linewidths=0.8)
        ax.set_title(f"{lab} {c[-12:]}\nlệch {per[c]['lr']:+.0f}", fontsize=7)
    for j, (img, lab) in enumerate(real):
        k = len(pick) + j
        ax = axs[k // cols][k % cols]
        ax.imshow(img, cmap="gray")
        ax.set_title(lab, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_check(a):
    import yaml
    from drr_pipeline import signs as SG
    from drr_pipeline import train_data as T
    cfg = SG.load_sign(a.sign)
    mk = T.sign_source_kwargs(cfg)
    w, T2, min_px = mk["weights"][0], mk["thresholds"][0], mk["min_px"]
    y = yaml.safe_load(a.splits.read_text(encoding="utf8"))
    roles = y["roles"]
    folds = {int(k): list(v) for k, v in y["folds"].items()}
    cases = sorted(roles)
    if a.sample:
        rng = np.random.default_rng(a.seed)
        cases = sorted(rng.permutation(cases)[:a.sample].tolist())
    cache_root = a.drr_out or ROOT / "data/processed/drr" / a.sign
    per, errors = check_cases(cache_root, a.profile, a.view, cases, roles, w, T2, min_px)
    warns = []
    pairs = y.get("pairs") or {}
    for p, n in pairs.items():
        for c in (p, n):
            if (not a.sample) and c not in per and not any(e.startswith(c + ":") for e in errors):
                errors.append(f"{c}: ca trong `pairs` không có cache")
    pos = [c for c in per if per[c]["role"] == "positive"]
    neg = [c for c in per if per[c]["role"] == "negative"]
    kept = np.array([per[c]["kept_frac"] for c in pos]) if pos else np.array([])
    unusable = sorted(c for c in pos if per[c]["kept_frac"] == 0)
    if unusable:
        msg = (f"{len(unusable)}/{len(pos)} CT dương không có pose nào qua luật nhãn (>= {min_px} pixel): ca không đóng góp ca dương khi huấn luyện "
               f"(SourceDRR bỏ chúng, không gây lỗi); danh sách trong .json")
        (errors if len(unusable) > a.max_unusable_frac * len(pos) else warns).append(msg + (f": {unusable[:6]}" if len(unusable) <= 6 else ""))
    if len(kept) and np.median(kept) < 0.5:
        errors.append(f"trung vị tỉ lệ pose qua luật nhãn của CT dương chỉ {np.median(kept):.2f} (< 0,5): luật nhãn (>= {min_px} pixel) hoặc tư thế bất hợp lý")
    low = sorted(c for c in pos if 0 < per[c]["kept_frac"] < 0.3)
    if low:
        warns.append(f"{len(low)} CT dương có < 30% pose qua luật nhãn (tổn thương nhỏ): {low[:5]}")
    out_by_feat = {}
    for fi, name in enumerate(FEATURES[:4]):
        for role, grp in (("dương", pos), ("âm", neg)):
            o = robust_outliers({c: per[c]["feats"][fi] for c in grp})
            if o:
                out_by_feat[f"{name}/{role}"] = o
    for k, v in out_by_feat.items():
        warns.append(f"ngoại lai {k}: {len(v)} ca, ví dụ {v[:4]}")
    sc = shortcut_table(per) if pos and neg else {}
    for k, v in sc.items():
        if not np.isnan(v) and (v >= 0.70 or v <= 0.30):
            warns.append(f"đường tắt có thể học: AUROC(dương so với âm) của '{k}' = {v:.3f}")
    ft = fold_table(folds, per, roles) if not a.sample else []
    for r in ft:
        if r["pos_usable"] < 0.8 * r["pos"] and r["pos"]:
            warns.append(f"fold {r['fold']}: chỉ {r['pos_usable']}/{r['pos']} ca dương dùng được")
    lrs = np.array([per[c]["lr"] for c in per if per[c]["role"] == "negative"])
    vin = vindr_lr_values(a.vindr_dir) if a.vindr_dir else None
    orient = orientation_note(lrs, vin)
    if orient["warning"]:
        warns.append(orient["warning"])
    man_note = ""
    if a.manifest:
        from sync_drr_hf import verify_files
        mf = json.loads(Path(a.manifest).read_text(encoding="utf8"))
        miss, bad = verify_files(Path(cache_root).parent, mf, [a.sign])
        man_note = f"manifest: thiếu {len(miss)}, lệch sha256 {len(bad)}"
        if miss or bad:
            errors.append(man_note + f" (ví dụ {(miss + bad)[:3]})")
    out_dir = a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{a.sign}_{a.splits.stem}" + ("_sample" if a.sample else "")
    if per and not a.no_sheet:
        contact_sheet(per, out_dir / f"{stem}_sheet.png", seed=a.seed, vindr_dir=a.vindr_dir)
    res = dict(sign=a.sign, splits=str(a.splits), n_cases_yaml=len(roles), n_checked=len(cases), n_ok=len(per), n_pos=len(pos), n_neg=len(neg),
               label_rule=dict(min_px=min_px, T2=T2), unusable_positive=unusable, orientation=orient, pos_kept_frac_median=float(np.median(kept)) if len(kept) else None,
               shortcut_auroc=sc, folds=ft, errors=errors, warnings=warns)
    (out_dir / f"{stem}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
    md = [f"# QC cache DRR: {a.sign} ({a.splits.name})", "",
          f"Đã kiểm {len(cases)}/{len(roles)} ca (đọc được {len(per)}: {len(pos)} dương, {len(neg)} âm). Luật nhãn: >= {min_px} pixel, T2 = {T2}. {man_note}", "",
          f"**Kết luận: {'LỖI, KHÔNG huấn luyện' if errors else 'không có lỗi'}; {len(warns)} cảnh báo.**", ""]
    if orient["note"]:
        md.append(orient["note"] + "\n")
    if len(kept):
        md.append(f"Tỉ lệ pose CT dương qua luật nhãn: trung vị {np.median(kept):.2f}, thấp nhất {kept.min():.2f}.\n")
    if sc:
        md += ["## AUROC đặc trưng thô (dương so với âm; gần 0,5 là tốt)", "", "| đặc trưng | AUROC |", "|---|---|"] + [f"| {k} | {v:.3f} |" for k, v in sc.items()] + [""]
    if ft:
        md += ["## Theo fold", "", "| fold | CT dương | CT âm | dương dùng được | âm dùng được |", "|---|---|---|---|---|"] + \
              [f"| {r['fold']} | {r['pos']} | {r['neg']} | {r['pos_usable']} | {r['neg_usable']} |" for r in ft] + [""]
    if errors:
        md += ["## LỖI", ""] + [f"- {e}" for e in errors[:60]] + ([f"- ... và {len(errors) - 60} lỗi nữa"] if len(errors) > 60 else []) + [""]
    if warns:
        md += ["## Cảnh báo", ""] + [f"- {x}" for x in warns] + [""]
    md += ["## Việc bắt buộc làm bằng mắt", "", f"Mở `{stem}_sheet.png`: (1) ảnh DRR trông như X-quang ngực, không bị lật/đảo so với hàng VinDr thật (nếu có); (2) đường viền đỏ (nhãn) nằm trong phổi và đúng bên với báo cáo; (3) ca dương/âm không khác nhau rõ rệt về độ sáng/khung cắt. Script không thể thay bước này."]
    (out_dir / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print("\n".join(md[:14]))
    print(f"-> {out_dir / (stem + '.md')}")
    return 1 if errors else 0


def cmd_compare(a):
    """So hai thư mục cache (ví dụ cache trên HF và bản render lại cùng cấu hình) trên các ca chung."""
    from drr_pipeline import dataset as D
    pa, pb = Path(a.a) / a.sign / "cache" / a.profile / a.view, Path(a.b) / a.sign / "cache" / a.profile / a.view
    common = sorted({p.stem for p in pa.glob("*.npz")} & {p.stem for p in pb.glob("*.npz")})
    if not common:
        sys.exit(f"không có ca chung giữa {pa} và {pb}")
    from drr_pipeline.weighted import weighted_from_projections as wfp
    bad = strict = 0
    for c in common:
        za, zb = D.load_cache(pa / f"{c}.npz"), D.load_cache(pb / f"{c}.npz")
        probs, info = [], []
        for k in za:
            if k not in zb:
                probs.append(f"thiếu {k} ở B")
            elif za[k].shape != zb[k].shape:
                probs.append(f"{k}: hình dạng {za[k].shape} và {zb[k].shape}")
            elif k[:2] in ("M_", "R_"):
                d = np.abs(za[k].astype(float) - zb[k].astype(float))
                scale = max(float(np.abs(za[k]).max()), 1e-9)
                rel = d.max() / scale                       # sai lệch tối đa so với giá trị lớn nhất của chính mảng
                info.append(f"{k}: tối đa {d.max():.3g} (= {rel:.2g} thang), p99.9 {np.percentile(d, 99.9):.3g}, tb {d.mean():.3g}")
                if rel > a.rel_tol:
                    probs.append(f"{k}: lệch {rel:.2g} thang > {a.rel_tol}")
        for kind in ("positive",):                           # nhãn suy ra: phần mà bước train thực sự dùng
            if f"M_{kind}" in za and f"M_{kind}" in zb and za[f"M_{kind}"].shape == zb[f"M_{kind}"].shape:
                n_dis = n_uni = n_p = 0
                for i in range(len(za[f"M_{kind}"])):
                    la = wfp(za[f"M_{kind}"][i], za[f"R_{kind}"][i], (1, 1, 1), 0.0, a.t2)[3] == 2
                    lb = wfp(zb[f"M_{kind}"][i], zb[f"R_{kind}"][i], (1, 1, 1), 0.0, a.t2)[3] == 2
                    n_dis += int((la ^ lb).sum()); n_uni += int((la | lb).sum()); n_p += int(la.sum())
                frac = n_dis / max(n_uni, 1)
                info.append(f"nhãn T2={a.t2}: {n_dis} pixel khác / {n_uni} pixel dương ({frac:.2%})")
                if frac > a.label_tol:
                    probs.append(f"nhãn khác {frac:.2%} > {a.label_tol:.2%}")
        exact = all(np.allclose(za[k], zb[k], rtol=a.rtol, atol=a.atol) for k in za if k in zb and za[k].shape == zb[k].shape)
        strict += not exact
        print(f"{c}: " + ("khớp" if not probs else "; ".join(probs)))
        for t in info:
            print("    " + t)
        bad += bool(probs)
    print(f"{len(common)} ca chung: {bad} ca vượt ngưỡng (lệch > {a.rel_tol} thang hoặc nhãn khác > {a.label_tol:.2%}); "
          f"{strict} ca không khớp từng phần tử (rtol {a.rtol}, atol {a.atol}; chỉ để tham khảo, GPU float32 không tất định bit)")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--sign", required=True)
    c.add_argument("--splits", type=Path, required=True)
    c.add_argument("--drr-out", type=Path, help="mặc định data/processed/drr/<dấu hiệu>")
    c.add_argument("--profile", default="moderate")
    c.add_argument("--view", default="ap")
    c.add_argument("--sample", type=int, help="chỉ kiểm N ca ngẫu nhiên (nhanh; không kiểm pairs/fold)")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--vindr-dir", type=Path, help="thư mục prep_vindr để thêm 6 ảnh thật vào bảng ảnh")
    c.add_argument("--manifest", type=Path, help="drr_manifest.json (sync_drr_hf.py)")
    c.add_argument("--out-dir", type=Path, default=ROOT / "outputs/qc")
    c.add_argument("--no-sheet", action="store_true")
    c.add_argument("--max-unusable-frac", type=float, default=0.02, help="tỉ lệ tối đa CT dương không có pose qua luật nhãn trước khi coi là LỖI (mặc định 2%%; đặt sau khi xem kết quả đầu tiên 2026-11-30: 5/522 và 1/154)")
    d = sub.add_parser("compare")
    d.add_argument("--a", type=Path, required=True, help="thư mục gốc cache A (có <dấu hiệu>/cache/...)")
    d.add_argument("--b", type=Path, required=True)
    d.add_argument("--sign", required=True)
    d.add_argument("--profile", default="moderate")
    d.add_argument("--view", default="ap")
    d.add_argument("--rtol", type=float, default=1e-4)
    d.add_argument("--atol", type=float, default=1e-3)
    d.add_argument("--rel-tol", type=float, default=1e-3, help="sai lệch tối đa cho phép so với giá trị lớn nhất của mảng (đặt trước khi có dữ liệu; chưa hiệu chỉnh)")
    d.add_argument("--label-tol", type=float, default=0.005, help="tỉ lệ pixel nhãn khác tối đa so với hợp pixel dương (0,5%%; chưa hiệu chỉnh)")
    d.add_argument("--t2", type=float, default=0.2)
    a = ap.parse_args(argv)
    return {"check": cmd_check, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
