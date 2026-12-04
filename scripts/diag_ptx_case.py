"""Chẩn đoán một ca mask giả tràn khí: mask ReX 2g bị mất ở bước nào (chỉ in số, không in câu báo cáo).

Cần CT còn trên đĩa: chạy trước `make_ptx_masks.py --cases <vol> --only-extra --redo --keep-raw`, xong thì `make_ptx_masks.py --cleanup`.

  python scripts/diag_ptx_case.py --volume <tên volume>

In: HU của voxel ReX; tỉ lệ voxel ReX còn lại qua từng bước (cơ thể, lồng sườn, trung thất, khí lồng ngực, HU, phổi, ứng viên, kết quả)
cho từng nguồn phổi (hu, và totalseg nếu work_dir/totalseg/<vol>/ đã có); các thành phần khí và lý do bị bỏ; dải z của lồng sườn.
Ghi ảnh chồng lớp vào work_dir/diag/<vol>.png (ảnh CT: dữ liệu có giấy phép, nằm ngoài git, không chia sẻ).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drr_pipeline import ctrate_geometry as G  # noqa: E402
from drr_pipeline.masks import pneumothorax as P  # noqa: E402
from drr_pipeline.masks import storage as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("make_ptx_masks", ROOT / "scripts/make_ptx_masks.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def pct(a, b):
    n = int(b.sum())
    return round(100.0 * int((a & b).sum()) / n, 1) if n else None


def main():
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", required=True)
    ap.add_argument("--storage", type=Path, default=S.DEFAULT_STORAGE)
    ap.add_argument("--config", type=Path, default=P.DEFAULT_CONFIG)
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args()
    import json
    import nibabel as nib
    name = a.volume if a.volume.endswith(".nii.gz") else a.volume + ".nii.gz"
    cfg = S.load_storage(a.storage)
    params = P.load_config(a.config)
    rex, work = cfg["rex_root"], cfg["work_dir"]
    plan = json.loads((rex / "manifests/rex_download_plan.json").read_text(encoding="utf-8-sig"))
    job = next(j for j in plan["jobs"] if j["volume_name"] == name)
    srcs, ptx_ids = M.sources_for(name, job, M.SIGN, rex, work)
    for s in srcs:
        if not Path(s["path"]).exists():
            raise SystemExit(f"thiếu {s['kind']} {s['path']}: chạy make_ptx_masks.py --cases {a.volume} --only-extra --redo --keep-raw")
    row = M.make_metadata_reader(rex)(name)
    sp = G.spacing_from_metadata(row)
    hu = G.raw_to_hu(np.asarray(nib.load(str(next(s for s in srcs if s["kind"] == "ct")["path"])).dataobj), row)
    masks = np.asarray(nib.load(str(next(s for s in srcs if s["kind"] == "mask")["path"])).dataobj)
    print(f"CT {hu.shape}, spacing {tuple(round(x, 3) for x in sp)}; mask ReX {masks.shape}, kênh 2g {ptx_ids}")
    ref = G.sign_labelmap(masks, ptx_ids, hu.shape) > 0
    del masks
    vml = float(np.prod(sp)) / 1000
    q = np.percentile(hu[ref], [5, 25, 50, 75, 95]).round().astype(int).tolist() if ref.any() else []
    print(f"ReX: {ref.sum() * vml:.1f} mL; HU p5/25/50/75/95 = {q}; tỉ lệ < -950: {pct(hu < -950, ref)}%, < -400: {pct(hu < -400, ref)}%")

    sources = ["hu"]
    ts_dir = work / "totalseg" / name.removesuffix(".nii.gz")
    organs = None
    if all((ts_dir / f"{n}.nii.gz").exists() for n in M.ts_organs(params)):
        organs = M.load_organs(work / "totalseg", name, M.ts_organs(params))
        sources.append("totalseg")
        lung_ts = np.any([organs[n] for n in params["lung"]["totalseg_lung"]], axis=0)
        print(f"TotalSegmentator: phổi {lung_ts.sum() * vml:.0f} mL; ReX nằm trong phổi TS: {pct(lung_ts, ref)}%; "
              + ", ".join(f"{n} {pct(organs[n], ref)}%" for n in params["exclude_organs"] if n in organs))

    keep = {}
    for src in sources:
        p = copy.deepcopy(params)
        p["lung"]["source"] = src
        if src != "totalseg":
            p["exclude_organs"] = []
        st = {}
        lab, diag = P.segment(hu, sp, p, organs if src == "totalseg" else None, stages=st)
        wsp = st["work_spacing"]
        r = P.downsample_mask(ref, st["hu"].shape)
        h = st["hu"]
        steps = [("body", st["body"]), ("cavity (lồng sườn)", st["cavity"]), ("pleural (trừ trung thất)", st["pleural"]),
                 ("thoracic_air", st["thoracic_air"]), (f"HU<{p['candidate']['air_hu']}", h < p["candidate"]["air_hu"]),
                 ("không phải phổi", ~st["lung"]), ("không phải cơ quan loại", ~st["excluded"]),
                 ("candidate", st["candidate"]), ("ptx cuối", st["ptx"])]
        print(f"\n== nguồn phổi {src}: % voxel ReX (lưới tính) còn ở mỗi bước, riêng lẻ")
        for k, m in steps:
            print(f"  {k:28s} {pct(m, r)}")
        print(f"  trong trung thất: {pct(st['mediastinum'], r)}%")
        keep[src] = (st, lab)

    st = keep["hu"][0]
    h, wsp, valid = st["hu"], st["work_spacing"], st["valid"]
    r = P.downsample_mask(ref, h.shape)
    vw = float(np.prod(wsp)) / 1000
    zs = np.nonzero(valid)[0]
    body_air = (h < -400) & st["body"]
    zair = np.nonzero(body_air.any(axis=(0, 1)))[0]
    print(f"\nlồng sườn: lát hợp lệ z {zs.min() * wsp[2]:.0f}–{zs.max() * wsp[2]:.0f} mm ({len(zs)} lát); "
          f"khí trong cơ thể z {zair.min() * wsp[2]:.0f}–{zair.max() * wsp[2]:.0f} mm")
    print(f"khí trong cơ thể (HU<-400): {body_air.sum() * vw:.0f} mL; trong lồng sườn: {(body_air & st['cavity']).sum() * vw:.0f} mL; "
          f"sau trừ trung thất: {(body_air & st['pleural']).sum() * vw:.0f} mL; khí lồng ngực giữ: {st['thoracic_air'].sum() * vw:.0f} mL")
    t = params["thoracic_air"]
    air = (h < t["hu"]) & st["pleural"]
    core = ndi.binary_erosion(air, iterations=int(t["erode_vox"])) if t["erode_vox"] else air
    lab_c, n = ndi.label(core)
    z_top = zs.min() + t["top_frac"] * (zs.max() - zs.min())
    if n:
        sizes = np.bincount(lab_c.ravel())[1:] * vw
        zmax = np.asarray(ndi.maximum(P._zindex(h.shape), lab_c, np.arange(1, n + 1)))
        hit = np.bincount(lab_c[r], minlength=n + 1)[1:]
        order = np.argsort(-sizes)[:8]
        print(f"thành phần khí (sau ăn mòn {t['erode_vox']}), z_top {z_top * wsp[2]:.0f} mm, ngưỡng {t['min_volume_ml']} mL:")
        for i in order:
            ok = sizes[i] >= t["min_volume_ml"] and zmax[i] >= z_top
            print(f"  {sizes[i]:8.1f} mL  zmax {zmax[i] * wsp[2]:5.0f} mm  voxel ReX {hit[i]:6d}  {'GIỮ' if ok else 'bỏ'}")
    # vị trí từng thành phần ReX
    rl, rn = ndi.label(r, structure=np.ones((3, 3, 3)))
    inside = ndi.distance_transform_edt(st["cavity"], sampling=wsp)
    outside = ndi.distance_transform_edt(~st["cavity"], sampling=wsp)
    for i in range(1, rn + 1):
        c = rl == i
        xi, yi, zi = np.nonzero(c)
        print(f"ReX thành phần {i}: {c.sum() * vw:.1f} mL, x {xi.min()}–{xi.max()}, y(trước->sau) {yi.min()}–{yi.max()}, "
              f"z {zi.min() * wsp[2]:.0f}–{zi.max() * wsp[2]:.0f} mm (lưới tính {h.shape}); "
              f"trong lồng sườn {pct(st['cavity'], c)}%, cách thành (trong) trung vị {np.median(inside[c & st['cavity']]) if (c & st['cavity']).any() else 0:.1f} mm, "
              f"ngoài lồng sườn xa nhất {outside[c].max():.1f} mm")

    if a.no_png:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zc = int(np.median(np.nonzero(r)[2])) if r.any() else h.shape[2] // 2
    yc = int(np.median(np.nonzero(r)[1])) if r.any() else h.shape[1] // 2
    fig, ax = plt.subplots(1, 2 + ("totalseg" in keep), figsize=(6 * (2 + ("totalseg" in keep)), 6))
    panels = [("hu: trục z", "hu", lambda m: m[:, :, zc].T), ("hu: vành y", "hu", lambda m: np.flipud(m[:, yc, :].T))]
    if "totalseg" in keep:
        panels.append(("totalseg: trục z", "totalseg", lambda m: m[:, :, zc].T))
    for axi, (title, src, sl) in zip(np.atleast_1d(ax), panels):
        s = keep[src][0]
        axi.imshow(sl(np.clip(s["hu"], -1000, 200)), cmap="gray")
        for m, col in ((s["cavity"], "yellow"), (s["mediastinum"], "cyan"), (s["thoracic_air"], "blue"),
                       (r, "lime"), (s["ptx"], "red")):
            axi.contour(sl(m.astype(float)), levels=[0.5], colors=col, linewidths=0.8)
        axi.set_title(f"{title} (vàng lồng sườn, lam trung thất, xanh dương khí LN, lục ReX, đỏ dự đoán)", fontsize=7)
        axi.axis("off")
    out = work / "diag" / (name.removesuffix(".nii.gz") + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"\nảnh: {out}")


if __name__ == "__main__":
    main()
