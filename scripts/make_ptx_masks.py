"""Mask giả tràn khí 3D cho CT-RATE, xử lý TỪNG CA theo dòng chảy, kiểm chứng bằng mask ReX 2g khi có.

Mỗi ca: kiểm dung lượng trống -> tải CT (+ mask ReX nếu ca có kênh tràn khí) vào work_dir -> xác minh size + SHA-256 ->
tính mask (masks/pneumothorax.py) -> so với ReX 2g (masks/validate.py) -> ghi nhãn .nii.gz và chỉ số .json (qua .tmp rồi đổi tên)
-> cập nhật state.json -> xoá CT/mask đã tải. Không tải hàng loạt: tải ca kế tiếp chỉ sau khi ca hiện tại đã dọn.

  python scripts/make_ptx_masks.py --dry-run                         # chỉ in kế hoạch, dung lượng, không tải/ghi/xoá
  python scripts/make_ptx_masks.py --limit 1                         # một ca ReX 2g
  python scripts/make_ptx_masks.py                                   # mọi ca ReX có kênh tràn khí trong rex_download_plan.json
  python scripts/make_ptx_masks.py --png                             # mặc định: nguồn hu; TotalSegmentator chạy trong ca chỉ để trừ
                                                                     # exclude_organs (totalseg.exclude_in_hu), ảnh kiểm tra ở work_dir/diag
  python scripts/make_ptx_masks.py --lung-sources hu totalseg ts_envelope   # so các nguồn phổi (totalseg, ts_envelope: thử nghiệm)
  python scripts/make_ptx_masks.py --cases-file list.txt             # thêm ca (ví dụ báo cáo phủ định rõ, để đo khí dương giả)
  python scripts/make_ptx_masks.py --cleanup --dry-run               # liệt kê file tải dở do pipeline tạo sẽ bị xoá

Đường dẫn, ngưỡng đĩa: configs/storage.yaml. Tham số thuật toán: configs/masks/pneumothorax.yaml.
Chỉ ĐỌC từ rex_root (kế hoạch tải, metadata CT-RATE, CT/mask người dùng đã tải sẵn: dùng tại chỗ, không xoá).
Chỉ XOÁ file nằm trong work_dir và có trong state.json["owned"]. Đầu ra chứa tên volume: nằm dưới data/ (ngoài git), không commit.
Cần huggingface_hub (pip install -e ".[rex]") và `hf auth login` khi phải tải.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drr_pipeline import ctrate_geometry as G  # noqa: E402
from drr_pipeline.masks import pneumothorax as P  # noqa: E402
from drr_pipeline.masks import storage as S  # noqa: E402
from drr_pipeline.masks import validate as V  # noqa: E402

SIGN = "pneumothorax"


def ct_rel(name):
    from download_rex import original_ct_path
    return original_ct_path(name)


def select_cases(plan, sign, extra=None, limit=None):
    """[(volume_name.nii.gz, job)] : ca có kênh `sign` trước, rồi ca thêm (phải có trong kế hoạch tải)."""
    jobs = {j["volume_name"]: j for j in plan["jobs"]}
    names = [n for n, j in jobs.items() if any(c["sign"] == sign for c in j["channels"])]
    for e in extra or []:
        n = e if e.endswith(".nii.gz") else e + ".nii.gz"
        if n not in jobs:
            raise SystemExit(f"{n} không có trong rex_download_plan.json (chạy download_rex.py --stage plan --extra-ct-list)")
        if n not in names:
            names.append(n)
    return [(n, jobs[n]) for n in names[:limit]]


def sources_for(name, job, sign, rex_root, work_dir):
    """Mỗi file cần: (kind, entry, đường dẫn dùng, có phải tải không, local_dir cho hf, repo_key)."""
    out = []
    ptx = [c for c in job["channels"] if c["sign"] == sign]
    kinds = [("ct", "ct-rate", ct_rel(name))]
    if ptx:
        kinds.append(("mask", "rexgroundingct", f"segmentations/{name}"))
    for kind, folder, rel in kinds:
        entry = job.get(kind)
        if entry is None:
            raise ValueError(f"{name}: kế hoạch thiếu {kind}")
        if entry["path"] != rel:
            raise ValueError(f"{name}: đường dẫn {kind} lạ {entry['path']!r}")
        have = Path(rex_root) / "raw" / folder / rel
        if have.is_file() and have.stat().st_size == entry["size"]:
            out.append({"kind": kind, "entry": entry, "path": have, "download": False})
        else:
            local = Path(work_dir) / "raw" / folder
            out.append({"kind": kind, "entry": entry, "path": local / rel, "download": True, "local_dir": local,
                        "repo_key": "rex" if kind == "mask" else "ct"})
    return out, [c["finding_id"] for c in ptx]


def fetch(src, sources, state, download):
    """Tải một file vào work_dir (đăng ký sở hữu TRƯỚC khi tải), xác minh size + SHA-256."""
    e = src["entry"]
    state.own(src["path"])
    if not S.verified(src["path"], e["size"], e["sha256"]):
        got = Path(download(sources[f"{src['repo_key']}_repo"], e["path"], repo_type="dataset",
                            revision=sources[f"{src['repo_key']}_revision"], local_dir=src["local_dir"]))
        if got.resolve() != Path(src["path"]).resolve():
            raise ValueError(f"tải về chỗ khác dự kiến: {got}")
        if not S.verified(got, e["size"], e["sha256"]):
            raise ValueError(f"size/SHA-256 không khớp: {e['path']}")
    for side in S.hf_sidecars(src["local_dir"], e["path"]):
        state.own(side)


def load_organs(totalseg_dir, name, names):
    import nibabel as nib
    stem = name.removesuffix(".nii.gz")
    out = {}
    for n in names:
        f = Path(totalseg_dir) / stem / f"{n}.nii.gz"
        if f.exists():
            out[n] = np.asarray(nib.load(str(f)).dataobj) > 0
    return out


def ts_organs(params):
    return list(params["lung"]["totalseg_lung"]) + list(params.get("exclude_organs") or [])


def ts_command(params, inp, out_dir, names):
    t = params.get("totalseg") or {}
    exe = t.get("exe", "TotalSegmentator")
    local = Path(sys.executable).parent / "Scripts" / (exe + ".exe")
    if not Path(exe).is_file() and local.is_file():                # env conda trên Windows không có Scripts/ trong PATH
        exe = str(local)
    cmd = [exe, "-i", str(inp), "-o", str(out_dir), "-ta", "total", "--roi_subset", *names, "-d", t.get("device", "cpu")]
    if t.get("fast"):
        cmd.append("--fast")
    return cmd + [str(x) for x in t.get("extra_args") or []]


def run_totalseg_cli(cmd, tmp_dir=None):
    """Chạy TotalSegmentator; tmp_dir (nếu có) làm TMP/TEMP riêng cho tiến trình con (nnU-Net ghi tệp tạm ở đó)."""
    import os
    import subprocess
    env = None
    if tmp_dir is not None:
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "TMP": str(tmp_dir), "TEMP": str(tmp_dir), "TMPDIR": str(tmp_dir)}
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        raise RuntimeError(f"TotalSegmentator lỗi ({r.returncode}): {(r.stderr or r.stdout)[-400:]}")


def _ts_outputs_ok(out, names):
    import nibabel as nib
    try:
        for n in names:
            np.asarray(nib.load(str(out / f"{n}.nii.gz")).dataobj)
        return True
    except Exception:
        return False


def _clean_tmp_tree(tmp_dir, state):
    """Xoá tệp tạm TotalSegmentator để lại trong thư mục tạm riêng của ca (trong work_dir; đăng ký sở hữu rồi xoá), rồi thư mục rỗng."""
    tmp_dir = Path(tmp_dir)
    if not tmp_dir.exists() or not S.inside(tmp_dir, state.work_dir):
        return
    files = [p for p in tmp_dir.rglob("*") if p.is_file() and not p.is_symlink()]
    for p in files:
        state.own(p)
    S.safe_delete(files, state, log=lambda *_: None)
    for d in sorted((p for p in tmp_dir.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)) + [tmp_dir]:
        try:
            d.rmdir()                                            # chỉ xoá thư mục RỖNG
        except OSError:
            pass


def totalseg_masks(name, hu, sp, params, state, work, run_ts, log=print):
    """Mask cơ quan TotalSegmentator trên lưới CT gốc. Chạy trên bản HU có affine đúng (header CT-RATE sai spacing);
    tệp tạm trong work/tmp bị xoá ngay; kết quả giữ ở work/totalseg/<volume>/ (có _done.json) để chạy lại không phải tính lại.

    Windows: nnU-Net đôi khi báo lỗi khi xoá thư mục tạm còn bị tiến trình con giữ (WinError 32) dù mask đã ghi xong:
    nếu mọi mask đọc được thì dùng và ghi cảnh báo; nếu không thì chạy lại một lần với 1 luồng (-nr 1 -ns 1)."""
    import nibabel as nib
    stem = name.removesuffix(".nii.gz")
    out = work / "totalseg" / stem
    done = out / "_done.json"
    names = ts_organs(params)
    warn = None
    if not done.exists() and _ts_outputs_ok(out, names):          # kết quả từ phiên bản trước khi có _done.json
        state.own(done)
        state.own(done.with_name(done.name + ".tmp"))
        S.atomic_write_json(done, {"organs": names, "warning": "nhận kết quả có sẵn (trước khi có _done.json)"})
    if not done.exists():
        inp = work / "tmp" / f"{stem}_hu.nii.gz"
        tmp_dir = work / "tmp" / f"ts_{stem}"
        state.own(inp)
        state.own(inp.with_name(inp.name + ".tmp"))
        S.atomic_write_nifti(inp, nib.Nifti1Image(hu, G.oriented_affine(sp)))
        try:
            for n in names:
                state.own(out / f"{n}.nii.gz")
            cmd = ts_command(params, inp, out, names)
            try:
                run_ts(cmd, tmp_dir)
            except RuntimeError as e:
                if _ts_outputs_ok(out, names):
                    warn = f"TotalSegmentator báo lỗi nhưng đủ mask: {str(e)[-200:]}"
                    log(f"  cảnh báo: {warn}")
                else:
                    log("  TotalSegmentator lỗi, chạy lại với 1 luồng")
                    run_ts(cmd + ["-nr", "1", "-ns", "1"], tmp_dir)
            if not _ts_outputs_ok(out, names):
                raise RuntimeError("TotalSegmentator không ghi đủ mask đọc được")
            state.own(done)
            state.own(done.with_name(done.name + ".tmp"))
            S.atomic_write_json(done, {"organs": names, "warning": warn})
        finally:
            S.safe_delete([inp], state, log=lambda *_: None)
            _clean_tmp_tree(tmp_dir, state)
    organs = load_organs(work / "totalseg", name, names)
    for n, m in organs.items():
        if m.shape != hu.shape:
            raise ValueError(f"TotalSegmentator {n}: lưới {m.shape} khác CT {hu.shape}")
    return organs


TS_SOURCES = ("totalseg", "ts_envelope")


def process(name, job, srcs, ptx_ids, cfg, params, state, metadata_row, out_dir, lung_sources, run_ts=None, png=False):
    import copy
    import nibabel as nib
    from drr_pipeline.masks import report as R
    ct = next(s for s in srcs if s["kind"] == "ct")["path"]
    row = metadata_row(name)
    sp = G.spacing_from_metadata(row)
    hu = G.raw_to_hu(np.asarray(nib.load(str(ct)).dataobj), row)
    ref = None
    if ptx_ids:
        mpath = next(s for s in srcs if s["kind"] == "mask")["path"]
        masks = np.asarray(nib.load(str(mpath)).dataobj)
        ref = G.sign_labelmap(masks, ptx_ids, hu.shape)
        del masks
    organs = None
    t0 = time.time()
    hu_excl = bool(params.get("totalseg", {}).get("exclude_in_hu", False))
    if hu_excl or any(s in TS_SOURCES for s in lung_sources):
        organs = totalseg_masks(name, hu, sp, params, state, out_dir.parent, run_ts or run_totalseg_cli)
    t_ts = time.time() - t0
    aff = G.oriented_affine(sp)
    rec = {"volume_name": name, "split": job.get("split"), "has_rex_2g": bool(ptx_ids), "rex_finding_ids": ptx_ids,
           "shape": list(hu.shape), "spacing_mm": list(sp), "totalseg_seconds": round(t_ts, 1),
           "seconds": {}, "metrics": {}, "stage_coverage": {}, "diagnostics": {}}
    sides = {"right": params["output"]["right"], "left": params["output"]["left"]}
    all_stages = {}
    for src in lung_sources:
        p = copy.deepcopy(params)
        p["lung"]["source"] = src
        use_organs = src in TS_SOURCES or hu_excl
        if not use_organs:
            p["exclude_organs"] = []                       # nhánh hu thuần numpy: không dùng cơ quan TotalSegmentator
        t1 = time.time()
        st = {}
        lab, diag = P.segment(hu, sp, p, organs if use_organs else None, stages=st)
        rec["seconds"][src] = round(time.time() - t1, 1)
        rec["metrics"][src] = V.compare(lab, ref, sp, sides=sides)
        rec["diagnostics"][src] = diag
        if ref is not None:
            rec["stage_coverage"][src] = R.stage_coverage(st, ref, p["candidate"]["air_hu"])
        if png:
            all_stages[src] = st
        del st
        lab_path = out_dir / src / "labels" / name
        state.own(lab_path)
        state.own(lab_path.with_name(lab_path.name + ".tmp"))
        S.atomic_write_nifti(lab_path, nib.Nifti1Image(lab, aff))
    if png:
        png_path = out_dir.parent / "diag" / (name.removesuffix(".nii.gz") + ".png")
        state.own(png_path)
        state.own(png_path.with_name(png_path.stem + ".tmp.png"))
        R.overlay_png(png_path, all_stages, ref)
    met_path = out_dir / "metrics" / (name.removesuffix(".nii.gz") + ".json")
    state.own(met_path)
    state.own(met_path.with_name(met_path.name + ".tmp"))
    S.atomic_write_json(met_path, rec)
    return rec


def make_metadata_reader(rex_root):
    import csv
    cache = {}

    def get(name):
        if not cache:
            files = sorted((Path(rex_root) / "raw/ct-rate/dataset/metadata").glob("*.csv"))
            if not files:
                raise SystemExit(f"Thiếu metadata CT-RATE ở {rex_root}/raw/ct-rate/dataset/metadata (chạy fetch_ctrate_metadata.py)")
            for f in files:
                with open(f, encoding="utf8", newline="") as h:
                    for r in csv.DictReader(h):
                        cache[r.get("VolumeName")] = r
        if name not in cache:
            raise ValueError(f"không có metadata cho {name}")
        return cache[name]
    return get


def cleanup_case(srcs, state, keep_raw, dry_run):
    if keep_raw:
        return
    paths = []
    for s in srcs:
        if s["download"]:
            paths.append(s["path"])
            paths += S.hf_sidecars(s["local_dir"], s["entry"]["path"])
    S.safe_delete(paths, state, dry_run=dry_run)


def main(argv=None, download=None, run_ts=None):
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storage", type=Path, default=S.DEFAULT_STORAGE)
    ap.add_argument("--config", type=Path, default=P.DEFAULT_CONFIG)
    ap.add_argument("--cases", nargs="+", default=[], help="thêm volume (có trong kế hoạch tải)")
    ap.add_argument("--cases-file", type=Path, help="tệp mỗi dòng một volume")
    ap.add_argument("--extra-plan", type=Path, help="kế hoạch tải bổ sung (ví dụ ca đối chứng từ select_ptx_controls.py): mọi ca trong đó được chạy thêm")
    ap.add_argument("--only-extra", action="store_true", help="bỏ các ca ReX 2g, chỉ chạy --cases/--cases-file")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--redo", action="store_true", help="tính lại cả ca đã xong")
    ap.add_argument("--cleanup", action="store_true", help="chỉ xoá CT/mask tải dở do pipeline tạo (theo state.json)")
    ap.add_argument("--lung-sources", nargs="+", choices=["hu", "totalseg", "ts_envelope"],
                    help="nguồn mask phổi, tính cùng lúc trong một ca để so sánh (mặc định: lung.source trong cấu hình); "
                         "ts_envelope = phổi TotalSegmentator làm vỏ bao, phổi để trừ theo kết cấu (thử nghiệm)")
    ap.add_argument("--png", action="store_true", help="ghi ảnh chồng lớp mỗi ca vào work_dir/diag/ (ngoài git, không chia sẻ)")
    ap.add_argument("--keep-raw", action="store_true",
                    help="giữ CT/mask đã tải (vẫn là file pipeline sở hữu trong work_dir; dọn bằng --cleanup), ví dụ để chạy diag_ptx_case.py")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    cfg = S.load_storage(a.storage)
    if a.keep_raw:
        cfg["keep_raw"] = True
    params = P.load_config(a.config)
    lung_sources = a.lung_sources or [params["lung"]["source"]]
    need_ts = bool(params.get("totalseg", {}).get("exclude_in_hu")) or any(s in TS_SOURCES for s in lung_sources)
    cfg_sha = P.config_sha(params, lung_sources)
    rex_root, work = cfg["rex_root"], cfg["work_dir"]
    min_free = int(cfg["min_free_gb"] * 1e9)
    print(f"rex_root (chỉ đọc): {rex_root}\nwork_dir: {work}\nđĩa trống: {S.free_bytes(work) / 1e9:.1f} GB, chừa {cfg['min_free_gb']} GB")
    if not a.dry_run:
        work.mkdir(parents=True, exist_ok=True)
    state = S.RunState(work)

    if a.cleanup:
        raw = [p for p in state.owned_paths() if S.inside(p, work / "raw")]
        r = S.safe_delete(raw, state, dry_run=a.dry_run)
        print(f"{'[dry-run] ' if a.dry_run else ''}xoá {len(r['deleted'])} file ({r['bytes'] / 1e9:.2f} GB), "
              f"từ chối {len(r['refused'])}, đã mất {len(r['missing'])}")
        return 0

    plan_path = rex_root / "manifests/rex_download_plan.json"
    if not plan_path.exists():
        raise SystemExit(f"Thiếu {plan_path}: chạy download_rex.py --stage metadata, plan_rex_masks.py, download_rex.py --stage plan")
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    sources = json.loads((ROOT / "configs/rex_sources.json").read_text(encoding="utf8"))
    if plan["sources"] != sources:
        raise SystemExit("rex_download_plan.json khác revision trong configs/rex_sources.json")
    extra_names = []
    if a.extra_plan:
        xp = json.loads(a.extra_plan.read_text(encoding="utf-8-sig"))
        if xp["sources"] != sources:
            raise SystemExit(f"{a.extra_plan}: revision khác configs/rex_sources.json")
        have = {j["volume_name"] for j in plan["jobs"]}
        for j in xp["jobs"]:
            if j.get("ct") is None:
                raise SystemExit(f"{a.extra_plan}: {j['volume_name']} thiếu CT")
            if j["volume_name"] not in have:
                plan["jobs"].append(j)
            extra_names.append(j["volume_name"])
    extra = list(a.cases) + ([l.strip() for l in a.cases_file.read_text(encoding="utf8").splitlines() if l.strip()]
                             if a.cases_file else []) + extra_names
    cases = select_cases(plan, SIGN, extra)
    if a.only_extra:
        keep = {e if e.endswith(".nii.gz") else e + ".nii.gz" for e in extra}
        cases = [c for c in cases if c[0] in keep]
    todo = [(n, j) for n, j in cases
            if a.redo or state.case(n).get("status") != "done" or state.case(n).get("config_sha") != cfg_sha]
    todo = todo[:a.limit]
    print(f"ca chọn: {len(cases)} ({sum(any(c['sign'] == SIGN for c in j['channels']) for _, j in cases)} có ReX 2g); "
          f"còn làm: {len(todo)} (cấu hình {cfg_sha})")

    metadata_row = make_metadata_reader(rex_root)
    out_dir = work / "out"
    n_ok = n_bad = 0
    for i, (name, job) in enumerate(todo, 1):
        srcs, ptx_ids = sources_for(name, job, SIGN, rex_root, work)
        need = sum(s["entry"]["size"] for s in srcs if s["download"])
        if need_ts:         # bản HU tạm cho TotalSegmentator, cỡ ~ CT nén
            need += next(s for s in srcs if s["kind"] == "ct")["entry"]["size"]
        need_safe = int(need * cfg["download_safety_factor"])
        tag = f"[{i}/{len(todo)}] {name}"
        try:
            free = S.require_free(work, need_safe, min_free)
        except S.DiskSpaceError as e:
            print(f"{tag}: DỪNG: {e}")
            return 3
        print(f"{tag}: tải {need / 1e6:.0f} MB ({sum(s['download'] for s in srcs)} file), dùng sẵn "
              f"{sum(not s['download'] for s in srcs)} file, trống {free / 1e9:.1f} GB, kênh 2g {ptx_ids}")
        if a.dry_run:
            continue
        try:
            if any(s["download"] for s in srcs):
                if download is None:
                    from huggingface_hub import hf_hub_download as download
                for s in srcs:
                    if s["download"]:
                        fetch(s, sources, state, download)
            rec = process(name, job, srcs, ptx_ids, cfg, params, state, metadata_row, out_dir, lung_sources, run_ts, a.png)
            state.set_case(name, status="done", config_sha=cfg_sha, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                           metrics=rec["metrics"], stage_coverage=rec["stage_coverage"])
            if need_ts:
                print(f"  TotalSegmentator {rec['totalseg_seconds']} s")
            for src, m in rec["metrics"].items():
                cov = rec["stage_coverage"].get(src)
                print(f"  [{src}] {rec['seconds'][src]} s: dự đoán {m['pred_ml']} mL (P {m['pred_right_ml']}, T {m['pred_left_ml']})"
                      + (f", ReX {m['ref_ml']} mL, Dice {m['dice']}, nhạy {m['sensitivity']}, PPV {m['ppv']}" if ptx_ids else "")
                      + (f"\n      % ReX còn: lồng sườn {cov['cavity']}, khí LN {cov['thoracic_air']}, HU {cov['hu_below_air']}, "
                         f"không-phổi {cov['not_lung']}, ứng viên {cov['candidate']}, cuối {cov['ptx']}" if cov else ""))
            n_ok += 1
        except Exception as e:                                   # ca lỗi: ghi lại, dọn file tải, sang ca sau
            state.set_case(name, status="failed", config_sha=cfg_sha, error=f"{type(e).__name__}: {e}"[:500])
            print(f"  LỖI: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
            n_bad += 1
        finally:
            cleanup_case(srcs, state, cfg["keep_raw"], dry_run=False)
    print(("dry-run: không tải, không ghi, không xoá." if a.dry_run else f"kết thúc: {n_ok} xong, {n_bad} lỗi; state {state.path}"))
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
