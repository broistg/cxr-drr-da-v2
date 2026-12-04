"""Chạy P1-LMMD (M1 / M5 / M5c / B1, docs/specs/P1-LMMD-m5-v2.md) trên Modal GPU, với checkpoint tiếp tục và kết quả lưu trong Modal Volume.

Không chép logic huấn luyện: mỗi run gọi đúng `scripts/train_cls.py` với cờ do `scripts/make_lmmd_suite.py` sinh, nên chạy trên Modal hay
máy lab cho cùng tên run, cùng đầu ra, cùng bảng `scripts/summarize_lmmd.py`. Hướng dẫn đầy đủ: docs/MODAL.md.

    modal run cloud/modal_lmmd.py::pull_drr --signs consolidation                    # HF -> Volume (cần secret 'huggingface')
    modal run cloud/modal_lmmd.py::upload --sign consolidation --arm-tag Rm --confirm-dua   # fold nguồn + VinDr-PCXR -> Volume
    modal run cloud/modal_lmmd.py::check --sign consolidation --arm-tag Rm           # kiểm đủ dữ liệu, mã băm fold
    modal run cloud/modal_lmmd.py::smoke --sign consolidation --arm-tag Rm           # 1 run M5 ngắn (~10 phút) trước khi chạy thật
    modal run --detach cloud/modal_lmmd.py::suite --sign consolidation --arm-tag Rm --only M5,M5c,M1
    modal run cloud/modal_lmmd.py::summary --sign consolidation                      # bảng tổng hợp -> outputs/p1_lmmd/_summary_*.md
    modal volume get cxr-drr-outputs p1_lmmd outputs/                                # tải checkpoint + metrics về máy

Volume `cxr-drr-data` gắn ở /repo/data (cùng bố cục data/ của repo), `cxr-drr-outputs` gắn ở /repo/outputs. Mỗi run ghi
outputs/p1_lmmd[_<nhánh>]/<run>/{resume.pt mỗi epoch, best.pt, last.pt, metrics.json, predictions_test.csv, predictions_test_last.csv}; Volume được commit định kỳ, nên khi
container bị ngắt/hết giờ, Modal chạy lại (retries) và train_cls.py tiếp từ resume.pt. Gọi lại `suite` với cùng tham số: run đã xong bỏ qua.
Biến môi trường (đặt trước `modal run`): LMMD_GPU (mặc định L4), LMMD_MAX_PAR (số GPU song song, mặc định 8), LMMD_HF_REPO.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
APP_NAME = "cxr-drr-lmmd"
DATA_VOL, OUT_VOL = "cxr-drr-data", "cxr-drr-outputs"
HF_REPO = os.environ.get("LMMD_HF_REPO", "cxr-drr-capstone/drr-cache")
GPU = os.environ.get("LMMD_GPU", "L4")
MAX_PAR = int(os.environ.get("LMMD_MAX_PAR", "8"))
HF_SECRET = "huggingface"                     # modal secret create huggingface HF_TOKEN=<token đọc được repo private>
COMMIT_EVERY_S = 120

_IGNORE = ["**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision")       # wheel Linux mặc định của PyPI đã kèm CUDA
    .pip_install("numpy", "scipy", "pyyaml", "pillow", "nibabel", "matplotlib", "huggingface_hub>=1,<2", "hf_xet")
    .env({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/repo/src"})
    .add_local_dir(REPO / "src", "/repo/src", ignore=_IGNORE)
    .add_local_dir(REPO / "scripts", "/repo/scripts", ignore=_IGNORE)
    .add_local_dir(REPO / "configs", "/repo/configs", ignore=_IGNORE)
)
data_vol = modal.Volume.from_name(DATA_VOL, create_if_missing=True)
out_vol = modal.Volume.from_name(OUT_VOL, create_if_missing=True)
VOLS = {"/repo/data": data_vol, "/repo/outputs": out_vol}
app = modal.App(APP_NAME, image=image)


# ---------------------------------------------------------------- tiện ích (chạy trong container)
def _stream(cmd, log_path: Path | None = None) -> tuple[int, str]:
    """Chạy lệnh trong /repo, in từng dòng, ghi log; trả (mã thoát, toàn bộ văn bản)."""
    lines = []
    f = open(log_path, "a", encoding="utf8") if log_path else None
    try:
        p = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8",
                             errors="replace", bufsize=1)
        for line in p.stdout:
            lines.append(line)
            sys.stdout.write(line)
            if f:
                f.write(line); f.flush()
        p.wait()
    finally:
        if f:
            f.close()
    return p.returncode, "".join(lines)


class _PeriodicCommit:
    """Commit Volume đầu ra mỗi COMMIT_EVERY_S giây trong lúc huấn luyện (resume.pt ghi nguyên tử nên bản commit luôn đọc được)."""

    def __init__(self, vol, every: int = COMMIT_EVERY_S):
        self.vol, self.every, self.stop = vol, every, threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.stop.wait(self.every):
            try:
                self.vol.commit()
            except Exception as e:  # noqa: BLE001 - commit lỗi không được làm hỏng run
                print("[modal] commit lỗi (thử lại sau):", e)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.th.join(timeout=5)
        self.vol.commit()


def _flag(flags, name):
    return flags[flags.index(name) + 1] if name in flags else None


# ---------------------------------------------------------------- hàm từ xa
@app.function(volumes=VOLS, secrets=[modal.Secret.from_name(HF_SECRET)], cpu=4, memory=8192, timeout=6 * 3600)
def pull_drr_remote(signs: list[str], revision: str | None = None, force: bool = False) -> str:
    """scripts/sync_drr_hf.py pull vào /repo/data/processed/drr (kiểm mã băm cấu hình + sha256 từng tệp)."""
    cmd = [sys.executable, "scripts/sync_drr_hf.py", "pull", "--repo", HF_REPO, "--drr-root", "/repo/data/processed/drr"]
    cmd += ["--signs", *signs] if signs else []
    cmd += ["--revision", revision] if revision else []
    cmd += ["--force"] if force else []
    with _PeriodicCommit(data_vol, 300):
        rc, text = _stream(cmd)
    if rc:
        raise RuntimeError(f"sync_drr_hf.py pull thoát mã {rc}")
    counts = {}
    for p in Path("/repo/data/processed/drr").glob("*/cache/*/*"):
        counts["/".join(p.relative_to("/repo/data/processed/drr").parts)] = sum(1 for _ in p.glob("*.npz"))
    return text[-3000:] + "\nsố tệp cache theo <dấu hiệu>/cache/<profile>/<view>: " + repr(counts)


@app.function(volumes=VOLS, cpu=2, memory=4096, timeout=1800)
def check_remote(sign: str, arm_tag: str, profile: str = "moderate", view: str = "ap") -> dict:
    """Kiểm dữ liệu đầu vào của suite trên Volume: fold nguồn (mã băm), cache DRR mọi ca, VinDr-PCXR (manifest, PNG, crossfit, nhãn hộp)."""
    import csv
    import hashlib
    import json

    import yaml
    data_vol.reload()
    root = Path("/repo")
    known = json.loads((root / "configs/split_checksums.json").read_text(encoding="utf8"))
    rep, problems = {}, []

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    for rel in (f"data/processed/source_splits/{sign}_{arm_tag}.yaml", "data/processed/vindr_pcxr/crossfit.csv"):
        p = root / rel
        if not p.exists():
            problems.append(f"THIẾU {rel}")
        elif rel in known and sha(p) != known[rel]:
            problems.append(f"LỆCH mã băm {rel} (configs/split_checksums.json): không chạy thí nghiệm chính")
        rep[rel] = "có" if p.exists() else "thiếu"
    sp = root / f"data/processed/source_splits/{sign}_{arm_tag}.yaml"
    if sp.exists():
        cfg = yaml.safe_load(sp.read_text(encoding="utf8"))
        cases = [c for v in cfg["folds"].values() for c in v]
        cdir = root / f"data/processed/drr/{sign}/cache/{profile}/{view}"
        have = {p.stem for p in cdir.glob("*.npz")} if cdir.exists() else set()
        miss = [c for c in cases if c not in have]
        rep["source_cases"] = len(cases)
        rep["drr_cache_present"] = len(cases) - len(miss)
        rep["roles"] = {r: sum(v == r for v in (cfg.get("roles") or {}).values()) for r in ("positive", "negative")}
        if miss:
            problems.append(f"{len(miss)}/{len(cases)} ca thiếu cache DRR trong {cdir} (ví dụ {miss[:3]})")
    vd = root / "data/processed/vindr_pcxr"
    if (vd / "manifest.csv").exists():
        with open(vd / "manifest.csv", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        miss_png = [r["image_id"] for r in rows if not (vd / r["split"] / f"{r['image_id']}.png").exists()]
        rep["vindr_rows"], rep["vindr_png_missing"] = len(rows), len(miss_png)
        if miss_png:
            problems.append(f"{len(miss_png)} ảnh PNG VinDr-PCXR thiếu")
    else:
        problems.append("THIẾU data/processed/vindr_pcxr/manifest.csv")
    for n in ("annotations_train.csv", "annotations_test.csv"):
        if not (root / "data/raw/vindr-pcxr" / n).exists():
            problems.append(f"THIẾU data/raw/vindr-pcxr/{n}")
    rep["problems"] = problems
    return rep


@app.function(gpu=GPU, volumes=VOLS, cpu=8, memory=24576, timeout=8 * 3600,
              retries=modal.Retries(max_retries=3, initial_delay=30.0, backoff_coefficient=1.0), max_containers=MAX_PAR)
def train_remote(job: dict) -> dict:
    """Một run train_cls.py. --skip-if-done: run đã có metrics.json thì bỏ qua; có resume.pt thì chạy tiếp. Lỗi -> raise để Modal thử lại."""
    data_vol.reload()
    out_vol.reload()
    flags = list(job["flags"])
    os.environ.update(job.get("git_env") or {})        # commit/dirty của máy phát lệnh -> provenance.json (container không có .git)
    log_dir = Path("/repo/outputs/_modal_logs"); log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{job['suite']}__{job['variant']}__s{job['seed']}.log"
    cmd = [sys.executable, "scripts/train_cls.py", *flags, "--skip-if-done"]
    print("[modal]", " ".join(cmd))
    t0 = time.time()
    with _PeriodicCommit(out_vol):
        rc, text = _stream(cmd, log)
    run = next((ln.split("=", 1)[1].strip() for ln in text.splitlines() if ln.startswith("RUN_NAME=")), None)
    if rc != 0:
        raise RuntimeError(f"{job['variant']} seed {job['seed']}: train_cls.py thoát mã {rc}\n" + text[-2500:])
    sel = next((ln for ln in text.splitlines() if ln.startswith("SELECTED")), "")
    return {"variant": job["variant"], "seed": job["seed"], "run": run, "sec": round(time.time() - t0),
            "skipped": "already done, skipping" in text, "selected": sel}


@app.function(volumes=VOLS, cpu=4, memory=8192, timeout=3600)
def summary_remote(sign: str, pairing: str, runs_dir: str) -> str:
    out_vol.reload()
    rc, text = _stream([sys.executable, "scripts/summarize_lmmd.py", "--runs-dir", runs_dir, "--sign", sign, "--pairing", pairing])
    out_vol.commit()
    if rc:
        raise RuntimeError(text[-3000:])
    return text


# ---------------------------------------------------------------- điểm vào cục bộ
def _out_dir(arm_tag: str) -> str:
    sys.path.insert(0, str(REPO / "scripts"))
    from make_lmmd_suite import default_out_dir
    return default_out_dir(arm_tag)


def _git_env() -> dict:
    """Commit, nhánh, cây làm việc có sửa không (và mã băm của `git status --porcelain`) tại thời điểm phát lệnh."""
    import hashlib

    def g(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    try:
        st = g("status", "--porcelain")
        return {"CXR_GIT_SHA": g("rev-parse", "HEAD"), "CXR_GIT_BRANCH": g("rev-parse", "--abbrev-ref", "HEAD"),
                "CXR_GIT_DIRTY": "1" if st else "0", "CXR_GIT_STATUS_SHA256": hashlib.sha256(st.encode()).hexdigest()}
    except Exception:  # noqa: BLE001
        return {}


def _jobs(sign, arm_tag, pairing, only, null_m5, seeds, extra=None, out_dir=None):
    """Dùng đúng make_lmmd_suite.build_suite + suite.expand (như run_suite.py), rồi ghi bản suite vào configs/experiments/."""
    import yaml
    git_env = _git_env()
    sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
    from drr_pipeline import suite as S
    from make_lmmd_suite import build_suite
    s = build_suite(sign, arm_tag, pairing, seeds=seeds, null_m5=null_m5, only=only, out_dir=out_dir)
    # Tệp của RIÊNG lần phát lệnh này (có thể chỉ một phần suite khi chạy từng bước): KHÔNG ghi đè configs/experiments/<tên>.yaml, là suite đầy đủ
    # do make_lmmd_suite.py sinh và được đóng băng/niêm phong (seal_evidence.py --suite).
    p = REPO / "configs/experiments" / f"_modal_{s['name']}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(s, allow_unicode=True, sort_keys=False), encoding="utf8")
    jobs = S.expand(S.load_suite(p))
    for j in jobs:
        j["flags"] += list(extra or [])
        j["suite"] = s["name"]
        j["git_env"] = git_env
    return s, jobs


def _csv(x: str):
    return [t.strip() for t in x.split(",") if t.strip()] if x else None


@app.local_entrypoint()
def pull_drr(signs: str = "consolidation", revision: str = "", force: bool = False):
    print(pull_drr_remote.remote(_csv(signs) or [], revision or None, force))


@app.local_entrypoint()
def upload(sign: str = "consolidation", arm_tag: str = "Rm", local_data: str = "", confirm_dua: bool = False, skip_png: bool = False):
    """Đẩy fold nguồn, crossfit, manifest + PNG VinDr-PCXR, nhãn hộp VinDr lên Volume cxr-drr-data (đường dẫn giữ nguyên dưới data/)."""
    if not confirm_dua:
        sys.exit("VinDr-PCXR là dữ liệu PhysioNet restricted (DUA cá nhân). docs/ACCESS_VINDR_PCXR.md mục 4 của nhóm KHÔNG cho chép lên "
                 "dịch vụ đám mây khi chưa có xác nhận. Chỉ chạy lại với --confirm-dua khi nhóm/PhysioNet đã đồng ý dùng Modal "
                 "(ghi vào docs/ACCESS_REGISTER.md).")
    d = Path(local_data) if local_data else REPO / "data"
    files = [f"processed/source_splits/{sign}_{arm_tag}.yaml", "processed/vindr_pcxr/crossfit.csv", "processed/vindr_pcxr/manifest.csv",
             "raw/vindr-pcxr/annotations_train.csv", "raw/vindr-pcxr/annotations_test.csv"]
    miss = [f for f in files if not (d / f).exists()]
    if miss:
        sys.exit(f"thiếu trong {d}: {miss}")
    rc = subprocess.run([sys.executable, str(REPO / "scripts/verify_splits.py"), "--root", str(d.parent),
                         "--checksums", str(REPO / "configs/split_checksums.json")]).returncode
    if rc:
        print("CẢNH BÁO: verify_splits.py báo lệch/thiếu (xem trên). `check` sẽ kiểm lại riêng các tệp suite này cần.")
    with data_vol.batch_upload(force=True) as b:
        for f in files:
            b.put_file(str(d / f), "/" + f)
        if not skip_png:
            for split in ("train_target", "target_val", "test"):
                if (d / "processed/vindr_pcxr" / split).exists():
                    b.put_directory(str(d / "processed/vindr_pcxr" / split), f"/processed/vindr_pcxr/{split}")
    print("đã đẩy lên Volume", DATA_VOL)


@app.local_entrypoint()
def check(sign: str = "consolidation", arm_tag: str = "Rm"):
    rep = check_remote.remote(sign, arm_tag)
    for k, v in rep.items():
        if k != "problems":
            print(f"{k}: {v}")
    print("VẤN ĐỀ:\n  " + "\n  ".join(rep["problems"]) if rep["problems"] else "OK: đủ dữ liệu cho suite")
    if rep["problems"]:
        sys.exit(1)


@app.local_entrypoint()
def smoke(sign: str = "consolidation", arm_tag: str = "Rm", epochs: int = 3, max_train_cases: int = 20):
    """Một run M5 ngắn (warm-up 1 epoch) trên dữ liệu thật, ghi vào outputs/modal_smoke: kiểm đường chạy, resume, ghi checkpoint. Số AUROC không dùng."""
    _, jobs = _jobs(sign, arm_tag, "paired", ["M5"], False, [0], out_dir="outputs/modal_smoke",
                    extra=["--epochs", str(epochs), "--warmup-epochs", "1", "--max-train-cases", str(max_train_cases), "--bootstrap", "100"])
    j = jobs[0]
    j["suite"] += "_smoke"
    r = train_remote.remote(j)
    print(r)


@app.local_entrypoint()
def suite(sign: str = "consolidation", arm_tag: str = "Rm", pairing: str = "paired", only: str = "M1,M5,M5c,B1",
          seeds: str = "0,1,2", null_m5: bool = False, dry_run: bool = False):
    """Chạy cả suite song song (tối đa LMMD_MAX_PAR GPU). Gọi lại cùng tham số sau sự cố: run xong bỏ qua, run dở chạy tiếp."""
    s, jobs = _jobs(sign, arm_tag, pairing, _csv(only), null_m5, [int(x) for x in _csv(seeds)])
    out_dir = s["defaults"]["out-dir"]
    print(f"suite {s['name']}: {len(jobs)} run; GPU {GPU}, tối đa {MAX_PAR} song song; đầu ra Volume {OUT_VOL}:/{out_dir.split('/', 1)[1]}")
    if dry_run:
        for j in jobs:
            print(" ", j["variant"], "seed", j["seed"], " ".join(j["flags"]))
        return
    ok, failed = [], []
    for r in train_remote.map(jobs, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            failed.append(r); print("LỖI:", str(r)[:800])
        else:
            ok.append(r); print(f"[{len(ok) + len(failed)}/{len(jobs)}] {r['variant']} s{r['seed']} {r['sec']}s {r['selected'][:110]}")
    print(f"\nXONG: {len(ok)} đạt, {len(failed)} lỗi. Gọi lại đúng lệnh này để chạy lại run lỗi (run đã xong được bỏ qua).")
    if not failed and "M1" in (_csv(only) or []):
        print(summary_remote.remote(sign, pairing, out_dir))


@app.local_entrypoint()
def summary(sign: str = "consolidation", pairing: str = "paired", arm_tag: str = "Rm"):
    out_dir = _out_dir(arm_tag)
    md = summary_remote.remote(sign, pairing, out_dir)
    print(md)
    out = REPO / out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"_summary_{sign}.md").write_text(md, encoding="utf8")
    print("đã ghi", out / f"_summary_{sign}.md")
