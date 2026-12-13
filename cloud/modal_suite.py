"""Chạy một suite YAML (configs/suites/*.yaml, ví dụ P1-M1b) trên Modal GPU.

Không chép logic huấn luyện: đọc suite bằng đúng `drr_pipeline.suite` như run_suite.py, mỗi run gọi `scripts/train_cls.py` với cùng cờ.
Volume `cxr-drr-data` gắn ở /repo/data, `cxr-drr-outputs` gắn ở /repo/outputs (đã có dữ liệu đông đặc Rm + VinDr-PCXR từ P1-LMMD).

    modal run cloud/modal_suite.py::prepare --sign consolidation_vis          # CPU: kiểm dữ liệu, dựng imgcache MỘT lần
    modal run cloud/modal_suite.py::smoke --only m1_vis_onepose_f0            # 2 epoch, ghi outputs/modal_smoke; số AUROC không dùng
    modal run cloud/modal_suite.py::suite --only m1_vis_onepose_f0 --seeds 0 --dry-run
    modal run --detach cloud/modal_suite.py::suite --only m1_vis_onepose_f0 --seeds 0
    modal volume get cxr-drr-outputs p1_m1b outputs/                          # tải kết quả về

Đợt chạy cuối (docs/RUNBOOK_FINAL_RUNS.md): --suite-file configs/suites/p1_t1_ckpt_rerun.yaml (24 run), p1_k1.yaml (15 ô, scripts/train_k1.py),
p1_r1.yaml (16 run, scripts/train_real_src.py). K1/R1 cần thêm trên Volume: data/processed/nih_peds/{manifest.csv,x256.npz}, data/processed/nih_r1/{manifest.csv,x256.npz}.

Run bị ngắt chạy tiếp từ <run>/resume.pt (Modal tự thử lại, hoặc gọi lại đúng lệnh). Run đã có metrics.json được bỏ qua.
Biến môi trường: SUITE_GPU (mặc định L4), SUITE_MAX_PAR (số GPU song song, mặc định 4).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
GPU = os.environ.get("SUITE_GPU", "L4")
MAX_PAR = int(os.environ.get("SUITE_MAX_PAR", "4"))
DEFAULT_SUITE = "configs/suites/p1_m1b_consolidation.yaml"

_IGNORE = ["**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision")
    .pip_install("numpy", "scipy", "pyyaml", "pillow", "nibabel", "matplotlib")
    .env({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/repo/src"})
    .add_local_dir(REPO / "src", "/repo/src", ignore=_IGNORE)
    .add_local_dir(REPO / "scripts", "/repo/scripts", ignore=_IGNORE)
    .add_local_dir(REPO / "configs", "/repo/configs", ignore=_IGNORE)
)
data_vol = modal.Volume.from_name("cxr-drr-data", create_if_missing=True)
out_vol = modal.Volume.from_name("cxr-drr-outputs", create_if_missing=True)
VOLS = {"/repo/data": data_vol, "/repo/outputs": out_vol}
app = modal.App("cxr-drr-suite", image=image)


@app.function(volumes=VOLS, cpu=4, memory=16384, timeout=3 * 3600)
def prepare_remote(sign: str, splits: str, drr_out: str, profile: str, view: str, dense_hu: float | None = None) -> str:
    """Kiểm đủ dữ liệu rồi dựng imgcache của dấu hiệu, để các container GPU không phải dựng lại (và không ghi đè nhau)."""
    from drr_pipeline import seg_data, signs, train_data as T
    os.chdir("/repo")
    data_vol.reload()
    need = [splits, "data/processed/vindr_pcxr/crossfit.csv", "data/processed/vindr_pcxr/manifest.csv",
            "data/raw/vindr-pcxr/annotations_train.csv", "data/raw/vindr-pcxr/annotations_test.csv"]
    miss = [p for p in need if not Path(p).exists()]
    assert not miss, f"thiếu trên Volume: {miss}"
    folds = T.load_splits(Path(splits))
    cases = [c for v in folds.values() for c in v]
    cdir = Path(drr_out) / "cache" / profile / view
    miss = [c for c in cases if not (cdir / f"{c}.npz").exists()]
    assert not miss, f"{len(miss)}/{len(cases)} ca thiếu cache DRR, ví dụ {miss[:3]}"
    t0 = time.time()
    src = seg_data.make_source(Path(drr_out), profile, [view], cases, case_roles=T.load_roles(Path(splits)), dense_hu=dense_hu,
                               **T.sign_source_kwargs(signs.load_sign(sign)))
    data_vol.commit()
    return f"{sign}: {len(cases)} ca, {len(src)} ảnh, {int(src.labels().sum())} dương, bỏ {src.dropped} tư thế dương; {time.time() - t0:.0f}s"


def _warm(flags: list[str], root: Path = Path("/repo"), threads: int = 64) -> str:
    """Đọc song song ảnh VinDr và imgcache của run vào đĩa đệm của container. Đọc tuần tự từng tệp nhỏ từ Volume mất ~30 phút/run (đo 2026-12-08)."""
    from concurrent.futures import ThreadPoolExecutor

    from drr_pipeline import seg_data, signs, train_data as T

    def flag(name):
        return flags[flags.index(name) + 1]

    files = []
    if "--drr-out" in flags:                                              # train_cls/train_seg: imgcache DRR; K1/R1 không dùng DRR
        kw = T.sign_source_kwargs(signs.load_sign(flag("--sign")))
        dense = float(flag("--dense-hu")) if "--dense-hu" in flags else None   # T5 S-dense: imgcache có thẻ riêng
        tag = seg_data.config_tag(kw["weights"][0], kw["normal_w"], kw["T1"], kw["thresholds"][0], dense)
        files = list((root / flag("--drr-out") / "imgcache" / flag("--profile") / flag("--views") / tag).glob("*.npz"))
    if "--nih-target" not in flags:                                       # P1-M5A: đích NIH, không đọc VinDr
        files += list((root / "data/processed/vindr_pcxr").glob("*/*.png"))
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        size = sum(ex.map(lambda p: len(p.read_bytes()), files))
    return f"[modal] đọc trước {len(files)} tệp ({size / 1e9:.1f} GB) trong {time.time() - t0:.0f}s"


@app.function(gpu=GPU, volumes=VOLS, cpu=4, memory=16384, timeout=8 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=30.0, backoff_coefficient=1.0), max_containers=MAX_PAR)
def train_remote(job: dict) -> dict:
    data_vol.reload()
    out_vol.reload()
    cmd = [sys.executable, job.get("script", "scripts/train_cls.py"), *job["flags"]]
    print("[modal]", " ".join(cmd), flush=True)
    print(_warm(job["flags"]), flush=True)
    log = Path("/repo/outputs/_modal_logs") / f"{job['suite']}__{job['variant']}__s{job['seed']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0, lines, stop = time.time(), [], threading.Event()

    def commit_loop():                      # đưa resume.pt lên Volume định kỳ, để container bị ngắt thì lần thử lại chạy tiếp
        while not stop.wait(120):
            try:
                out_vol.commit()
            except Exception as e:  # noqa: BLE001 - commit lỗi không được làm hỏng run
                print("[modal] commit lỗi (thử lại sau):", e)

    committer = threading.Thread(target=commit_loop, daemon=True)
    committer.start()
    with open(log, "a", encoding="utf8") as f:
        p = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
        for line in p.stdout:
            lines.append(line)
            sys.stdout.write(line)
            f.write(line)
        p.wait()
    stop.set()
    committer.join(timeout=60)
    text = "".join(lines)
    if p.returncode:
        out_vol.commit()
        raise RuntimeError(f"{job['variant']} seed {job['seed']}: thoát mã {p.returncode}\n{text[-2500:]}")
    run = next(ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("RUN_NAME="))
    skipped = "already done, skipping" in text
    if not skipped:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        info = {**job["git"], "gpu": gpu, "flags": job["flags"], "modal_task_id": os.environ.get("MODAL_TASK_ID")}
        (Path("/repo") / job["out_dir"] / run / "run_info.json").write_text(json.dumps(info, indent=1), encoding="utf8")
    out_vol.commit()
    return {"variant": job["variant"], "seed": job["seed"], "sec": round(time.time() - t0), "skipped": skipped,
            "selected": next((ln.strip() for ln in lines if ln.startswith("SELECTED")), "")}


def _git() -> dict:
    def g(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    return {"git_sha": g("rev-parse", "HEAD"), "git_dirty": bool(g("status", "--porcelain", "--", "src", "scripts", "configs/suites", "configs/signs", "cloud"))}


def _jobs(suite_file: str, only: str, seeds: str) -> list[dict]:
    sys.path.insert(0, str(REPO / "src"))
    from drr_pipeline import suite as S
    suite_cfg = S.load_suite(REPO / suite_file)
    names = [x.strip() for x in only.split(",") if x.strip()]
    unknown = set(names) - {v["name"] for v in suite_cfg["variants"]}
    if unknown:
        sys.exit(f"không có biến thể này trong suite: {sorted(unknown)}")
    jobs = S.filter_seeds(S.expand(suite_cfg, names or None), [int(x) for x in seeds.split(",") if x.strip()])
    git = _git()
    for j in jobs:
        j.update(suite=suite_cfg["name"], script=suite_cfg.get("train-script") or "scripts/train_cls.py", git=git, out_dir=j["flags"][j["flags"].index("--out-dir") + 1])
    return jobs


@app.local_entrypoint()
def prepare(sign: str = "consolidation_vis", splits: str = "data/processed/source_splits/consolidation_Rm.yaml",
            drr_out: str = "data/processed/drr/consolidation", profile: str = "moderate", view: str = "ap",
            dense_hu: float = None):
    print(prepare_remote.remote(sign, splits, drr_out, profile, view, dense_hu))


# cờ chạy thử theo script (cờ sau ghi đè cờ trước); số AUROC của chạy thử không dùng
SMOKE_FLAGS = {"scripts/train_k1.py": lambda e: ["--steps", "20", "--ks", "20"],
               "scripts/train_real_src.py": lambda e: ["--epochs", str(e), "--max-train", "2000", "--bootstrap", "100"]}


@app.local_entrypoint()
def smoke(only: str = "m1_vis_onepose_f0", suite_file: str = DEFAULT_SUITE, epochs: int = 2):
    j = _jobs(suite_file, only, "0")[0]
    j["suite"] += "_smoke"
    j["out_dir"] = "outputs/modal_smoke"
    if "a1" in j["flags"]:                  # LMMD chỉ bật sau khởi động: rút ngắn để chạy thử có đi qua LMMD thật
        epochs = max(epochs, 3)
        j["flags"] += ["--warmup-epochs", "1"]
    extra = SMOKE_FLAGS.get(j["script"], lambda e: ["--epochs", str(e), "--bootstrap", "100"])(epochs)
    j["flags"] += ["--out-dir", j["out_dir"], *extra]
    print(train_remote.remote(j))


@app.local_entrypoint()
def suite(only: str = "", seeds: str = "", suite_file: str = DEFAULT_SUITE, dry_run: bool = False, runs: str = ""):
    """`--runs null_s_f0:0,null_s_f0:2,...` chạy đúng các cặp biến thể:seed này (thay cho --only/--seeds, tránh chạy lại run đã có)."""
    jobs = _jobs(suite_file, only, seeds)
    if runs:
        want = {(x.split(":")[0].strip(), int(x.split(":")[1])) for x in runs.split(",") if x.strip()}
        jobs = [j for j in jobs if (j["variant"], j["seed"]) in want]
        if len(jobs) != len(want):
            sys.exit(f"--runs: khớp {len(jobs)}/{len(want)} cặp")
    for j in jobs:
        j["flags"] += ["--skip-if-done"]
    if not jobs:
        sys.exit("không có run nào khớp --only/--seeds")
    print(f"{len(jobs)} run; GPU {GPU}, tối đa {MAX_PAR} song song; git {jobs[0]['git']}")
    if dry_run:
        for j in jobs:
            print(" ", j["variant"], "seed", j["seed"], " ".join(j["flags"]))
        return
    done, failed = 0, 0
    for r in train_remote.map(jobs, return_exceptions=True, order_outputs=False):
        done += 1
        if isinstance(r, Exception):
            failed += 1
            print(f"[{done}/{len(jobs)}] LỖI:", str(r)[:1500])
        else:
            print(f"[{done}/{len(jobs)}] {r['variant']} s{r['seed']} {r['sec']}s {'(đã có, bỏ qua)' if r['skipped'] else r['selected']}")
    print(f"XONG: {done - failed} đạt, {failed} lỗi.")
