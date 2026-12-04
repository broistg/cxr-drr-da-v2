"""Dấu vết nguồn gốc của một run (PROTOCOL mục 6: config đã giải, seed, commit, env cạnh mỗi run) và mã băm đầu ra.

Mỗi run ghi cạnh ``metrics.json``:
  provenance.json  (ghi LÚC BẮT ĐẦU, trước khi huấn luyện): args đã giải, mã băm cây mã nguồn đang chạy (tính ngay trong container, nên đúng cả
                   khi Modal không có .git), commit/dirty do máy phát lệnh truyền qua biến môi trường CXR_GIT_*, mã băm các tệp đầu vào
                   (fold nguồn, crossfit, manifest, nhãn hộp...), môi trường (python/torch/GPU/MODAL_TASK_ID). Chạy tiếp sau ngắt thì thêm một
                   mục vào ``resumes`` và đặt ``code_changed_on_resume`` nếu mã đã đổi giữa hai lần.
  SHA256SUMS       (ghi SAU KHI xong): mã băm mọi tệp đầu ra trừ resume.pt, định dạng ``sha256sum``: kiểm độc lập bằng ``sha256sum -c SHA256SUMS``.
Không dùng để chọn mô hình; chỉ để chứng minh sau này kết quả nào đến từ mã, dữ liệu và cấu hình nào.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
CODE_GLOBS = ("src/**/*.py", "scripts/*.py", "configs/**/*.yaml", "configs/**/*.json")
CODE_EXCLUDE = ("configs/experiments/", "configs/suites/", "__pycache__")      # suite/thí nghiệm ghi riêng (mã băm trong EVIDENCE)
MODAL_ENV_WHITELIST = ("MODAL_TASK_ID", "MODAL_ENVIRONMENT", "MODAL_CLOUD_PROVIDER", "MODAL_REGION")   # KHÔNG lấy token/identity
NO_HASH_FILES = ("resume.pt", "SHA256SUMS")
BIG_FILE = 300 * 1024 * 1024


def sha256_file(path: Path, normalize_eol: bool = False) -> str:
    h = hashlib.sha256()
    if normalize_eol:
        h.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
        return h.hexdigest()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_tree(root: Path = ROOT) -> Dict[str, str]:
    """{đường dẫn tương đối: sha256 (CRLF → LF)} của mã và cấu hình mà run thực sự dùng."""
    out: Dict[str, str] = {}
    for pat in CODE_GLOBS:
        for p in root.glob(pat):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and not any(x in rel for x in CODE_EXCLUDE):
                out[rel] = sha256_file(p, normalize_eol=True)
    return dict(sorted(out.items()))


def tree_digest(files: Dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(files.items())).encode()).hexdigest()


def dir_stat_digest(d: Path) -> dict:
    """Thư mục lớn (PNG VinDr): số tệp + tổng byte + băm của danh sách "đường dẫn:kích thước" (không đọc nội dung)."""
    lines: List[str] = []
    total = 0
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            n = p.stat().st_size
            total += n
            lines.append(f"{p.relative_to(d).as_posix()}:{n}")
    return {"kind": "dir", "n_files": len(lines), "bytes": total, "listing_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest()}


def describe_input(p) -> dict:
    if p is None:
        return {"kind": "none"}
    p = Path(p)
    if not p.exists():
        return {"kind": "missing", "path": str(p)}
    if p.is_dir():
        return {"path": str(p), **dir_stat_digest(p)}
    n = p.stat().st_size
    if n > BIG_FILE:
        return {"kind": "file", "path": str(p), "bytes": n, "sha256": None, "note": "quá lớn, không băm"}
    return {"kind": "file", "path": str(p), "bytes": n, "sha256": sha256_file(p, normalize_eol=p.suffix in (".csv", ".yaml", ".yml", ".json"))}


def git_info(root: Path = ROOT) -> dict:
    """Ưu tiên biến môi trường do máy phát lệnh đặt (container Modal không có .git); nếu không thì hỏi git."""
    env = {k: os.environ.get(k) for k in ("CXR_GIT_SHA", "CXR_GIT_BRANCH", "CXR_GIT_DIRTY", "CXR_GIT_STATUS_SHA256")}
    if env["CXR_GIT_SHA"]:
        return {"sha": env["CXR_GIT_SHA"], "branch": env["CXR_GIT_BRANCH"], "dirty": env["CXR_GIT_DIRTY"] == "1",
                "status_sha256": env["CXR_GIT_STATUS_SHA256"], "source": "env"}
    try:
        def g(*a):
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
        status = g("status", "--porcelain")
        return {"sha": g("rev-parse", "HEAD") or None, "branch": g("rev-parse", "--abbrev-ref", "HEAD") or None, "dirty": bool(status),
                "status_sha256": hashlib.sha256(status.encode()).hexdigest(), "source": "git"}
    except Exception:  # noqa: BLE001 - không có git: vẫn còn mã băm cây mã nguồn
        return {"sha": None, "branch": None, "dirty": None, "status_sha256": None, "source": "none"}


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "hostname": platform.node(),
           "modal": {k: os.environ[k] for k in MODAL_ENV_WHITELIST if k in os.environ}}
    try:
        import numpy
        env["numpy"] = numpy.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        env.update(torch=torch.__version__, cuda=bool(torch.cuda.is_available()), cudnn=str(torch.backends.cudnn.version()))
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return env


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=False), encoding="utf8")
    os.replace(tmp, path)


def write_start(out: Path, args: dict, inputs: Dict[str, Optional[Path]], root: Path = ROOT) -> dict:
    """Ghi (hoặc bổ sung khi chạy tiếp) out/provenance.json. Gọi sau khi tạo thư mục run, trước khi huấn luyện."""
    out = Path(out)
    files = code_tree(root)
    now = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "code_tree_sha256": tree_digest(files), "environment": environment()}
    path = out / "provenance.json"
    if path.exists():
        prev = json.loads(path.read_text(encoding="utf8"))
        prev.setdefault("resumes", []).append(now)
        if now["code_tree_sha256"] != prev["code_tree_sha256"]:
            prev["code_changed_on_resume"] = True
        _atomic_json(path, prev)
        return prev
    prov = {"run": out.name, "started": now["time_utc"], "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in args.items()},
            "git": git_info(root), "code_tree_sha256": now["code_tree_sha256"], "n_code_files": len(files), "code_files": files,
            "inputs": {k: describe_input(v) for k, v in inputs.items()}, "environment": now["environment"],
            "resumes": [], "code_changed_on_resume": False}
    _atomic_json(path, prov)
    return prov


def write_sums(out: Path) -> Dict[str, str]:
    """Ghi out/SHA256SUMS (định dạng sha256sum) cho mọi tệp của run trừ resume.pt; trả {tệp: sha256}."""
    out = Path(out)
    sums = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in NO_HASH_FILES and not p.name.endswith(".tmp")}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()), encoding="utf8", newline="\n")
    return sums


def verify_sums(out: Path) -> List[str]:
    """Vấn đề của một run: thiếu SHA256SUMS, tệp thiếu hoặc bị đổi sau khi niêm phong, tệp lạ."""
    out = Path(out)
    f = out / "SHA256SUMS"
    if not f.exists():
        return [f"{out.name}: thiếu SHA256SUMS"]
    problems, listed = [], set()
    for line in f.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        h, name = line.split("  ", 1)
        listed.add(name)
        p = out / name
        if not p.exists():
            problems.append(f"{out.name}: thiếu {name}")
        elif sha256_file(p) != h:
            problems.append(f"{out.name}: {name} đã bị đổi sau khi niêm phong")
    extra = {p.name for p in out.iterdir() if p.is_file() and p.name not in NO_HASH_FILES and not p.name.endswith(".tmp")} - listed
    problems += [f"{out.name}: tệp ngoài SHA256SUMS: {n}" for n in sorted(extra)]
    return problems
