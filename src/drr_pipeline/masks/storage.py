"""Ràng buộc ổ đĩa cho pipeline xử lý từng ca: kiểm dung lượng, ghi nguyên tử, trạng thái chạy tiếp, xoá an toàn.

Quy tắc xoá: chỉ xoá đường dẫn (1) nằm trong work_dir sau khi resolve và (2) được ghi trong state là do pipeline tạo.
Mọi thứ khác (rex_root, dữ liệu người dùng tải sẵn) bị từ chối, kể cả khi gọi nhầm. dry_run chỉ in ra.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Iterable, Optional

from ..config import ENV_DATA_ROOT, REPO_ROOT

DEFAULT_STORAGE = REPO_ROOT / "configs" / "storage.yaml"


def load_storage(path=None, environ=None) -> dict:
    """Đọc storage.yaml; trả dict có data_root, rex_root, work_dir là Path tuyệt đối."""
    import yaml
    environ = os.environ if environ is None else environ
    cfg = yaml.safe_load(Path(path or DEFAULT_STORAGE).read_text(encoding="utf8"))
    root = Path(environ.get(ENV_DATA_ROOT) or cfg["data_root_default"])
    if not root.is_absolute():
        root = REPO_ROOT / root
    cfg["data_root"] = root
    for k in ("rex_root", "work_dir"):
        p = Path(cfg[k])
        cfg[k] = p if p.is_absolute() else root / p
    return cfg


class DiskSpaceError(RuntimeError):
    pass


def free_bytes(path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def require_free(path, need_bytes: int, min_free_bytes: int, usage=None) -> int:
    """Ném DiskSpaceError nếu sau khi dùng need_bytes còn < min_free_bytes. Trả số byte trống hiện tại."""
    free = usage(path) if usage else free_bytes(path)
    if free - need_bytes < min_free_bytes:
        raise DiskSpaceError(f"không đủ đĩa ở {path}: trống {free / 1e9:.2f} GB, cần {need_bytes / 1e9:.2f} GB "
                             f"+ chừa {min_free_bytes / 1e9:.2f} GB")
    return free


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def atomic_write_bytes(path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def atomic_write_json(path, obj) -> Path:
    return atomic_write_bytes(path, (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf8"))


def atomic_write_nifti(path, img) -> Path:
    """nibabel image -> .nii.gz qua .tmp rồi đổi tên (nibabel tự đoán định dạng từ đuôi nên tự nén)."""
    data = img.to_bytes()
    if str(path).endswith(".gz"):
        data = gzip.compress(data, compresslevel=6)
    return atomic_write_bytes(path, data)


def sha256_file(path, chunk=4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verified(path, size: int, sha256: str) -> bool:
    p = Path(path)
    return p.is_file() and p.stat().st_size == size and sha256_file(p) == sha256


def inside(path, root) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


class RunState:
    """state.json trong work_dir: {"cases": {volume: {...}}, "owned": [đường dẫn tương đối work_dir]}; ghi nguyên tử mỗi lần đổi."""

    def __init__(self, work_dir):
        self.work_dir = Path(work_dir)
        self.path = self.work_dir / "state.json"
        self.data = {"cases": {}, "owned": []}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf8"))
            self.data.setdefault("cases", {})
            self.data.setdefault("owned", [])

    def save(self):
        atomic_write_json(self.path, self.data)

    def case(self, name) -> dict:
        return self.data["cases"].get(name, {})

    def set_case(self, name, **kw):
        self.data["cases"].setdefault(name, {}).update(kw)
        self.save()

    def _rel(self, path) -> str:
        if not inside(path, self.work_dir):
            raise ValueError(f"{path} nằm ngoài work_dir {self.work_dir}: không đăng ký làm file của pipeline")
        return Path(path).resolve().relative_to(self.work_dir.resolve()).as_posix()

    def own(self, path):
        """Đăng ký file do pipeline tạo (gọi TRƯỚC khi tạo, để file dở dang sau sự cố vẫn dọn được)."""
        rel = self._rel(path)
        if rel not in self.data["owned"]:
            self.data["owned"].append(rel)
            self.save()

    def owns(self, path) -> bool:
        return inside(path, self.work_dir) and self._rel(path) in self.data["owned"]

    def disown(self, path):
        rel = self._rel(path)
        if rel in self.data["owned"]:
            self.data["owned"].remove(rel)
            self.save()

    def owned_paths(self) -> list[Path]:
        return [self.work_dir / r for r in self.data["owned"]]


def safe_delete(paths: Iterable, state: RunState, dry_run: bool = False, log=print) -> dict:
    """Xoá file nếu và chỉ nếu nằm trong work_dir VÀ do pipeline tạo (state.owned). Trả {deleted, refused, missing, bytes}."""
    res = {"deleted": [], "refused": [], "missing": [], "bytes": 0}
    for p in paths:
        p = Path(p)
        if not inside(p, state.work_dir) or not state.owns(p) or p.is_dir() or p.is_symlink():
            res["refused"].append(str(p))
            log(f"  TỪ CHỐI xoá (không phải file pipeline tạo trong work_dir): {p}")
            continue
        if not p.exists():
            res["missing"].append(str(p))
            if not dry_run:
                state.disown(p)
            continue
        size = p.stat().st_size
        if dry_run:
            log(f"  [dry-run] sẽ xoá {p} ({size / 1e6:.1f} MB)")
        else:
            p.unlink()
            state.disown(p)
        res["deleted"].append(str(p))
        res["bytes"] += size
    return res


def hf_sidecars(local_dir, rel_path) -> list[Path]:
    """Tệp phụ huggingface_hub tạo khi tải vào local_dir (<tên>.metadata, <tên>.lock) cho một file.
    Tệp .incomplete do tải dở có tên băm, không gắn được với file nên không đụng tới (dọn tay nếu cần)."""
    d = Path(local_dir) / ".cache" / "huggingface" / "download" / Path(rel_path).parent
    return sorted(d.glob(Path(rel_path).name + ".*")) if d.exists() else []
