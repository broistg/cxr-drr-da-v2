"""Đóng gói và gộp kết quả thí nghiệm giữa các thành viên (mỗi người chạy một phần suite bằng `run_suite.py --shard i/n`).

Mặc định chỉ chia sẻ KẾT QUẢ TỔNG HỢP: `*.json` (metrics.json, kết quả NIH), `*.md` và `_summary.csv`. Không bao giờ đóng gói ảnh, .npz, .npy, .png, nhật ký.
Có hai công tắc, đều tắt mặc định:
  - `include_per_image`: các tệp .csv khác (điểm theo ảnh, localization_per_image.csv). Chứa mã ảnh và nhãn VinDr-PCXR: chỉ gửi cho người ĐÃ KÝ DUA VinDr-PCXR
    (docs/ACCESS_REGISTER.md); thoả thuận cấm chia sẻ quyền truy cập dữ liệu.
  - `include_weights`: best.pt (trọng số mô hình huấn luyện trên DRR từ CT-RATE/ReX; không phải dữ liệu bệnh nhân nhưng là sản phẩm phái sinh: chỉ trong nhóm).
Gói là .zip có PACK_INFO.json (người gửi, ngày, sha256 từng tệp). `merge` kiểm sha256, chỉ ghi dưới `outputs/`, chặn đường dẫn thoát thư mục, không ghi đè run đã có:
trùng tên run mà tham số khác (sau khi chuẩn hoá đường dẫn về tên tệp) là XUNG ĐỘT và bị bỏ qua, trừ khi `overwrite`.
Chạy ở gốc repo (đường dẫn trong gói là tương đối so với gốc repo, ví dụ outputs/p1_t1/<run>/metrics.json).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence, Tuple

INFO = "PACK_INFO.json"
SUMMARY_NAMES = {"_summary.csv"}
KEEP_EXT = {".json", ".md"}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def want(path: Path, include_weights: bool, include_per_image: bool) -> bool:
    n, ext = path.name, path.suffix.lower()
    if n == INFO:
        return False
    if ext in KEEP_EXT or n in SUMMARY_NAMES:
        return True
    if ext == ".csv":
        return include_per_image
    if ext == ".pt":
        return include_weights and n not in {"last.pt", "resume.pt"}      # chấm NIH chỉ cần best.pt
    return False


def collect(roots: Sequence[Path], base: Path, include_weights: bool = False, include_per_image: bool = False) -> List[Tuple[Path, str]]:
    out = []
    for root in roots:
        for p in sorted(Path(root).rglob("*")):
            if p.is_file() and want(p, include_weights, include_per_image):
                arc = PurePosixPath(p.resolve().relative_to(base.resolve()).as_posix())
                out.append((p, str(arc)))
    return out


def pack(roots: Sequence[Path], out_zip: Path, who: str = "", base: Optional[Path] = None, include_weights: bool = False,
         include_per_image: bool = False) -> Dict:
    base = Path(base or Path.cwd())
    files = collect(roots, base, include_weights, include_per_image)
    if not files:
        raise ValueError("không có tệp nào để đóng gói")
    info = {"who": who, "date": dt.datetime.now().isoformat(timespec="seconds"), "include_weights": include_weights,
            "include_per_image": include_per_image, "files": {arc: _sha(p) for p, arc in files}}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p, arc in files:
            z.write(p, arc)
        z.writestr(INFO, json.dumps(info, indent=1))
    return {"n_files": len(files), "bytes": Path(out_zip).stat().st_size, "who": who}


def _norm(v):
    if isinstance(v, str) and ("/" in v or "\\" in v):
        return v.replace("\\", "/").rstrip("/").split("/")[-1]       # đường dẫn khác nhau giữa máy: so tên tệp
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v


def same_args(a: Dict, b: Dict) -> bool:
    ignore = {"out_dir", "out_root"}
    ka = {k: _norm(v) for k, v in a.items() if k not in ignore}
    kb = {k: _norm(v) for k, v in b.items() if k not in ignore}
    return ka == kb


def merge(zips: Sequence[Path], dest: Path, overwrite: bool = False) -> Dict:
    dest = Path(dest).resolve()
    res = {"added": 0, "skipped_existing": 0, "conflicts": [], "bad_hash": [], "rejected_paths": []}
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            info = json.loads(z.read(INFO))
            for arc, sha in info["files"].items():
                p = PurePosixPath(arc)
                tgt = (dest / arc).resolve()
                if p.is_absolute() or ".." in p.parts or p.parts[0] != "outputs" or dest not in tgt.parents:
                    res["rejected_paths"].append(arc)
                    continue
                data = z.read(arc)
                if hashlib.sha256(data).hexdigest() != sha:
                    res["bad_hash"].append(arc)
                    continue
                if tgt.exists() and not overwrite:
                    if p.name == "metrics.json":
                        old = json.loads(tgt.read_text(encoding="utf8")).get("args", {})
                        new = json.loads(data.decode("utf8")).get("args", {})
                        if not same_args(old, new):
                            res["conflicts"].append(arc)
                            continue
                    res["skipped_existing"] += 1
                    continue
                tgt.parent.mkdir(parents=True, exist_ok=True)
                tgt.write_bytes(data)
                res["added"] += 1
    return res
