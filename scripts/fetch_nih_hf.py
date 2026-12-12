"""Tải ĐÚNG các ảnh NIH ChestX-ray14 có trong manifest từ bản sao công khai trên Hugging Face (các tệp images_0NN.zip), không tải cả bộ 42 GB.

  python scripts/fetch_nih_hf.py --manifest data/processed/nih_adults/manifest.csv data/processed/nih_r1/manifest.csv --workers 16

Zip cho phép đọc ngẫu nhiên: mở thư mục trung tâm của 12 tệp zip (HTTP range), rồi chỉ đọc các ảnh cần. Ảnh ghi vào --out (mặc định data/raw/nih/images,
cùng chỗ eval_nih.py đọc), ảnh đã có bị bỏ qua nên chạy lại được. Mỗi ảnh được mở thử bằng PIL; lỗi được liệt kê. Không cần đăng nhập (bộ dữ liệu công khai, CC0;
nguồn gốc: NIH Clinical Center, https://nihcc.app.box.com/v/ChestXray-NIHCC). Thay thế cho fetch_nih_images.py (Kaggle, từng tệp, chậm).
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "datasets/alkzar90/NIH-Chest-X-ray-dataset/data/images"
ARCHIVES = [f"images_{i:03d}.zip" for i in range(1, 13)]


def needed(manifests, out: Path):
    names = []
    for m in manifests:
        with open(m, encoding="utf8", newline="") as f:
            names += [r["image"] for r in csv.DictReader(f)]
    names = sorted(set(names))
    return names, [n for n in names if not ((out / n).exists() and (out / n).stat().st_size > 0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/raw/nih/images"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    from huggingface_hub import HfFileSystem
    from PIL import Image
    names, todo = needed(a.manifest, a.out)
    print(f"{len(names)} ảnh trong manifest, đã có {len(names) - len(todo)}, cần tải {len(todo)}")
    if not todo:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    where = {}
    t0 = time.time()
    for arc in ARCHIVES:                                   # bảng tên ảnh -> tệp zip
        with fs.open(f"{a.repo}/{arc}", "rb", block_size=2**20) as f:
            for n in zipfile.ZipFile(f).namelist():
                where[Path(n).name] = (arc, n)
    print(f"đọc thư mục 12 tệp zip: {len(where)} ảnh, {time.time() - t0:.0f}s")
    miss = [n for n in todo if n not in where]
    if miss:
        print(f"CẢNH BÁO: {len(miss)} ảnh không có trong bản sao (vd {miss[:3]})")
    local = threading.local()

    def zf(arc):
        d = getattr(local, "zips", None)
        if d is None:
            d = local.zips = {}
        if arc not in d:
            d[arc] = zipfile.ZipFile(fs.open(f"{a.repo}/{arc}", "rb", block_size=2**19))
        return d[arc]

    def get(n):
        arc, member = where[n]
        for attempt in range(3):
            try:
                b = zf(arc).read(member)
                im = Image.open(io.BytesIO(b)); im.load()
                tmp = a.out / (n + ".tmp")
                tmp.write_bytes(b); tmp.replace(a.out / n)
                return n, None
            except Exception as e:  # noqa: BLE001 - mạng chập chờn: thử lại với handle mới
                getattr(local, "zips", {}).pop(arc, None)
                err = repr(e)[:200]
        return n, err

    ok, bad = 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (n, err) in enumerate(ex.map(get, [n for n in todo if n in where]), 1):
            if err:
                bad.append((n, err))
            else:
                ok += 1
            if i % 500 == 0:
                print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"xong: tải {ok}, lỗi {len(bad)}, không có trong bản sao {len(miss)}; {time.time() - t0:.0f}s")
    for n, e in bad[:20]:
        print("  lỗi", n, e)
    if bad or miss:
        sys.exit(1)


if __name__ == "__main__":
    main()
