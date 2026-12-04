"""Tải bù các tệp VinDr-PCXR còn thiếu từ PhysioNet (restricted; cần tài khoản đã ký DUA của CHÍNH BẠN).

    python scripts/fetch_vindr_missing.py --dry-run          # chỉ liệt kê thiếu/hỏng
    python scripts/fetch_vindr_missing.py                    # hỏi tên đăng nhập + mật khẩu (getpass; không lưu, không in)

Danh sách đúng lấy từ SHA256SUMS.txt trong thư mục dữ liệu ($DRR_DATA_ROOT/vindr-pcxr). Tệp đã có và khớp sha256 thì bỏ qua;
tệp hỏng được tải lại; mỗi tệp tải xong được kiểm sha256 trước khi đổi tên, nên chạy lại an toàn sau khi bị ngắt.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/vindr-pcxr/1.0.0/"
ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path(os.environ.get("DRR_DATA_ROOT") or ROOT / "data") / "vindr-pcxr")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sums = [l.strip().split(None, 1) for l in (a.dir / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines() if l.strip()]
    sums = [(h, p.lstrip("*")) for h, p in sums]
    todo = []
    for n, (h, p) in enumerate(sums):
        f = a.dir / p
        if not f.exists() or sha(f) != h:
            todo.append((h, p, f.exists()))
        if (n + 1) % 1000 == 0:
            print(f"đã kiểm {n + 1}/{len(sums)}", flush=True)
    print(f"tổng {len(sums)}; cần tải {len(todo)} (trong đó hỏng {sum(1 for t in todo if t[2])})")
    if a.dry_run or not todo:
        return 0
    user = input("PhysioNet username: ").strip()
    auth = "Basic " + base64.b64encode(f"{user}:{getpass.getpass('PhysioNet password: ')}".encode()).decode()

    def get(t):
        h, p, _ = t
        dst = a.dir / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        for attempt in range(3):
            try:
                req = urllib.request.Request(BASE + p, headers={"Authorization": auth, "User-Agent": "Wget/1.21"})
                with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as o:
                    while chunk := r.read(1 << 20):
                        o.write(chunk)
                if sha(tmp) == h:
                    tmp.replace(dst)
                    return p, True
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:100]
                if "401" in err or "403" in err:
                    return p, err
        return p, False

    ok = bad = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (p, r) in enumerate(ex.map(get, todo)):
            if r is True:
                ok += 1
            else:
                bad += 1
                print("LỖI", p, r if r else "sha256 lệch", flush=True)
                if isinstance(r, str) and ("401" in r or "403" in r):
                    sys.exit("sai tài khoản hoặc chưa ký DUA")
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(todo)} (lỗi {bad})", flush=True)
    print(f"xong: tải {ok}, lỗi {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
