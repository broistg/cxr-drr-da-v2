"""Nhập các zip VinDr-PCXR (tải từ Drive/Colab) vào $DRR_DATA_ROOT/vindr-pcxr đúng thư mục train/ hoặc test/.

    python scripts/merge_vindr_zips.py --zips C:/Users/<ban>/Downloads/_missing_zips --delete-zips

Mỗi tệp được đối chiếu sha256 với SHA256SUMS.txt; chỉ tệp khớp mới được giữ (ghi vào .part rồi đổi tên).
Tệp đã có và khớp thì bỏ qua. Chạy lại an toàn.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", type=Path, required=True)
    ap.add_argument("--delete-zips", action="store_true", help="xoá zip sau khi mọi tệp trong zip đã được nhập/khớp (tiết kiệm ổ đĩa)")
    ap.add_argument("--dir", type=Path, default=Path(os.environ.get("DRR_DATA_ROOT") or ROOT / "data") / "vindr-pcxr")
    a = ap.parse_args()
    exp = {}
    for l in (a.dir / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        if l.strip():
            h, p = l.strip().split(None, 1)
            exp[Path(p.lstrip("*")).name] = (h, p.lstrip("*"))
    ok = skip = bad = unknown = 0
    for zp in sorted(a.zips.rglob("*.zip")):
        try:
            z = zipfile.ZipFile(zp)
        except zipfile.BadZipFile:
            print("zip hỏng/chưa tải xong:", zp); bad += 1; continue
        zbad = 0
        with z:
            for m in z.infolist():
                if m.is_dir():
                    continue
                e = exp.get(Path(m.filename).name)
                if e is None:
                    unknown += 1; continue
                h, rel = e
                dst = a.dir / rel
                if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() == h:
                    skip += 1; continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".part")
                hh = hashlib.sha256()
                try:
                    with z.open(m) as src, open(tmp, "wb") as o:
                        for c in iter(lambda: src.read(1 << 20), b""):
                            hh.update(c); o.write(c)
                except Exception as ex:  # noqa: BLE001
                    print("LỖI đọc", m.filename, repr(ex)[:80]); bad += 1; zbad += 1; tmp.unlink(missing_ok=True); continue
                if hh.hexdigest() == h:
                    tmp.replace(dst); ok += 1
                else:
                    tmp.unlink(missing_ok=True); bad += 1; zbad += 1; print("sha256 lệch", m.filename)
        if a.delete_zips and not zbad:
            zp.unlink(); print("đã xoá", zp.name)
    print(f"đã nhập {ok}, đã có {skip}, lỗi/lệch {bad}, không thuộc danh sách {unknown}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
