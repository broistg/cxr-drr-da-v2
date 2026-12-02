"""Đóng gói và gộp kết quả giữa các thành viên (mã: src/drr_pipeline/results_pack.py). Chạy ở gốc repo.

  python scripts/share_results.py pack --roots outputs/p1_t1 outputs/nih/consolidation --out ket_qua_<ten>.zip --who <ten>
  python scripts/share_results.py merge --zips ket_qua_a.zip ket_qua_b.zip
Mặc định chỉ gói kết quả tổng hợp (json, md, _summary.csv). --include-per-image (điểm theo ảnh, chỉ cho người đã ký DUA VinDr-PCXR) và
--include-weights (best.pt, để chấm NIH trên máy khác bằng `eval_nih.py --all`) là công tắc riêng. Gộp không ghi đè run đã có; xung đột tham số bị báo.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import results_pack as R  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--roots", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--who", default="")
    p.add_argument("--include-weights", action="store_true")
    p.add_argument("--include-per-image", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--zips", nargs="+", type=Path, required=True)
    m.add_argument("--dest", type=Path, default=Path("."))
    m.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        r = R.pack(a.roots, a.out, a.who, include_weights=a.include_weights, include_per_image=a.include_per_image)
        print(f"đã gói {r['n_files']} tệp ({r['bytes'] / 1e6:.1f} MB) -> {a.out}")
        if a.include_per_image:
            print("LƯU Ý: gói có điểm theo ảnh (mã ảnh/nhãn VinDr-PCXR): chỉ gửi cho người đã ký DUA.")
        return r
    r = R.merge(a.zips, a.dest, a.overwrite)
    print(f"thêm {r['added']} tệp, bỏ qua {r['skipped_existing']} tệp đã có")
    for k in ("conflicts", "bad_hash", "rejected_paths"):
        if r[k]:
            print(f"{k} ({len(r[k])}):", *r[k][:10], sep="\n  ")
    if r["conflicts"] or r["bad_hash"] or r["rejected_paths"]:
        sys.exit(1)
    return r


if __name__ == "__main__":
    main()
