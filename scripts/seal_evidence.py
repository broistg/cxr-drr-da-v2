"""Niêm phong và kiểm bằng chứng của một suite sau khi chạy xong (không huấn luyện, chỉ đọc + ghi EVIDENCE.*).

    # sau khi tải kết quả về (modal volume get cxr-drr-outputs p1_lmmd outputs/) và đã chạy summarize_lmmd.py:
    python scripts/seal_evidence.py --runs-dir outputs/p1_lmmd --sign consolidation \
        --suite configs/experiments/p1_lmmd_consolidation_Rm.yaml --spec docs/specs/P1-LMMD-m5-v2.md
    python scripts/seal_evidence.py --verify --runs-dir outputs/p1_lmmd --sign consolidation     # người khác kiểm lại từ đầu

Thoát mã 1 nếu có vấn đề (run thiếu/trùng so với suite, mã băm sai, nhiều phiên bản mã, đầu vào không khớp configs/split_checksums.json).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import evidence as EV  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--sign", required=True)
    ap.add_argument("--pairing", choices=["paired", "full"], default="paired")
    ap.add_argument("--suite", type=Path, default=None, help="tệp suite đã chạy (configs/experiments/...): đối chiếu run thiếu/thừa/trùng")
    ap.add_argument("--variants", nargs="+", default=None, help="dừng sớm theo cổng của spec (mục 3b): chỉ đối chiếu các biến thể đã chạy, ví dụ M1 B1 M5")
    ap.add_argument("--spec", type=Path, default=None, help="spec đã duyệt: ghi mã băm vào EVIDENCE")
    ap.add_argument("--checksums", type=Path, default=ROOT / "configs/split_checksums.json")
    ap.add_argument("--verify", action="store_true", help="chỉ kiểm lại EVIDENCE.json hiện có (mã băm + tính lại bảng tổng hợp)")
    a = ap.parse_args()
    if a.verify:
        probs = EV.verify(a.runs_dir, a.sign, a.pairing)
        print("\n".join(probs) if probs else "OK: bằng chứng khớp.")
        sys.exit(1 if probs else 0)
    rep = EV.collect(a.runs_dir, a.suite, a.checksums, a.sign, a.variants)
    p = EV.write_bundle(a.runs_dir, rep, a.spec, a.suite, a.sign, a.pairing)
    print(f"ghi {p} và EVIDENCE.md")
    print("\n".join(rep["problems"]) if rep["problems"] else "Không có vấn đề.")
    sys.exit(1 if rep["problems"] else 0)


if __name__ == "__main__":
    main()
