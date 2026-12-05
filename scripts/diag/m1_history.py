"""Chẩn đoán M1 (việc 1): lịch sử `target_val_auroc` theo epoch của các run T1 (docs/specs/P1-M1b mục 0). Không cần torch, không cần ảnh.

  python scripts/diagnose.py m1-history --out-root outputs/p1_t1 --out outputs/p1_t1/_diag_m1_history.md

Chỉ chẩn đoán SAU KHI thấy số: `target_val` là một phần tập chấm (rất nhiễu), không dùng để chọn checkpoint hay đổi cổng 0,688.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import m1_diag as D  # noqa: E402
from drr_pipeline import m1b_summary as M  # noqa: E402
from drr_pipeline import p1_summary as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--sign", default="", help="mặc định suy từ --variant (m1/m1_onepose: consolidation; m1_w113: consolidation_w113; m1_vis*: consolidation_vis)")
    ap.add_argument("--variant", default="m1", help="m1 = M1 gốc; hoặc m1_w113 | m1_vis | m1_onepose | m1_vis_onepose (P1-M1b; chọn theo args)")
    ap.add_argument("--match", default="", help="(tùy chọn) chuỗi con của tên run; M1 N tất cả được chọn theo args (không có max_train_cases), không theo tên")
    ap.add_argument("--ref", type=float, default=S.B0_VINDR_UPPER)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.sign = a.sign or M.SIGN_OF_VARIANT.get(a.variant, "consolidation")
    runs = [r for r in S.discover(a.out_root, a.sign) if not r["null"] and r["n"] == "all" and a.match in r["run"]
            and M.variant_of(D.load_json(r["dir"] / "metrics.json").get("args", {})) == a.variant]
    if not runs:
        sys.exit("không có run a0 thật khớp --match")
    rows = [D.history_row(D.load_json(r["dir"] / "metrics.json"), a.ref) for r in runs]
    md = D.history_markdown(rows, D.history_summary(rows, a.ref))
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf8")
        print("đã ghi:", a.out)


if __name__ == "__main__":
    main()
