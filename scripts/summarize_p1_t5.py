"""Tổng hợp P1-T5: so sánh ghép cặp s / j / null_s và áp quy tắc đăng ký trước (docs/specs/P1-T5-localization-multitask.md mục 5).

    python scripts/summarize_p1_t5.py --seg-dir outputs/p1_t5 --cls-dir outputs/p1_t1 [--cam-csv cam_pointing.csv]
`--cls-dir`: các run M1 của T1 (arm a0, N = tất cả) cho phép so AUROC của j với c theo cặp (fold, seed). `--cam-csv` (cột image_id, hit): pointing game
trung bình của C-CAM theo ảnh; script sinh nó chưa có (scripts/diag/gradcam.py chưa ghi từng ảnh), thiếu thì mục "phân vùng hơn CAM" ghi "chưa đánh giá".
S-dense (arm s + dense_hu) được tách riêng và chỉ báo ghép cặp mô tả (S-dense − S, S-dense − Null-S). Đầu ra: in JSON và ghi <seg-dir>/p1_t5_summary.json. Ngưỡng là hằng số trong src/drr_pipeline/t5_summary.py (= đặc tả).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import t5_summary as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg-dir", type=Path, default=Path("outputs/p1_t5"))
    ap.add_argument("--cls-dir", type=Path, default=Path("outputs/p1_t1"))
    ap.add_argument("--cam-csv", type=Path)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    seg = S.load_seg_runs(a.seg_dir)
    cls = S.load_cls_runs(a.cls_dir) if a.cls_dir.exists() else []
    cam = None
    if a.cam_csv:
        with open(a.cam_csv, encoding="utf8", newline="") as f:
            cam = {r["image_id"]: float(r["hit"]) for r in csv.DictReader(f)}
    res = S.verdicts(seg, cls, cam, a.n_boot)
    res["n_cls_runs"] = len(cls)
    (a.seg_dir / "p1_t5_summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf8")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
