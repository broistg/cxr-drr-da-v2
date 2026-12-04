"""Tạo dữ liệu GIẢ rồi (tuỳ chọn) chạy thử M1, M5, M5c đầu-cuối, để kiểm mã huấn luyện khi chưa có DRR thật.

    python scripts/make_synthetic_smoke.py --sign consolidation --out outputs/smoke             # chỉ tạo dữ liệu, in lệnh
    python scripts/make_synthetic_smoke.py --sign consolidation --out outputs/smoke --run       # tạo + chạy 3 run ngắn (CPU được)

Chạy được trên CPU (ảnh 64×64, vài epoch, khoảng vài phút). Cần torch + torchvision (bản CPU đủ).
Số AUROC in ra là của dữ liệu giả: KHÔNG báo cáo, KHÔNG so sánh. Chỉ kiểm: (1) không lỗi; (2) có metrics.json, predictions_test.csv;
(3) M5 có lambda > 0 sau warm-up và lmmd hữu hạn; M5c có lambda = 0 ở mọi epoch.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import signs as SG  # noqa: E402
from drr_pipeline import synthetic as SY  # noqa: E402

VARIANTS = {"M1": ["--arm", "a0"], "M5": ["--arm", "a1", "--gamma", "1"], "M5c": ["--arm", "a1", "--gamma", "0"]}


def commands(sign: str, out: Path, epochs: int, warmup: int, target_fold: int = 0, val_fold: int = 0):
    common = ["--sign", sign, "--profile", "moderate", "--views", "ap", "--splits", str(out / "source_splits.yaml"),
              "--drr-out", str(out / "drr"), "--vindr-dir", str(out / "target"), "--crossfit", str(out / "target" / "crossfit.csv"),
              "--annotations-train", str(out / "target" / "annotations_train.csv"),
              "--annotations-test", str(out / "target" / "annotations_test.csv"),
              "--target-fold", str(target_fold), "--val-fold", str(val_fold), "--select", "source_val", "--seed", "0",
              "--epochs", str(epochs), "--warmup-epochs", str(warmup), "--batch-size", "8", "--bootstrap", "50",
              "--out-dir", str(out / "runs")]
    return {k: [sys.executable, str(ROOT / "scripts/train_cls.py"), *v, *common] for k, v in VARIANTS.items()}


def check(out: Path, name: str, run: str) -> list:
    """Danh sách lỗi (rỗng = đạt) của một run giả."""
    d = out / "runs" / run
    errs = [f"{name}: thiếu {f}" for f in ("metrics.json", "predictions_test.csv", "predictions_test_last.csv", "best.pt") if not (d / f).exists()]
    if errs:
        return errs
    h = json.loads((d / "metrics.json").read_text(encoding="utf8"))["history"]
    if name == "M5":
        if not any(e.get("lambda", 0) > 0 for e in h):
            errs.append("M5: lambda không bao giờ > 0 (warm-up/ramp sai)")
        if not all(abs(e.get("lmmd", 0.0)) < 1e6 for e in h):
            errs.append("M5: lmmd không hữu hạn")
    if name == "M5c" and any(e.get("lambda", 0) != 0 for e in h):
        errs.append("M5c: lambda khác 0")
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", default="consolidation")
    ap.add_argument("--out", type=Path, default=Path("outputs/smoke"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--warmup-epochs", type=int, default=1, help="ngắn hơn 10 của M5 thật để thấy LMMD bật trong vài epoch")
    ap.add_argument("--run", action="store_true", help="chạy luôn 3 run và kiểm kết quả")
    a = ap.parse_args()
    box = SG.load_sign(a.sign)["target"]["box_classes"][0]
    SY.build(a.out, box_class=box)
    print(f"dữ liệu giả: {a.out} (lớp hộp đích: {box})")
    cmds = commands(a.sign, a.out, a.epochs, a.warmup_epochs)
    errs = []
    for name, cmd in cmds.items():
        print(f"\n[{name}] " + " ".join(cmd))
        if not a.run:
            continue
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8", errors="replace",
                           env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        print(p.stdout[-1500:], p.stderr[-3000:], sep="\n")
        run = next((ln.split("=", 1)[1].strip() for ln in p.stdout.splitlines() if ln.startswith("RUN_NAME=")), None)
        errs += [f"{name}: exit {p.returncode}"] if p.returncode or not run else check(a.out, name, run)
    if a.run:
        print("\nKẾT QUẢ CHẠY THỬ: " + ("ĐẠT" if not errs else "LỖI\n  " + "\n  ".join(errs)))
        sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
