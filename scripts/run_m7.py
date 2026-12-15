"""M7 standalone D59: validate, prepare pinned checkpoint, smoke-test, then evaluate.

    python scripts/run_m7.py --dry-run
    python scripts/run_m7.py --prepare-model
    python scripts/run_m7.py --smoke-test 5
    python scripts/run_m7.py
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import m7 as M, signs  # noqa: E402
from drr_pipeline.biomedclip_m7 import MODEL, MODEL_REVISION, TEXT_REVISION, Encoder, prepare_model, verify_lock  # noqa: E402


def config(path):
    cfg = yaml.safe_load(path.read_text())
    fixed = dict(protocol="D59", sign="consolidation", model=MODEL, model_revision=MODEL_REVISION,
                 text_revision=TEXT_REVISION, precision="fp32", batch_size=1,
                 context_length=256, image_size=224, bootstrap_samples=1000, seed=0,
                 expected_positive=211, expected_negative=6050, expected_folds=5,
                 positive_prompt="this is a photo of a chest X-ray with lung consolidation",
                 negative_prompt="this is a photo of a normal chest X-ray")
    if cfg != fixed:
        raise ValueError("Cấu hình khác M7 đã chốt; cần sửa spec trước khi đổi thiết kế.")
    return cfg


def package_versions():
    out = {}
    for name in ("torch", "torchvision", "open_clip_torch", "timm", "transformers", "huggingface_hub",
                 "numpy", "scipy", "pillow", "tokenizers"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_info():
    def git(*args):
        p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return dict(commit=git("rev-parse", "HEAD"), status=git("status", "--porcelain"))


def run(a):
    cfg = config(a.config)
    if a.prepare_model:
        lock = prepare_model(a.model_dir)
        print(f"Checkpoint đã khóa: {a.model_dir / 'model_lock.json'}\nRevision: {lock['model_revision']}")
        return
    checksums = json.loads((ROOT / "configs/split_checksums.json").read_text())
    expected = checksums["data/processed/vindr_pcxr/crossfit.csv"]
    classes = signs.load_sign(cfg["sign"])["target"]["box_classes"]
    rows = M.cohort(a.vindr_dir, a.annotations_train, a.annotations_test, a.crossfit, expected, classes)
    print(f"D59 OK: {len(rows)} ảnh = {sum(r['y_true'] for r in rows)} dương + "
          f"{sum(1-r['y_true'] for r in rows)} âm; đủ PNG đọc được; checksum fold khớp.", flush=True)
    versions = package_versions()
    if a.dry_run:
        print("Thư viện:", json.dumps(versions))
        if (a.model_dir / "model_lock.json").exists():
            print("Checkpoint OK:", verify_lock(a.model_dir)["model_revision"])
        else:
            print("Checkpoint CHƯA CÓ. Chạy: python scripts/run_m7.py --prepare-model")
        print("Dry-run xong: chỉ kiểm dữ liệu, không suy luận.")
        return
    if not (a.model_dir / "model_lock.json").exists():
        raise FileNotFoundError("Chưa có model_lock.json. Chạy: python scripts/run_m7.py --prepare-model")
    if versions["open_clip_torch"] is None:
        raise RuntimeError('Thiếu thư viện. Cài: pip install -e ".[m7]"')
    import torch
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA không khả dụng; kiểm PyTorch/driver hoặc chạy --device cpu.")
    print(f"Thiết bị: {device}; FP32; batch=1; {'SMOKE TEST' if a.smoke_test else 'M7 D59'}", flush=True)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # No scores/labels are inspected to choose the smoke-test subset.
    selected = rows[:a.smoke_test] if a.smoke_test is not None else rows
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = a.out_dir or ROOT / "outputs/p1_m7_biomedclip_consolidation" / (("smoke_" if a.smoke_test else "") + name)
    out.mkdir(parents=True, exist_ok=False)
    print("Kết quả:", out, flush=True)
    M.write_json(out / "status.json", {"state": "running", "smoke_test": bool(a.smoke_test)})
    try:
        encoder = Encoder(a.model_dir, device)
        env = dict(python=sys.version, platform=platform.platform(), packages=versions, device=device,
                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                   precision="fp32", autocast=False, tf32=False, git=git_info())
        M.write_json(out / "env.json", env)
        hashes = {str(p.relative_to(ROOT)): M.sha256(p) for p in [
            ROOT / "scripts/run_m7.py", ROOT / "src/drr_pipeline/m7.py", ROOT / "src/drr_pipeline/biomedclip_m7.py",
            ROOT / "src/drr_pipeline/probe.py", ROOT / "src/drr_pipeline/metrics.py",
            ROOT / "src/drr_pipeline/sign_labels.py", ROOT / "scripts/prep_vindr.py",
            ROOT / "src/drr_pipeline/cxr_prep.py"]}
        inputs = dict(manifest=M.sha256(a.vindr_dir / "manifest.csv"),
                      annotations_train=M.sha256(a.annotations_train), annotations_test=M.sha256(a.annotations_test),
                      crossfit_raw=M.sha256(a.crossfit), crossfit_normalized=expected,
                      sign_config=M.sha256(ROOT / "configs/signs/consolidation.yaml"), runner_sources=hashes)
        M.write_json(out / "config.json", {**cfg, "vindr_dir": str(a.vindr_dir), "crossfit": str(a.crossfit),
                                          "smoke_test": a.smoke_test, "comparisons": "not_run"})
        M.write_json(out / "provenance.json", dict(inputs=inputs, model=encoder.lock,
                     preprocessing=encoder.preprocess_config, transform=repr(encoder.preprocess)))
        M.write_json(out / "cohort.json", rows)
        text = encoder.encode_text([cfg["positive_prompt"], cfg["negative_prompt"]])
        # Validate both text vectors before the first image forward.
        M.checked_scores(text, text[:1], text[1:])
        scores = []
        start = time.monotonic()
        partial = out / "predictions.partial.csv"
        with partial.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=["image_id", "split", "fold", "y_true", "score"])
            w.writeheader()
            for n, row in enumerate(selected, 1):
                im, _ = M.read_image(a.vindr_dir / row["split"] / f"{row['image_id']}.png", row["png_sha256"])
                emb = encoder.encode_image(im)
                score = float(M.checked_scores(emb, text[:1], text[1:])[0])
                scores.append(score)
                w.writerow({k: row[k] for k in ("image_id", "split", "fold", "y_true")} | {"score": score})
                f.flush()
                if n % 100 == 0 or n == len(selected):
                    print(f"Đã suy luận {n}/{len(selected)}; {time.monotonic()-start:.1f}s", flush=True)
        elapsed = time.monotonic() - start
        if a.smoke_test:
            partial.rename(out / "smoke_predictions.csv")
            M.write_json(out / "smoke.json", dict(n=len(scores), finite=True, seconds=elapsed,
                         estimated_full_inference_minutes=elapsed / len(scores) * len(rows) / 60))
            (out / "REPORT.md").write_text("# M7 technical smoke test\n\nChỉ kiểm kỹ thuật, không phải kết quả M7. Không tính AUROC/AP.\n", encoding="utf8")
        else:
            result = M.evaluate(selected, scores, cfg["bootstrap_samples"], cfg["seed"])
            result["inference_seconds"] = elapsed
            partial.rename(out / "predictions.csv")
            M.write_json(out / "metrics.json", result)
            p = result["pooled"]
            report = ["# M7 D59 — standalone", "", f"Ảnh: {p['n']} ({p['n_positive']} dương, {p['n_negative']} âm).",
                      f"AUROC: {p['auroc']:.6f}; CI 95%: {p['auroc_ci95']}.",
                      f"AP: {p['ap']:.6f}; CI 95%: {p['ap_ci95']}.",
                      f"Bootstrap hợp lệ: {result['bootstrap']['valid']}/1000, seed 0.", "",
                      "| Fold | Dương | Âm | AUROC | AP |", "|---|---:|---:|---:|---:|"]
            report += [f"| {fold} | {m['n_positive']} | {m['n_negative']} | {m['auroc']:.6f} | {m['ap']:.6f} |"
                       for fold, m in result["folds"].items()]
            report += ["", "Chưa so sánh M1/B0/B1: cần dự đoán đối chứng khớp ID và dữ liệu.",
                       "Không có SD giữa seed huấn luyện; không tuyên bố đạt toàn bộ cổng hiệu quả của protocol.",
                       "Giới hạn: nhãn một bác sĩ, âm chỉ No finding; chưa xác minh độc lập theo bệnh nhân hoặc trùng tiền huấn luyện."]
            (out / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf8")
        M.write_json(out / "status.json", dict(state="smoke_complete" if a.smoke_test else "standalone_complete",
                                              n_predictions=len(scores), comparisons_complete=False))
        print("Hoàn tất:", out, flush=True)
    except BaseException as e:
        M.write_json(out / "status.json", dict(state="interrupted" if isinstance(e, KeyboardInterrupt) else "failed",
                                              error_type=type(e).__name__))
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/m7.yaml")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--crossfit", type=Path, default=ROOT / "data/processed/vindr_pcxr/crossfit.csv")
    ap.add_argument("--annotations-train", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_train.csv")
    ap.add_argument("--annotations-test", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_test.csv")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "cache/models/biomedclip_m7")
    ap.add_argument("--out-dir", type=Path, help="Thư mục run mới, không được tồn tại trước")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--prepare-model", action="store_true")
    group.add_argument("--smoke-test", type=int, metavar="N", default=None)
    a = ap.parse_args(argv)
    if a.smoke_test is not None and not 1 <= a.smoke_test <= 100:
        ap.error("--smoke-test cần 1..100 ảnh; bỏ cờ để chạy toàn bộ.")
    try:
        run(a)
    except KeyboardInterrupt:
        print("Đã dừng; đầu ra dở được giữ riêng, chưa phải kết quả M7.", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        print(f"DỪNG: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
