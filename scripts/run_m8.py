"""M8 D59 frozen Rad-DINO + K-label logistic; resumable local execution."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Fixed CPU thread count avoids excessive BLAS threads for small K-label fits.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import m7, m8, m8_io as IO, k1, signs, sign_labels as SL, target_crossfit as TC
from drr_pipeline.rad_dino_m8 import MODEL, REVISION, Encoder, prepare_model, verify_lock


def read_config(path):
    cfg = yaml.safe_load(path.read_text())
    fixed = dict(protocol="D59", sign="consolidation", model=MODEL, revision=REVISION, precision="fp32",
                 batch_size=1, image_size=518, feature_dim=1536, K=[10, 20, 40, "all"], negative_ratio=3,
                 folds=list(m8.FOLDS), seeds=list(m8.SEEDS), logreg_C=1, bootstrap_samples=1000, bootstrap_seed=0)
    if cfg != fixed:
        raise ValueError("Cấu hình khác M8 đã chốt; sửa spec trước khi đổi thiết kế.")
    return cfg


def inputs(a):
    expected = json.loads((ROOT / "configs/split_checksums.json").read_text())["data/processed/vindr_pcxr/crossfit.csv"]
    classes = signs.load_sign("consolidation")["target"]["box_classes"]
    rows = m7.cohort(a.vindr_dir, a.annotations_train, a.annotations_test, a.crossfit, expected, classes)
    manifest = m7.read_unique_csv(a.vindr_dir / "manifest.csv", ["image_id", "split"])
    annotations = {**SL.classes_by_image(a.annotations_train), **SL.classes_by_image(a.annotations_test)}
    fold_of = TC.read_folds(a.crossfit)
    plans = m8.build_plans(manifest, fold_of, annotations, classes)
    if {i for p in plans for i in p["eval_ids"]} != {r["image_id"] for r in rows}:
        raise ValueError("Tập chấm của K1 không khớp cohort M8.")
    # Include all 6,461 crossfit images in the near-duplicate audit, including other signs.
    eligible = {r["image_id"]: r for r in rows}
    audit_rows, thumbnails = [], []
    for r in manifest:
        i = r["image_id"]
        if i not in fold_of:
            continue
        im, digest = m7.read_image(a.vindr_dir / r["split"] / (i + ".png"), eligible.get(i, {}).get("png_sha256"))
        audit_rows.append(dict(image_id=i, png_sha256=digest, fold=fold_of[i], y=eligible.get(i, {}).get("y_true", 0)))
        thumbnails.append(np.asarray(im.convert("L").resize((32, 32), Image.Resampling.BILINEAR)).ravel())
    audit = k1.neardup(np.array(thumbnails), np.array([r["y"] for r in audit_rows]), np.array([r["fold"] for r in audit_rows]))
    audit["max_other"] = audit["max_other"].tolist()
    audit["pairs"] = [[audit_rows[i]["image_id"], audit_rows[j]["image_id"], corr] for i, j, corr in audit["pairs"]]
    audit["inputs"] = audit_rows
    audit["warning"] = audit["frac"] > k1.NEARDUP_WARN
    audit["threshold"] = k1.NEARDUP_R
    audit["crossfit_sha256"] = expected
    print(f"D59: {len(rows)} ảnh (211 dương + 6050 âm), 15 ô / 75 fit; đủ PNG và checksum fold đúng.", flush=True)
    print(f"Gần trùng giữa fold: {audit['n_pos_with_dup']}/{audit['n_pos']} ảnh dương; cảnh báo >5%: {audit['warning']}.", flush=True)
    return rows, plans, audit


def environment(device):
    import torch
    packages = {n: importlib.metadata.version(n) for n in ("torch", "transformers", "huggingface_hub", "numpy", "pillow")}
    return dict(python=platform.python_version(), packages=packages, device=device, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if device == "cuda" else None, precision="fp32", autocast=False,
                tf32=False, blas_threads=1)


def report(out, result, audit):
    lines = ["# M8 D59 — Rad-DINO frozen + logistic", "", "75 fit hoàn tất, 15 ô, 4 mức K và null K=20.",
             "AUROC/AP: trung bình 15 ô, bootstrap ảnh trong từng fold dùng chung cho 3 seed.", "",
             "| Nhánh | AUROC | SD | CI 95% AUROC | AP | CI 95% AP |",
             "|---|---:|---:|---|---:|---|"]
    for col, stat in result["table"].items():
        lines.append(f"| {col} | {stat['auroc']:.6f} | {stat['sd_auroc']:.6f} | {stat['auroc_ci95']} | {stat['ap']:.6f} | {stat['ap_ci95']} |")
    d = result["R20_minus_null"]
    lines += ["", f"Δ R20 − null: {d['delta']:.6f}, CI 95% {d['ci95']}; SD {d['sd_cells']:.6f}.",
              f"Bootstrap hợp lệ: {result['bootstrap']['valid']}/1000.",
              f"Δ ≥ 0,03: {d['n_folds_delta_ge_003']}/5 fold; Δ > 0: {d['n_positive_cells']}/15 ô.",
              "Có bằng chứng vượt null của nhánh R20." if d["ci95"][0] > 0 else "Chưa có bằng chứng vượt null của nhánh R20; không suy ra tương đương.",
              "", f"Gần trùng: {audit['n_pos_with_dup']}/{audit['n_pos']} ảnh dương có r > 0,98 ở fold khác.",
              "CẢNH BÁO: tỷ lệ gần trùng >5%, có nguy cơ rò rỉ theo bệnh nhân." if audit["warning"] else "Không vượt ngưỡng cảnh báo gần trùng 5%; chưa xác minh độc lập bệnh nhân.",
              "", "Chưa hoàn tất toàn bộ spec: thiếu dự đoán đối chứng K1 khớp provenance và labeled_ids.",
              "Chưa kiểm được điều kiện T-all/L-all <0,60; chưa kết luận vượt đường tắt hoặc đạt luật hiệu quả K1.",
              "Sens@90%spec dùng thêm nhãn val chọn ngưỡng; xem metrics.json từng ô (kèm đặc hiệu thực tế).",
              "Giới hạn: nhãn một bác sĩ, âm chỉ No finding; chưa xác minh trùng dữ liệu tiền huấn luyện."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def run(a):
    cfg = read_config(a.config)
    if a.prepare_model:
        print("Checkpoint:", prepare_model(a.model_dir)["revision"], a.model_dir, flush=True)
        return
    rows, plans, audit = inputs(a)
    if a.dry_run:
        if (a.model_dir / "model_lock.json").exists():
            print("Checkpoint OK:", verify_lock(a.model_dir)["revision"])
        else:
            print("Chưa có checkpoint: chạy --prepare-model.")
        print("K=all (số dương) mỗi fold:", {p["k"]: sum(p["labeled"]["all"]["y"]) for p in plans})
        print("Dry-run xong; chưa trích đặc trưng hoặc fit classifier.")
        return
    lock = verify_lock(a.model_dir)
    import torch
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA không khả dụng; kiểm driver/PyTorch hoặc chọn --device cpu.")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    env = environment(device)
    source_files = ["scripts/run_m8.py", *[f"src/drr_pipeline/{name}.py" for name in
        ("m8", "m8_io", "rad_dino_m8", "m7", "k1", "probe", "metrics", "sign_labels", "target_crossfit")]]
    identity = dict(config=cfg, env=env, model=lock, sources={p: m7.sha256(ROOT / p) for p in source_files},
        inputs={name: m7.sha256(path) for name, path in dict(manifest=a.vindr_dir / "manifest.csv",
        annotations_train=a.annotations_train, annotations_test=a.annotations_test, crossfit=a.crossfit,
        sign=ROOT / "configs/signs/consolidation.yaml").items()}, cohort=m8.fingerprint(rows), plans=m8.fingerprint(plans),
        audit_images=m8.fingerprint(audit["inputs"]), smoke_test=a.smoke_test)
    default = ROOT / "outputs/p1_m8_rad_dino_consolidation"
    out = a.out_dir or default / ("smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") if a.smoke_test else "d59_run01")
    selected = rows[:a.smoke_test] if a.smoke_test else rows
    feature_identity = dict(model=lock, env=env, adapter_sha256=identity["sources"]["src/drr_pipeline/rad_dino_m8.py"],
                            rows=m8.fingerprint(selected), feature_format=1)
    feature_dir = a.feature_dir or ROOT / "cache/features/rad_dino_m8" / m8.fingerprint(feature_identity)
    with IO.locked(out):
        IO.bind(out, identity)
        m7.write_json(out / "status.json", dict(state="running", full_spec_complete=False))
        try:
            m7.write_json(out / "plans.json", plans)
            m7.write_json(out / "cohort.json", rows)
            m7.write_json(out / "neardup.json", audit)
            m7.write_json(out / "env.json", env)
            git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
            m7.write_json(out / "provenance.json", dict(identity=identity, git_commit=git.stdout.strip(), feature_dir=str(feature_dir)))
            print(f"M8: {device}, FP32, batch=1. Đầu ra: {out}", flush=True)
            start = time.monotonic()
            features = IO.feature_chunks(feature_dir, selected, a.vindr_dir, lambda: Encoder(a.model_dir, device), feature_identity)
            extraction_seconds = time.monotonic() - start
            if a.smoke_test:
                m7.write_json(out / "smoke.json", dict(n=len(selected), feature_shape=list(features.shape), finite=True,
                            seconds=extraction_seconds, device=device, precision="fp32", feature_dir=str(feature_dir),
                            peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None))
                (out / "REPORT.md").write_text("Technical smoke only: không fit classifier, không AUROC/AP.\n")
                m7.write_json(out / "status.json", dict(state="smoke_complete", full_spec_complete=False))
                print("Smoke test OK:", out, flush=True)
                return
            cells = []
            for plan in plans:
                folder = out / f"cell_k{plan['k']}_s{plan['s']}"
                cell = IO.load_cell(folder, plan)
                if cell is None:
                    print(f"Fit ô k={plan['k']} s={plan['s']}: 4 K + null...", flush=True)
                    cell, val, fits, stats = m8.fit_cell(plan, [r["image_id"] for r in rows], features)
                    IO.save_cell(folder, plan, cell, val, fits, stats)
                cells.append(cell)
                print(f"Ô hoàn tất {len(cells)}/15", flush=True)
            print("Tổng hợp bootstrap 1000 lần...", flush=True)
            result = m8.summarize(cells)
            result["feature_stage_seconds_this_invocation"] = extraction_seconds
            result["neardup_warning"] = audit["warning"]
            m7.write_json(out / "metrics.json", result)
            report(out, result, audit)
            m7.write_json(out / "status.json", dict(state="R_and_null_complete", n_cells=15, n_fits=75, full_spec_complete=False))
            print("Hoàn tất R + null; còn đối chứng K1:", out, flush=True)
        except BaseException as error:
            m7.write_json(out / "status.json", dict(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                          error_type=type(error).__name__, full_spec_complete=False))
            raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/m8.yaml")
    ap.add_argument("--vindr-dir", type=Path, default=ROOT / "data/processed/vindr_pcxr")
    ap.add_argument("--crossfit", type=Path, default=ROOT / "data/processed/vindr_pcxr/crossfit.csv")
    ap.add_argument("--annotations-train", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_train.csv")
    ap.add_argument("--annotations-test", type=Path, default=ROOT / "data/raw/vindr-pcxr/annotations_test.csv")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "cache/models/rad_dino_m8")
    ap.add_argument("--out-dir", type=Path, help="Run mới hoặc run cũ để tiếp tục; mặc định d59_run01")
    ap.add_argument("--feature-dir", type=Path, help="Tùy chọn thư mục cache đặc trưng (kiểm provenance khi tái dùng)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--prepare-model", action="store_true")
    mode.add_argument("--smoke-test", type=int, metavar="N")
    a = ap.parse_args(argv)
    if a.smoke_test is not None and not 1 <= a.smoke_test <= 100:
        ap.error("--smoke-test cần 1..100 ảnh")
    try:
        run(a)
    except KeyboardInterrupt:
        print("Đã dừng; chạy lại cùng lệnh để tiếp tục phần đã hoàn tất.", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"DỪNG: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
