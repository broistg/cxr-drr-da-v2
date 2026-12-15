"""D59 M7 input validation and standalone metrics; no model downloads/imports."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import metrics, probe, sign_labels as SL


def sha256(path, normalize_newlines=False):
    if normalize_newlines:
        return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def read_unique_csv(path, columns):
    with open(path, newline="", encoding="utf8") as f:
        reader = csv.DictReader(f)
        if not set(columns) <= set(reader.fieldnames or []):
            raise ValueError(f"Thiếu cột {columns}: {path}")
        rows = list(reader)
    ids = [r["image_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"ID trùng trong {path}")
    if any(not i or Path(i).name != i or "\\" in i or i in {".", ".."} for i in ids):
        raise ValueError(f"ID không hợp lệ trong {path}")
    return rows


def read_image(path, expected_hash=None):
    """Validate and decode the same bytes that are hashed (no silent image changes)."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"PNG thay đổi sau kiểm tra: {path}")
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != "PNG" or im.size != (256, 256) or im.mode != "L":
            raise ValueError(f"Cần PNG L 256x256 từ prep_vindr.py: {path}")
        im.load()
        return im.convert("RGB"), digest


def cohort(vindr_dir, annotations_train, annotations_test, crossfit, expected_hash,
           classes, expected_positive=211, expected_negative=6050, n_folds=5):
    root = Path(vindr_dir)
    if sha256(crossfit, normalize_newlines=True) != expected_hash:
        raise ValueError("Checksum crossfit.csv lệch bản của nhóm; không chia lại/đổi checksum.")
    rows = read_unique_csv(root / "manifest.csv", ["image_id", "split"])
    folds = read_unique_csv(crossfit, ["image_id", "fold", "orig_split"])
    row_of = {r["image_id"]: r for r in rows}
    by_train = SL.classes_by_image(annotations_train)
    by_test = SL.classes_by_image(annotations_test)
    if set(by_train) & set(by_test):
        raise ValueError("ID annotation train/test giao nhau.")
    by_image = {**by_train, **by_test}
    roles = dict(zip(by_image, SL.sign_roles(by_image, by_image, classes)))
    eligible = {i for i, r in roles.items() if r in (SL.POSITIVE, SL.NEGATIVE)}
    if eligible - row_of.keys():
        raise ValueError(f"Manifest thiếu {len(eligible - row_of.keys())} ID đủ điều kiện.")
    fold_of = {}
    for r in folds:
        i = r["image_id"]
        f = int(r["fold"])
        if f not in range(n_folds) or i not in row_of or i not in by_image:
            raise ValueError("Fold/ID crossfit không hợp lệ hoặc thiếu trong manifest/annotation.")
        if row_of[i]["split"] != r["orig_split"]:
            raise ValueError("orig_split của crossfit không khớp manifest.")
        fold_of[i] = f
    if set(fold_of.values()) != set(range(n_folds)) or eligible - fold_of.keys():
        raise ValueError("Crossfit thiếu fold hoặc ID đủ điều kiện; không chấm tập con.")
    for r in rows:
        i, sp = r["image_id"], r["split"]
        if sp not in {"train_target", "target_val", "test"}:
            raise ValueError("Split manifest không hợp lệ.")
        if (i in by_test and sp != "test") or (i in by_train and sp == "test"):
            raise ValueError("Split manifest không khớp annotation train/test.")
    selected = []
    for i in sorted(eligible):
        sp = row_of[i]["split"]
        path = root / sp / f"{i}.png"
        _, digest = read_image(path)
        selected.append(dict(image_id=i, split=sp, fold=fold_of[i],
                             y_true=int(roles[i] == SL.POSITIVE), png_sha256=digest))
    npos = sum(r["y_true"] for r in selected)
    if (npos, len(selected) - npos) != (expected_positive, expected_negative):
        raise ValueError(f"Số nhãn lệch spec: {npos} dương / {len(selected) - npos} âm.")
    for f in range(n_folds):
        if {r["y_true"] for r in selected if r["fold"] == f} != {0, 1}:
            raise ValueError(f"Fold {f} không có đủ hai lớp.")
    return selected


def checked_scores(images, positive, negative):
    for arr in (images, positive, negative):
        arr = np.asarray(arr)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError("Embedding không hữu hạn, sai shape hoặc chuẩn bằng 0.")
        norms = np.linalg.norm(arr, axis=1)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Chuẩn embedding bằng 0 hoặc không hữu hạn.")
    scores = probe.zero_shot_scores(images, positive, negative)
    if not np.isfinite(scores).all():
        raise ValueError("Điểm zero-shot không hữu hạn.")
    return scores


def average_precision(y, scores):
    """Stepwise AP, grouping tied scores rather than depending on row order."""
    y, scores = np.asarray(y), np.asarray(scores)
    if y.sum() == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    yy, ss = y[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tp = np.cumsum(yy)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / y.sum())


def point_metrics(y, scores):
    value = metrics.auroc(y, scores)
    return dict(n=len(y), n_positive=int(np.sum(y)), n_negative=int(len(y) - np.sum(y)),
                auroc=float(value) if np.isfinite(value) else None, ap=average_precision(y, scores))


def evaluate(rows, scores, n_bootstrap=1000, seed=0):
    y = np.array([r["y_true"] for r in rows])
    scores = np.asarray(scores)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Thiếu dự đoán hoặc điểm không hữu hạn.")
    pooled = point_metrics(y, scores)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        samples.append([metrics.auroc(y[idx], scores[idx]), average_precision(y[idx], scores[idx])])
    if not samples:
        raise ValueError("Không có bootstrap hợp lệ với hai lớp.")
    ci = np.quantile(samples, [.025, .975], axis=0)
    pooled.update(auroc_ci95=ci[:, 0].tolist(), ap_ci95=ci[:, 1].tolist())
    fold = np.array([r["fold"] for r in rows])
    return dict(pooled=pooled, folds={str(f): point_metrics(y[fold == f], scores[fold == f])
                                     for f in sorted(set(fold))},
                bootstrap=dict(requested=n_bootstrap, valid=len(samples), seed=seed),
                training_seed_sd=None, comparisons_status="not_run: M1/B0/B1 predictions required",
                scope="standalone_M7_D59", full_spec_comparisons_complete=False)
