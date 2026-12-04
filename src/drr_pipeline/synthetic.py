"""Dữ liệu GIẢ để chạy thử đường ống huấn luyện (M1/M5/M5c) khi chưa có DRR thật. numpy + PIL, không cần torch.

Tạo đúng các tệp mà ``scripts/train_cls.py --sign <s> --splits ... --crossfit ...`` đọc:
  <root>/drr/cache/<profile>/<view>/<case>.npz   cache chiếu theo lớp (M, R) như generate_drr.py (dataset.py)
  <root>/source_splits.yaml                     folds + roles (như make_source_folds.py)
  <root>/target/manifest.csv, target/train_target/<id>.png   (như prep_vindr.py)
  <root>/target/crossfit.csv                    image_id, fold (như make_target_folds.py)
  <root>/target/annotations_{train,test}.csv    image_id, class_name (như VinDr-PCXR)

Ảnh giả chỉ có một "tổn thương" là đốm sáng; miền đích lệch miền nguồn (độ tương phản, nhiễu, độ mờ) để LMMD có việc làm.
KHÔNG dùng số đo trên dữ liệu này để kết luận gì: chỉ để biết mã chạy hết, ghi đúng tệp, lịch lambda đúng.
Mô phỏng nguồn ReX: không có mask phổi (lớp 1 rỗng), CT dương chỉ có tư thế dương, CT âm chỉ có tư thế thường.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from . import dataset as D


def _body(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w]).reshape(2, 1, 1)
    sx, sy = 0.38 + 0.04 * rng.random(), 0.42 + 0.04 * rng.random()
    return np.clip(1 - ((xx - 0.5) / sx) ** 2 - ((yy - 0.5) / sy) ** 2, 0, None)


def _blob(h: int, w: int, rng: np.random.Generator, r: float = 0.12) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w]).reshape(2, 1, 1)
    cy, cx = 0.35 + 0.3 * rng.random(), 0.25 + 0.5 * rng.random()
    return np.clip(1 - ((xx - cx) ** 2 + (yy - cy) ** 2) / r ** 2, 0, None)


def fake_pose(h: int, w: int, rng: np.random.Generator, lesion: bool) -> tuple:
    """(M, R) shape (3, H, W): M = chiều dài tia qua lớp (nền/cơ thể, phổi, tổn thương), R = M × mật độ."""
    M = np.zeros((3, h, w), np.float32)
    M[0] = 100 * _body(h, w, rng)
    if lesion:
        M[2] = 20 * _blob(h, w, rng)
    rho = np.stack([np.full((h, w), 1.0), np.zeros((h, w)), np.full((h, w), 2.5)])
    R = (M * rho * (1 + 0.05 * rng.standard_normal((3, h, w)))).astype(np.float32)
    return M, R


def write_source(root: Path, n_pos: int, n_neg: int, poses: int, size: int, profile: str, views, n_folds: int, seed: int) -> Dict:
    rng = np.random.default_rng(seed)
    pos = [f"train_{1000 + i}_a_1" for i in range(n_pos)]
    neg = [f"train_{2000 + i}_a_1" for i in range(n_neg)]
    empty = np.zeros((0, 3, size, size), np.float32)
    for view in views:
        for case in pos + neg:
            data = {}
            for kind in D.KINDS:
                want = (kind == "positive") == (case in pos)            # CT dương chỉ có tư thế dương, CT âm chỉ có tư thế thường
                MR = [fake_pose(size, size, rng, kind == "positive") for _ in range(poses if want else 0)]
                data[f"M_{kind}"] = np.stack([m for m, _ in MR]) if MR else empty
                data[f"R_{kind}"] = np.stack([r for _, r in MR]) if MR else empty
                data[f"rot_{kind}"] = np.zeros((len(MR), 3), np.float32)
                data[f"trans_{kind}"] = np.zeros((len(MR), 3), np.float32)
            D.save_cache(D.cache_path(root / "drr", profile, view, case), data)
    folds: Dict[int, List[str]] = {f: [] for f in range(n_folds)}
    for i, c in enumerate(pos):
        folds[i % n_folds].append(c)
    for i, c in enumerate(neg):
        folds[i % n_folds].append(c)
    roles = {**{c: "positive" for c in pos}, **{c: "negative" for c in neg}}
    spec = {"seed_note": "DỮ LIỆU GIẢ (synthetic.py), chỉ để chạy thử", "folds": folds, "roles": roles}
    (root / "source_splits.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf8")
    return spec


def write_target(root: Path, n_img: int, size: int, box_class: str, k_folds: int, seed: int) -> None:
    from PIL import Image
    rng = np.random.default_rng(seed + 1)
    tdir = root / "target"
    (tdir / "train_target").mkdir(parents=True, exist_ok=True)
    rows, ann, cf = [], [], []
    kinds = rng.choice(["positive", "negative", "other"], n_img, p=[0.35, 0.5, 0.15])
    for i, k in enumerate(kinds):
        iid = f"fake{i:04d}"
        img = 0.7 * _body(size, size, rng) + 0.15
        if k == "positive":
            img = img + 0.35 * _blob(size, size, rng)
        img = img * (0.8 + 0.2 * rng.random()) + 0.08 * rng.standard_normal(img.shape)   # lệch miền: tương phản, nhiễu
        img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(img).save(tdir / "train_target" / f"{iid}.png")
        rows.append({"image_id": iid, "split": "train_target", "role": "unlabeled_excluded"})
        ann.append({"image_id": iid, "class_name": {"positive": box_class, "negative": "No finding", "other": "Other lesion"}[k]})
        cf.append({"image_id": iid, "fold": i % k_folds})
    for name, data in (("manifest.csv", rows), ("annotations_train.csv", ann), ("crossfit.csv", cf)):
        with open(tdir / name, "w", newline="", encoding="utf8") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader(); wr.writerows(data)
    with open(tdir / "annotations_test.csv", "w", newline="", encoding="utf8") as f:
        f.write("image_id,class_name\n")


def build(root, box_class: str, n_pos: int = 8, n_neg: int = 8, poses: int = 4, size: int = 64, n_img: int = 120,
          profile: str = "moderate", views=("ap",), n_folds: int = 4, k_folds: int = 5, seed: int = 0) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_source(root, n_pos, n_neg, poses, size, profile, list(views), n_folds, seed)
    write_target(root, n_img, size, box_class, k_folds, seed)
    return root
