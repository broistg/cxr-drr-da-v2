"""Atomic artifacts, resumable feature chunks and completed cells for M8."""
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from . import m7, m8


@contextmanager
def locked(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Đang có tiến trình khác dùng {directory}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def bind(directory, identity):
    path = Path(directory) / "identity.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError(f"Dữ liệu/cấu hình/môi trường đã đổi; dùng thư mục run/cache mới: {directory}")
    else:
        # Refuse to bless pre-existing artifacts without provenance.
        if any(p.name != ".run.lock" for p in Path(directory).iterdir()):
            raise ValueError(f"Thư mục có dữ liệu nhưng thiếu identity.json: {directory}")
        m7.write_json(path, identity)


def save_npz(path, **arrays):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, **arrays)
    temp.replace(path)


def feature_chunks(directory, rows, image_root, encoder_factory, identity, chunk_size=100):
    """Completed chunks are validated by hash and IDs; only unfinished chunks are recomputed."""
    directory = Path(directory)
    with locked(directory):
        bind(directory, dict(identity=identity, chunk_size=chunk_size, rows=rows))
        encoder, blocks = None, []
        start = time.monotonic()
        for offset in range(0, len(rows), chunk_size):
            batch = rows[offset:offset + chunk_size]
            ids = [r["image_id"] for r in batch]
            path = directory / f"chunk_{offset:06d}.npz"
            meta = path.with_suffix(".json")
            if meta.exists():
                if m7.sha256(path) != json.loads(meta.read_text())["sha256"]:
                    raise ValueError(f"Cache hỏng: {path}; chuyển cặp .npz/.json của lô hỏng ra ngoài rồi chạy lại.")
                with np.load(path, allow_pickle=False) as data:
                    if data["ids"].tolist() != ids:
                        raise ValueError("ID cache không khớp.")
                    x = m8.checked_features(data["features"])
                    if x.shape != (len(batch), 1536):
                        raise ValueError("Kích thước cache Rad-DINO sai.")
            else:
                if encoder is None:
                    encoder = encoder_factory()
                vectors = []
                for row in batch:
                    im, _ = m7.read_image(Path(image_root) / row["split"] / (row["image_id"] + ".png"), row["png_sha256"])
                    vectors.append(encoder.encode(im))
                x = m8.checked_features(np.concatenate(vectors))
                if x.shape != (len(batch), 1536):
                    raise ValueError("Kích thước đặc trưng Rad-DINO sai.")
                save_npz(path, ids=np.array(ids), features=x)
                m7.write_json(meta, dict(sha256=m7.sha256(path)))
            blocks.append(x)
            print(f"Đặc trưng sẵn sàng {offset + len(batch)}/{len(rows)}; {time.monotonic()-start:.1f}s", flush=True)
        return np.concatenate(blocks)


def write_predictions(path, ids, labels, scores):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label", *m8.COLUMNS])
        writer.writerows([i, int(y), *[repr(float(scores[c][n])) for c in m8.COLUMNS]]
                         for n, (i, y) in enumerate(zip(ids, labels)))
    temp.replace(path)


def save_cell(directory, plan, cell, val_scores, fits, stats):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_predictions(directory / "predictions.csv", cell["ids"], cell["y"], cell["scores"])
    write_predictions(directory / "val_predictions.csv", plan["val_ids"], plan["y_val"], val_scores)
    save_npz(directory / "classifiers.npz", **{c + "__" + key: np.asarray(value) for c, fit in fits.items() for key, value in fit.items()})
    m7.write_json(directory / "plan.json", plan)
    m7.write_json(directory / "metrics.json", dict(target_fold=plan["k"], seed=plan["s"],
                  labeled_ids={K: v["ids"] for K, v in plan["labeled"].items()}, **stats))
    files = ("predictions.csv", "val_predictions.csv", "classifiers.npz", "plan.json", "metrics.json")
    m7.write_json(directory / "complete.json", {p: m7.sha256(directory / p) for p in files})


def load_cell(directory, plan):
    directory = Path(directory)
    marker = directory / "complete.json"
    if not marker.exists():
        return None
    hashes = json.loads(marker.read_text())
    expected = {"predictions.csv", "val_predictions.csv", "classifiers.npz", "plan.json", "metrics.json"}
    if set(hashes) != expected or any(m7.sha256(directory / p) != digest for p, digest in hashes.items()):
        raise ValueError(f"Ô hoàn tất đã bị thay đổi: {directory}")
    if json.loads((directory / "plan.json").read_text()) != plan:
        raise ValueError("Plan của ô cũ khác cấu hình hiện tại.")
    rows = m7.read_unique_csv(directory / "predictions.csv", ["image_id", "label", *m8.COLUMNS])
    if [r["image_id"] for r in rows] != plan["eval_ids"] or [int(r["label"]) for r in rows] != plan["y_eval"]:
        raise ValueError("Dự đoán cũ không khớp ID/nhãn đánh giá.")
    return dict(k=plan["k"], s=plan["s"], ids=np.array(plan["eval_ids"]), y=np.array(plan["y_eval"]),
                scores={c: np.array([float(r[c]) for r in rows]) for c in m8.COLUMNS})
