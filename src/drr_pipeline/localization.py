"""Helpers to ask whether a class-activation map (CAM) points at the lesion (numpy only).

Two ground truths: DRR holdout pixel labels (known exactly) and VinDr-PCXR boxes (original-pixel coordinates; the PNGs were
padded to a square, centred, then resized: see cxr_prep.pad_square / prep_vindr.py).
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


def map_box_to_square(box: Sequence[float], rows: int, cols: int, size: int = 256) -> Tuple[int, int, int, int]:
    """(xmin, ymin, xmax, ymax) in the original image -> pixel box in the size x size padded image (half-open)."""
    s = max(rows, cols)
    x0, y0 = (s - cols) // 2, (s - rows) // 2
    k = size / s
    xmin, ymin, xmax, ymax = box
    out = [(xmin + x0) * k, (ymin + y0) * k, (xmax + x0) * k, (ymax + y0) * k]
    xa, ya = int(np.floor(max(0, min(size, out[0])))), int(np.floor(max(0, min(size, out[1]))))
    xb, yb = int(np.ceil(max(0, min(size, out[2])))), int(np.ceil(max(0, min(size, out[3]))))
    return xa, ya, xb, yb


def boxes_mask(boxes: Iterable[Tuple[int, int, int, int]], size: int = 256) -> np.ndarray:
    m = np.zeros((size, size), bool)
    for xa, ya, xb, yb in boxes:
        m[ya:yb, xa:xb] = True
    return m


def normalize_cam(cam: np.ndarray, region: Optional[np.ndarray] = None) -> np.ndarray:
    """Non-negative map summing to 1 (inside `region` if given; zero outside)."""
    c = np.clip(np.asarray(cam, dtype=np.float64), 0, None)
    if region is not None:
        c = c * region
    t = c.sum()
    return c / t if t > 0 else c


def pointing_hit(cam: np.ndarray, mask: np.ndarray, region: Optional[np.ndarray] = None) -> Optional[bool]:
    """True if the strongest CAM pixel (inside `region`) lies in the ground-truth mask; None if the mask is empty."""
    m = mask if region is None else (mask & region)
    if not m.any():
        return None
    c = np.asarray(cam, dtype=np.float64)
    if region is not None:
        c = np.where(region, c, -np.inf)
    return bool(m.flat[int(np.argmax(c))])


def enrichment(cam: np.ndarray, mask: np.ndarray, region: Optional[np.ndarray] = None) -> float:
    """(share of CAM mass inside the mask) / (share of the area that is mask). 1 = no better than uniform, >1 = concentrated
    on the lesion. Within `region` if given (e.g. the lung footprint). nan if the mask is empty or covers the whole region."""
    reg = np.ones(mask.shape, bool) if region is None else region
    m = mask & reg
    area = m.sum() / max(1, reg.sum())
    if m.sum() == 0 or area >= 1:
        return float("nan")
    c = normalize_cam(cam, reg)
    return float(c[m].sum() / area)


def center_prior(size: int = 256, sigma_frac: float = 0.25) -> np.ndarray:
    """Fixed centred Gaussian blob: the 'lesions are usually central' baseline a CAM has to beat."""
    y, x = np.mgrid[0:size, 0:size].astype(float)
    c = (size - 1) / 2
    return np.exp(-(((x - c) ** 2 + (y - c) ** 2) / (2 * (sigma_frac * size) ** 2)))


# ---- P1-T5: định vị bằng bản đồ xác suất của U-Net (numpy) -------------------------------------------------------------------
def rate_ci(hits) -> dict:
    """{n, rate, ci95_halfwidth} của danh sách True/False/None (None bị bỏ); CI chuẩn xấp xỉ, đơn vị là ảnh."""
    h = [x for x in hits if x is not None]
    n = len(h)
    p = float(np.mean(h)) if n else float("nan")
    return {"n": n, "rate": p, "ci95_halfwidth": float(1.96 * np.sqrt(p * (1 - p) / n)) if n else float("nan")}


def topk_score(prob: np.ndarray, frac: float = 0.01) -> float:
    """Trung bình k pixel có xác suất lớn nhất (k = frac * số pixel, tối thiểu 1): điểm phát hiện của mô hình phân vùng (P1-T5)."""
    v = np.sort(np.asarray(prob, dtype=np.float64).ravel())
    k = max(1, int(round(frac * v.size)))
    return float(v[-k:].mean())


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice của hai mask bool; 1.0 khi cả hai rỗng."""
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2.0 * (p & g).sum() / s)


def largest_component_box(prob: np.ndarray, thr: float):
    """Hộp bao (xmin, ymin, xmax, ymax; nửa mở) của thành phần liên thông (8 láng giềng) lớn nhất của prob > thr; None nếu không có."""
    from scipy import ndimage
    lab, n = ndimage.label(np.asarray(prob) > thr, structure=np.ones((3, 3), int))
    if n == 0:
        return None
    sizes = ndimage.sum(np.ones(lab.shape), lab, index=np.arange(1, n + 1))
    ys, xs = np.where(lab == 1 + int(np.argmax(sizes)))
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def box_iou(a, b) -> float:
    """IoU của hai hộp (xmin, ymin, xmax, ymax) nửa mở."""
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def best_iou(pred_box, gt_boxes) -> float:
    """IoU lớn nhất giữa hộp dự đoán và các hộp thật; 0 nếu không có hộp dự đoán."""
    return 0.0 if pred_box is None or not gt_boxes else max(box_iou(pred_box, g) for g in gt_boxes)


def best_dice_threshold(probs, masks, thrs=tuple(np.round(np.arange(0.1, 0.95, 0.1), 2))):
    """(ngưỡng, Dice trung bình theo ảnh) cực đại trên các cặp (prob, mask); dùng source_val (không dùng ảnh đích)."""
    best = (float(thrs[0]), -1.0)
    for t in thrs:
        d = float(np.mean([dice(p > t, m > 0) for p, m in zip(probs, masks)])) if len(probs) else float("nan")
        if d > best[1]:
            best = (float(t), d)
    return best


def localize_rows(maps, rows, boxes_by_id, thr: float, size: int = 256):
    """Chấm định vị từng ảnh dương VinDr có hộp (P1-T5). `maps` (N, size, size) xác suất cùng thứ tự `rows` (dòng manifest có image_id, rows,
    cols); `boxes_by_id` image_id -> [hộp (xmin, ymin, xmax, ymax) gốc] đã lọc đúng lớp. Ảnh không có hộp bị bỏ. Trả list dict:
    hit (điểm cực đại trong hộp, giới hạn ở vùng ảnh thật không tính phần đệm), hit_center (cùng phép thử với đốm giữa ảnh cố định),
    chance (tỉ lệ diện tích hộp/vùng ảnh), enrichment (tỉ lệ khối lượng xác suất trong hộp / tỉ lệ diện tích hộp; 1 = như đều; chỉ số phụ chịu được hộp nhỏ) và enrichment_center (cùng phép đo cho đốm giữa ảnh), iou (hộp bao của thành phần liên thông lớn nhất ở ngưỡng thr so với hộp thật gần nhất)."""
    blob, out = center_prior(size), []
    for p, r in zip(maps, rows):
        bl = boxes_by_id.get(r["image_id"], [])
        if not bl:
            continue
        nr, nc = int(r["rows"]), int(r["cols"])
        gt = [map_box_to_square(b, nr, nc, size) for b in bl]
        mask = boxes_mask(gt, size)
        region = boxes_mask([map_box_to_square((0, 0, nc, nr), nr, nc, size)], size)
        if not (mask & region).any():
            continue
        y, x = np.unravel_index(int(np.argmax(np.where(region, p, -np.inf))), p.shape)
        out.append({"image_id": r["image_id"], "hit": pointing_hit(p, mask, region), "hit_center": pointing_hit(np.where(region, blob, 0), mask, region),
                    "chance": float((mask & region).sum() / max(1, region.sum())),
                    "enrichment": enrichment(p, mask, region), "enrichment_center": enrichment(blob, mask, region),
                    "iou": best_iou(largest_component_box(p, thr), gt), "peak_x": int(x), "peak_y": int(y), "n_boxes": len(gt)})
    return out


def summarize_localization(per_image) -> dict:
    """Tóm tắt `localize_rows`: pointing game (mô hình và đốm giữa), mức ngẫu nhiên, IoU trung bình và tỉ lệ IoU >= 0,5."""
    if not per_image:
        return {"n_images": 0}
    iou = np.array([d["iou"] for d in per_image])
    return {"n_images": len(per_image), "pointing": rate_ci([d["hit"] for d in per_image]),
            "pointing_center_blob": rate_ci([d["hit_center"] for d in per_image]),
            "pointing_chance_area_fraction": float(np.mean([d["chance"] for d in per_image])),
            "enrichment_median": float(np.nanmedian([d["enrichment"] for d in per_image])), "enrichment_gt1": float(np.nanmean([d["enrichment"] > 1 for d in per_image])),
            "iou_mean": float(iou.mean()), "iou_ge_0.5": float((iou >= 0.5).mean())}
