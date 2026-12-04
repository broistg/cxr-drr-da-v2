"""Mask giả tràn khí màng phổi 3D từ CT (thuần numpy/scipy, không cần GPU).

PTX = khoang màng phổi ∩ (HU < ngưỡng) ∖ phổi ∖ đường thở/thực quản/dạ dày, lọc thành phần liên thông theo tiếp xúc thành ngực.

  1. cơ thể: HU > body.hu, thành phần lớn nhất, lấp lỗ từng lát;
  2. lồng sườn: mỗi lát trục, bán kính trong cùng của xương theo từng góc (bỏ cụm xương nhỏ, lọc trung vị theo góc và z);
     lát có xương phủ ít góc thì coi là ngoài lồng ngực;
  3. trung thất: mô mềm trong lồng sườn, mở hình thái, giữ thành phần chạm dải giữa, lấp lỗ từng lát (khí khí quản/thực quản
     bị mô mềm bao quanh nằm trong đó); khoang màng phổi = lồng sườn ∖ trung thất; đường giữa = trọng tâm x của trung thất;
  4. khí trong lồng ngực: thành phần khí (sau khi ăn mòn để cắt cầu nối thể tích từng phần) đủ lớn và lên tới phần trên
     lồng ngực (phổi; dạ dày/đại tràng không lên tới đó);
  5. ứng viên = khí trong lồng ngực ∩ HU < candidate.air_hu ∖ phổi ∖ cơ quan loại trừ. Phổi lấy từ TotalSegmentator nếu có,
     không thì theo kết cấu: nhu mô có trung bình cục bộ cao hơn khí và có mạch máu trong bán kính nhỏ;
  6. thành phần ứng viên giữ lại nếu đủ thể tích và có tỉ lệ voxel nằm trong dải sát thành trong lồng sườn đủ lớn;
     nhãn 1 = phải, 2 = trái theo vị trí so với đường giữa của từng lát.

Trục mảng (phải->trái, trước->sau, chân->đầu), spacing (sx, sy, sz) mm, theo ctrate_geometry.py. Hướng trái/phải của CT-RATE mới
kiểm bằng mắt trên 2 ca (docs/RUNBOOK_P1_NEG.md). Mọi ngưỡng đọc từ configs/masks/pneumothorax.yaml; chưa hiệu chỉnh trên ReX 2g.
Hạn chế biết trước: bóng khí/bulla sát màng phổi, khí phế thũng nặng (nhu mô gần -950 HU), tràn khí trung thất sát màng phổi,
tràn khí rất mỏng (< ~2 voxel lưới tính) sẽ sai hoặc mất.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "masks" / "pneumothorax.yaml"


def load_config(path=None) -> dict:
    import yaml
    return yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf8"))


# ---------------------------------------------------------------- lưới

def config_sha(params: Mapping, lung_sources: Sequence[str]) -> str:
    """Mã cấu hình của một lần chạy: băm tham số ĐÃ PHÂN TÍCH (đổi chú thích trong yaml không làm tính lại) + các nguồn phổi."""
    import hashlib
    import json
    blob = json.dumps(params, sort_keys=True, ensure_ascii=True) + "|" + ",".join(lung_sources)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()[:12]


def _resample_axis(vol: np.ndarray, axis: int, n_out: int) -> np.ndarray:
    """Nội suy tuyến tính dọc một trục, căn theo tâm voxel."""
    n_in = vol.shape[axis]
    if n_in == n_out:
        return vol
    x = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
    x = np.clip(x, 0, n_in - 1)
    i0 = np.floor(x).astype(int)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w = (x - i0).astype(np.float32)
    shape = [1] * vol.ndim
    shape[axis] = n_out
    w = w.reshape(shape)
    return np.take(vol, i0, axis=axis) * (1 - w) + np.take(vol, i1, axis=axis) * w


def work_shape(shape: Sequence[int], spacing: Sequence[float], target_mm: float):
    out = tuple(max(1, int(round(n * s / target_mm))) for n, s in zip(shape, spacing))
    sp = tuple(n * s / m for n, s, m in zip(shape, spacing, out))
    return out, sp


def resample(vol: np.ndarray, shape_out: Sequence[int]) -> np.ndarray:
    out = vol.astype(np.float32, copy=False)
    for ax, n in enumerate(shape_out):
        out = _resample_axis(out, ax, n)
    return out


def upsample_labels(lab: np.ndarray, shape_out: Sequence[int]) -> np.ndarray:
    """Nearest về lưới gốc (căn theo tâm voxel, khớp _resample_axis)."""
    idx = [np.minimum(((np.arange(n) + 0.5) * m / n).astype(int), m - 1) for n, m in zip(shape_out, lab.shape)]
    return lab[np.ix_(*idx)]


def downsample_mask(mask: np.ndarray, shape_out: Sequence[int]) -> np.ndarray:
    """Mask bool -> lưới tính bằng lấy mẫu gần nhất tại tâm voxel (rẻ; nội suy float trên lưới gốc tốn hàng chục giây/cơ quan)."""
    idx = [np.minimum(((np.arange(m) + 0.5) * n / m).astype(int), n - 1) for n, m in zip(mask.shape, shape_out)]
    return np.asarray(mask)[np.ix_(*idx)] > 0


def _ball(radius_mm: float, spacing: Sequence[float]) -> np.ndarray:
    r = [max(0, int(np.floor(radius_mm / s))) for s in spacing]
    g = np.ogrid[tuple(slice(-k, k + 1) for k in r)]
    d = sum((gi * s / max(radius_mm, 1e-6)) ** 2 for gi, s in zip(g, spacing))
    return d <= 1.0


# ---------------------------------------------------------------- các bước

def body_mask(hu: np.ndarray, p: Mapping) -> np.ndarray:
    b = hu > p["body"]["hu"]
    lab, n = ndi.label(b)
    if n == 0:
        return b
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    b = lab == sizes.argmax()
    for z in range(b.shape[2]):
        b[:, :, z] = ndi.binary_fill_holes(b[:, :, z])
    return b


def _drop_small(mask: np.ndarray, min_vox: int) -> np.ndarray:
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_vox
    keep[0] = False
    return keep[lab]


def _circ_fill(r: np.ndarray) -> np.ndarray:
    ok = np.isfinite(r)
    n = len(r)
    idx = np.arange(n)
    return np.interp(idx, idx[ok], r[ok], period=n)


def cage_interior(hu: np.ndarray, body: np.ndarray, spacing: Sequence[float], p: Mapping,
                  info: Optional[dict] = None):
    """(bên trong lồng sườn, lát hợp lệ, tâm lát mm (nz,2))."""
    c = p["cage"]
    sx, sy, sz = spacing
    vox_ml = sx * sy * sz / 1000.0
    bone = (hu > c["bone_hu"]) & body
    bone = _drop_small(bone, int(np.ceil(c["min_bone_component_ml"] / vox_ml)))
    nx, ny, nz = hu.shape
    nb = int(c["n_angle_bins"])
    R = np.full((nz, nb), np.nan)
    valid = np.zeros(nz, bool)
    centers = np.zeros((nz, 2))
    gx = (np.arange(nx) + 0.5) * sx
    gy = (np.arange(ny) + 0.5) * sy
    for z in range(nz):
        xs, ys = np.nonzero(bone[:, :, z])
        if len(xs) < 10:
            continue
        cx = 0.5 * (gx[xs].min() + gx[xs].max())
        cy = 0.5 * (gy[ys].min() + gy[ys].max())
        centers[z] = cx, cy
        dx, dy = gx[xs] - cx, gy[ys] - cy
        r = np.hypot(dx, dy)
        th = np.arctan2(dy, dx)
        sel = r >= c["r_min_mm"]
        if not sel.any():
            continue
        bins = ((th[sel] + np.pi) / (2 * np.pi) * nb).astype(int) % nb
        rin = np.full(nb, np.inf)
        np.minimum.at(rin, bins, r[sel])
        rin[~np.isfinite(rin)] = np.nan
        if np.isfinite(rin).mean() < c["min_angle_coverage"]:
            continue
        rin = _circ_fill(rin)
        k = int(c["angle_median_bins"])
        if k > 1:
            rin = ndi.median_filter(rin, size=k, mode="wrap")
        R[z], valid[z] = rin, True
    zs = np.nonzero(valid)[0]
    if c.get("fill_z_gaps", True) and len(zs) >= 2:
        # lát nằm giữa hai lát hợp lệ nhưng ít xương (khe liên sườn chéo) -> nội suy bán kính và tâm theo z;
        # không có bước này lồng sườn vỡ thành lát rời và phổi bị chia thành nhiều khối (ca thật đầu tiên, 2026-11-29)
        allz = np.arange(zs[0], zs[-1] + 1)
        R[allz] = np.stack([np.interp(allz, zs, R[zs, b]) for b in range(nb)], axis=1)
        centers[allz] = np.stack([np.interp(allz, zs, centers[zs, k]) for k in range(2)], axis=1)
        valid[allz] = True
        zs = allz
    n_ext = 0
    ext_cov, ext_mm = c.get("extend_min_coverage"), float(c.get("extend_max_mm") or 0)
    if ext_cov is not None and ext_mm > 0 and len(zs):
        # kéo dài xuống dưới lát hợp lệ thấp nhất (góc sườn hoành): lát vẫn còn sườn sau-bên nhưng phủ < min_angle_coverage.
        # Tâm lấy từ lát trên (tâm hộp bao của xương lệch khi chỉ còn sườn sau); góc thiếu xương lấy bán kính lát trên;
        # bán kính không được lớn hơn lát trên (lồng ngực thu hẹp dần xuống dưới, tránh xương cánh tay làm phình khoang).
        # Không có bước này góc sườn hoành bị cắt khỏi khoang (2 ca ReX 2g thật; 2026-11-29).
        z = int(zs[0]) - 1
        while z >= 0 and (zs[0] - z) * sz <= ext_mm:
            xs, ys = np.nonzero(bone[:, :, z])
            if len(xs) < 10:
                break
            cx, cy = centers[z + 1]
            r = np.hypot(gx[xs] - cx, gy[ys] - cy)
            th = np.arctan2(gy[ys] - cy, gx[xs] - cx)
            sel = r >= c["r_min_mm"]
            rin = np.full(nb, np.inf)
            np.minimum.at(rin, ((th[sel] + np.pi) / (2 * np.pi) * nb).astype(int) % nb, r[sel])
            rin[~np.isfinite(rin)] = np.nan
            if np.isfinite(rin).mean() < ext_cov:
                break
            rin = np.fmin(rin, R[z + 1])
            k = int(c["angle_median_bins"])
            if k > 1:
                rin = ndi.median_filter(rin, size=k, mode="wrap")
            R[z], valid[z], centers[z] = np.minimum(rin, R[z + 1]), True, (cx, cy)
            n_ext += 1
            z -= 1
        zs = np.nonzero(valid)[0]
    if info is not None:
        info["cage_extended_slices"] = n_ext
    if len(zs) and int(c["z_median_slices"]) > 1:
        R[zs] = ndi.median_filter(R[zs], size=(int(c["z_median_slices"]), 1), mode="nearest")
        centers[zs] = ndi.median_filter(centers[zs], size=(int(c["z_median_slices"]), 1), mode="nearest")
    inside = np.zeros(hu.shape, bool)
    bc = (np.arange(nb) + 0.5) / nb * 2 * np.pi - np.pi
    for z in zs:
        cx, cy = centers[z]
        dx, dy = gx[:, None] - cx, gy[None, :] - cy
        r = np.hypot(dx, dy)
        lim = np.interp(np.arctan2(dy, dx), bc, R[z], period=2 * np.pi) - c["margin_mm"]
        inside[:, :, z] = r < lim
    return inside & body, valid, centers


def mediastinum_mask(hu, cavity, centers, valid, spacing, p) -> np.ndarray:
    m = p["mediastinum"]
    soft = (hu > m["soft_hu"]) & cavity
    soft = ndi.binary_opening(soft, structure=_ball(m["open_mm"], spacing))
    lab, n = ndi.label(soft)
    if n == 0:
        return soft
    gx = (np.arange(hu.shape[0]) + 0.5) * spacing[0]
    band = np.zeros(hu.shape, bool)
    for z in np.nonzero(valid)[0]:
        band[np.abs(gx - centers[z, 0]) < m["midline_band_mm"], :, z] = True
    ids = np.unique(lab[band & soft])
    med = np.isin(lab, ids[ids > 0])
    for z in range(med.shape[2]):
        med[:, :, z] = ndi.binary_fill_holes(med[:, :, z])
    return med & cavity


def midline(med: np.ndarray, centers: np.ndarray, valid: np.ndarray, spacing) -> np.ndarray:
    """x đường giữa (mm) từng lát: trọng tâm x của trung thất, không có thì tâm lồng sườn."""
    gx = (np.arange(med.shape[0]) + 0.5) * spacing[0]
    out = centers[:, 0].copy()
    cnt = med.sum(axis=(0, 1))
    sx = (med.sum(axis=1) * gx[:, None]).sum(axis=0)
    has = cnt > 0
    out[has] = sx[has] / cnt[has]
    if valid.any() and not has.all():
        zs = np.nonzero(has | valid)[0]
        out = np.interp(np.arange(len(out)), zs, out[zs])
    return out


def thoracic_air(hu, pleural, cavity_valid, spacing, p) -> np.ndarray:
    t = p["thoracic_air"]
    air = (hu < t["hu"]) & pleural
    core = ndi.binary_erosion(air, iterations=int(t["erode_vox"])) if t["erode_vox"] else air
    lab, n = ndi.label(core)
    if n == 0:
        return np.zeros_like(air)
    zs = np.nonzero(cavity_valid)[0]
    z_top = zs.min() + t["top_frac"] * (zs.max() - zs.min()) if len(zs) else 0
    vox_ml = float(np.prod(spacing)) / 1000.0
    sizes = np.bincount(lab.ravel())
    zmax = ndi.maximum(_zindex(hu.shape), lab, np.arange(n + 1))
    keep = (sizes * vox_ml >= t["min_volume_ml"]) & (np.asarray(zmax) >= z_top)
    keep[0] = False
    kept = keep[lab]
    # dựng lại phần bị ăn mòn: thành phần khí gốc chạm lõi được giữ
    lab2, _ = ndi.label(air)
    ids = np.unique(lab2[kept])
    return np.isin(lab2, ids[ids > 0])


def _zindex(shape):
    return np.broadcast_to(np.arange(shape[2], dtype=np.int32)[None, None, :], shape)


def lung_from_texture(hu, tair, spacing, p) -> np.ndarray:
    """Nhu mô phổi theo kết cấu, chỉ xét trong khí lồng ngực (thành ngực/trung thất không được tính là mạch máu):
    trung bình cục bộ CHỈ trên voxel khí (HU < thoracic_air.hu) >= air_mean_hu, HOẶC cách mạch máu <= vessel_radius_mm;
    mạch máu = voxel HU > vessel_max_hu nằm trong lỗ của khối khí lồng ngực (lấp lỗ từng lát)."""
    l = p["lung"]
    air = (hu < p["thoracic_air"]["hu"]).astype(np.float32)
    fp = _ball(l["air_mean_mm"], spacing).astype(np.float32)
    s = ndi.convolve(hu.astype(np.float32) * air, fp, mode="nearest")
    n = ndi.convolve(air, fp, mode="nearest")
    mean = np.where(n > 0, s / np.maximum(n, 1e-6), 0.0)
    lung = tair & (mean >= l["air_mean_hu"])
    if l.get("vessel_max_hu") is not None:
        filled = np.zeros_like(tair)
        for z in range(tair.shape[2]):
            filled[:, :, z] = ndi.binary_fill_holes(tair[:, :, z])
        vessel = filled & ~tair & (hu > l["vessel_max_hu"])
        if vessel.any():
            lung |= tair & ndi.binary_dilation(vessel, structure=_ball(l["vessel_radius_mm"], spacing))
    return lung


def filter_components(cand, cavity, spacing, p):
    """Giữ thành phần đủ thể tích có tỉ lệ BỀ MẶT nằm trong dải wall_band_mm sát thành trong lồng sườn đủ lớn
    (bề mặt thay vì thể tích để tràn khí dày và mỏng được đối xử như nhau; bóng khí giữa phổi có tỉ lệ 0)."""
    c = p["components"]
    if c["open_vox"]:
        cand = ndi.binary_opening(cand, iterations=int(c["open_vox"]))
    vox_ml = float(np.prod(spacing)) / 1000.0
    band_mm = c["wall_band_mm"] + c.get("wall_band_extra_vox", 0) * min(spacing)
    wall = cavity & ~ndi.binary_erosion(cavity, structure=_ball(band_mm, spacing))
    surf = cand & ~ndi.binary_erosion(cand)
    lab, n = ndi.label(cand, structure=np.ones((3, 3, 3)))
    out = np.zeros(cand.shape, bool)
    comps = []
    if n == 0:
        return out, comps
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    nsurf = np.bincount(lab[surf], minlength=n + 1)
    contact = np.bincount(lab[surf & wall], minlength=n + 1)
    for i in range(1, n + 1):
        ml = sizes[i] * vox_ml
        frac = contact[i] / max(nsurf[i], 1)
        why = None
        if ml < c["min_volume_ml"]:
            why = "small"
        elif frac < c["min_wall_contact_frac"]:
            why = "no_wall_contact"
        comps.append({"volume_ml": round(float(ml), 3), "wall_contact_frac": round(float(frac), 3), "rejected": why})
        if why is None:
            out |= lab == i
    return out, comps


def regrow(ptx, hu, allowed, spacing, p):
    """Mọc lại tối đa grow_mm vào voxel HU < grow_hu trong vùng cho phép (bù viền bị ăn do lọc trung bình/thể tích từng phần)."""
    c = p["components"]
    it = int(round(c.get("grow_mm", 0) / min(spacing)))
    if it <= 0 or not ptx.any():
        return ptx
    return ndi.binary_dilation(ptx, iterations=it, mask=allowed & (hu < c["grow_hu"])) | ptx


# ---------------------------------------------------------------- toàn bộ

def segment(hu: np.ndarray, spacing: Sequence[float], params: Optional[Mapping] = None,
            organs: Optional[Dict[str, np.ndarray]] = None, stages: Optional[dict] = None) -> tuple[np.ndarray, dict]:
    """Trả (nhãn uint8 trên lưới gốc: 0 nền, output.right, output.left; chẩn đoán).

    organs: {tên: mask bool lưới gốc} từ TotalSegmentator (tuỳ chọn): các tên trong lung.totalseg_lung là phổi,
    các tên trong exclude_organs bị trừ. Không có thì phổi theo kết cấu và chỉ dựa vào trung thất/khí trong lồng ngực.
    """
    p = params or load_config()
    shape0 = hu.shape
    wshape, wsp = work_shape(shape0, spacing, p["work_spacing_mm"])
    h = hu.astype(np.float32)
    if p.get("smooth_sigma_mm"):
        h = ndi.gaussian_filter(h, [p["smooth_sigma_mm"] / s for s in spacing])
    h = resample(h, wshape)

    body = body_mask(h, p)
    cinfo: dict = {}
    cavity, valid, centers = cage_interior(h, body, wsp, p, cinfo)
    med = mediastinum_mask(h, cavity, centers, valid, wsp, p)
    pleural = cavity & ~med
    mid = midline(med, centers, valid, wsp)
    src = p["lung"]["source"]
    if src not in ("hu", "totalseg", "ts_envelope"):
        raise ValueError(f"lung.source không hợp lệ: {src}")
    ts_lung = None
    if src in ("totalseg", "ts_envelope"):
        names = p["lung"]["totalseg_lung"]
        miss = [n for n in names if not organs or n not in organs]
        if miss:
            raise ValueError(f"lung.source = {src} nhưng thiếu mask: {miss}")
        ts_lung = np.zeros(wshape, bool)
        for n in names:
            ts_lung |= downsample_mask(organs[n], wshape)
    excl = np.zeros(wshape, bool)
    used = []
    for n in p.get("exclude_organs") or []:
        if organs and n in organs:
            excl |= downsample_mask(organs[n], wshape)
            used.append(n)

    if src == "ts_envelope":
        env = ts_lung
        if p["lung"].get("envelope_margin_mm"):
            env = ndi.binary_dilation(env, structure=_ball(p["lung"]["envelope_margin_mm"], wsp))
        tair = env & (h < p["thoracic_air"]["hu"]) & body & ~med & ~excl
    else:
        tair = thoracic_air(h, pleural, valid, wsp, p)
    if src == "totalseg":
        lung = ts_lung
        if p["lung"]["totalseg_margin_mm"]:
            lung = ndi.binary_dilation(lung, structure=_ball(p["lung"]["totalseg_margin_mm"], wsp))
    else:
        lung = lung_from_texture(h, tair, wsp, p)

    cand = tair & (h < p["candidate"]["air_hu"]) & ~lung & ~excl
    ptx, comps = filter_components(cand, cavity, wsp, p)
    ptx = regrow(ptx, h, tair & ~excl, wsp, p)

    gx = (np.arange(wshape[0]) + 0.5) * wsp[0]
    left = gx[:, None, None] > mid[None, None, :]           # trục 0 tăng = sang trái bệnh nhân
    o = p["output"]
    lab = np.zeros(wshape, np.uint8)
    lab[ptx & ~left] = o["right"]
    lab[ptx & left] = o["left"]
    out = upsample_labels(lab, shape0)
    if stages is not None:                                   # chẩn đoán: các bước trên lưới tính
        stages.update(hu=h, body=body, cavity=cavity, valid=valid, centers=centers, mediastinum=med, pleural=pleural,
                      thoracic_air=tair, lung=lung, excluded=excl, candidate=cand, ptx=ptx, work_spacing=wsp)

    vml = float(np.prod(spacing)) / 1000.0
    diag = {
        "work_shape": list(wshape), "work_spacing_mm": [round(s, 4) for s in wsp],
        "cage_valid_slices": int(valid.sum()), "cage_extended_slices": cinfo.get("cage_extended_slices", 0),
        "cavity_ml": round(float(cavity.sum() * np.prod(wsp) / 1000), 1),
        "mediastinum_ml": round(float(med.sum() * np.prod(wsp) / 1000), 1),
        "thoracic_air_ml": round(float(tair.sum() * np.prod(wsp) / 1000), 1),
        "candidate_ml": round(float(cand.sum() * np.prod(wsp) / 1000), 2),
        "lung_source": p["lung"]["source"], "excluded_organs": used,
        "right_ml": round(float((out == o["right"]).sum() * vml), 3),
        "left_ml": round(float((out == o["left"]).sum() * vml), 3),
        "components": comps,
    }
    return out, diag
