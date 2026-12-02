import numpy as np
import pytest

from drr_pipeline import dataset as D
from drr_pipeline import seg_data as SD
from drr_pipeline import train_data as T

H = W = 32
W3, THR = [1.0, 1.0, 1.0], [0.0]
ROLES = {"c1": "positive", "c2": "negative"}


def _poses(n, rng, lesion, hu_left=0.0, hu_right=-800.0):
    M = np.zeros((n, 3, H, W), np.float32); R = np.zeros_like(M)
    yy, xx = np.mgrid[:H, :W]
    body = (((yy - 16) / 14.0) ** 2 + ((xx - 16) / 12.0) ** 2) < 1
    M[:, 0] = body * rng.uniform(80, 100, (n, 1, 1)); R[:, 0] = M[:, 0] * (0.3 + 0.3 * xx / W)
    M[:, 1] = body * 60.0; R[:, 1] = M[:, 1] * 0.2
    if lesion:
        M[:, 2, 10:20, 6:26] = 10.0
        rho = np.where(xx < 16, (hu_left + 1000) / 1000, (hu_right + 1000) / 1000)             # nửa trái đặc, nửa phải chứa khí
        R[:, 2] = M[:, 2] * rho
    return M, R


def _make(tmp_path, n=4, seed=0, **kw):
    rng = np.random.default_rng(seed)
    for case, lesion_pos in (("c1", True), ("c2", False)):
        Mn, Rn = _poses(n, rng, False)
        Mp, Rp = _poses(n, rng, lesion_pos, **kw)
        D.save_cache(D.cache_path(tmp_path, "moderate", "ap", case), {"M_normal": Mn, "R_normal": Rn, "M_positive": Mp, "R_positive": Rp})


def _both(tmp_path, **kw):
    a = T.SourceDRR(tmp_path, "moderate", ["ap"], ["c1", "c2"], [W3], THR, W3, min_px=25, min_pct=0.0, eval_cell=(0, 0), case_roles=ROLES)
    b = SD.SegDRR(tmp_path, "moderate", ["ap"], ["c1", "c2"], [W3], THR, W3, min_px=25, min_pct=0.0, eval_cell=(0, 0), case_roles=ROLES, **kw)
    return a, b


def test_same_as_sourcedrr(tmp_path):
    _make(tmp_path)
    a, b = _both(tmp_path)
    assert a.items == b.items and a.dropped == b.dropped and len(a) == len(b) > 0
    assert (a.labels() == b.labels()).all()
    ra, rb = np.random.default_rng(3), np.random.default_rng(3)
    for k in range(len(a)):
        ia, ya, ma = a.get(k, ra, with_mask=True)
        ib, yb, mb = b.get(k, rb, with_mask=True)
        assert ya == yb and (ia == ib).all() and (ma == mb).all()
        assert (a.get(k)[0] == b.get(k)[0]).all()
    assert ra.integers(1 << 30) == rb.integers(1 << 30)                 # cùng số lần rút rng


def test_disk_cache_reused_without_source(tmp_path):
    _make(tmp_path)
    _, b1 = _both(tmp_path)
    for case in ("c1", "c2"):
        D.cache_path(tmp_path, "moderate", "ap", case).unlink()           # nguồn biến mất: chỉ còn imgcache
    b2 = SD.SegDRR(tmp_path, "moderate", ["ap"], ["c1", "c2"], [W3], THR, W3, min_px=25, min_pct=0.0, case_roles=ROLES)
    assert b2.items == b1.items and all((b1.get(k)[0] == b2.get(k)[0]).all() for k in range(len(b1)))


def test_dense_mask_is_subset_and_can_drop_poses(tmp_path):
    _make(tmp_path)
    _, plain = _both(tmp_path)
    dense = SD.SegDRR(tmp_path, "moderate", ["ap"], ["c1", "c2"], [W3], THR, W3, min_px=25, min_pct=0.0, case_roles=ROLES, dense_hu=-300.0)
    kp = [k for k, it in enumerate(plain.items) if it[2] == "positive"]
    kd = [k for k, it in enumerate(dense.items) if it[2] == "positive"]
    assert len(kp) == len(kd) == 4
    m_plain, m_dense = plain.get(kp[0], with_mask=True)[2], dense.get(kd[0], with_mask=True)[2]
    assert m_dense.sum() == m_plain[:, :16].sum() > 0 and (m_dense[:, 16:] == 0).all() and (m_dense <= m_plain).all()   # chỉ nửa trái đặc
    assert (plain.get(kp[0])[0] == dense.get(kd[0])[0]).all()                                                          # ảnh không đổi
    _make(tmp_path, hu_left=-700.0)                                                                                    # cả tổn thương chứa khí
    sparse = SD.SegDRR(tmp_path, "moderate", ["ap"], ["c1", "c2"], [W3], THR, W3, min_px=25, min_pct=0.0, case_roles=ROLES, dense_hu=-300.0, img_cache=False)
    assert sparse.dropped == 4 and (sparse.labels() == 1).sum() == 0


def test_rejects_grid(tmp_path):
    _make(tmp_path)
    with pytest.raises(ValueError):
        SD.SegDRR(tmp_path, "moderate", ["ap"], ["c1"], [W3, [1, 2, 1]], THR, W3, case_roles=ROLES)


def test_make_source_picks_class(tmp_path):
    _make(tmp_path)
    kw = dict(normal_w=W3, T1=0.0, min_px=25, eval_cell=(0, 0), case_roles=ROLES)
    a = SD.make_source(tmp_path, "moderate", ["ap"], ["c1", "c2"], weights=[W3], thresholds=THR, min_pct=0.0, **kw)
    assert isinstance(a, SD.SegDRR)
    g = SD.make_source(tmp_path, "moderate", ["ap"], ["c1", "c2"], weights=[W3, [1, 2, 1]], thresholds=THR, min_pct=0.0, **kw)
    assert isinstance(g, T.SourceDRR)                                              # lưới nhiều ô: về SourceDRR
    p = SD.make_source(tmp_path, "moderate", ["ap"], ["c1", "c2"], weights=[W3], thresholds=THR, min_pct=0.1, **kw)
    assert isinstance(p, T.SourceDRR)                                              # luật phần trăm: về SourceDRR
    with pytest.raises(ValueError):
        SD.make_source(tmp_path, "moderate", ["ap"], ["c1"], dense_hu=-300.0, weights=[W3, [1, 2, 1]], thresholds=THR, min_pct=0.0, **kw)
