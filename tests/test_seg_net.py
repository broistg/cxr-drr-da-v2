"""P1-T5: U-Net, tăng cường cặp ảnh-mask, vòng huấn luyện (CPU, dữ liệu tổng hợp nhỏ; không thay cho chạy thử trên GPU và cache thật)."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from drr_pipeline import seg_train as ST  # noqa: E402
from drr_pipeline.seg_net import SegNet, UNetR18, augment_pair, soft_dice_loss  # noqa: E402


def test_unet_shapes():
    m = UNetR18(pretrained=False, with_cls=True).eval()
    seg, cls = m(torch.randn(2, 3, 64, 64))
    assert seg.shape == (2, 1, 64, 64) and cls.shape == (2,)
    seg, cls = UNetR18(pretrained=False).eval()(torch.randn(1, 3, 96, 64))
    assert seg.shape == (1, 1, 96, 64) and cls is None


def test_augment_pair_keeps_alignment():
    torch.manual_seed(0)
    x = torch.zeros(8, 1, 96, 96)
    for b in range(8):
        x[b, :, 20 + 3 * b:50 + 3 * b, 30:70] = 1.0           # hình chữ nhật sáng, lệch theo ảnh
    m = (x > 0.5).float()
    xa, ma = augment_pair(x, m)
    assert xa.shape == x.shape and ma.shape == m.shape and set(ma.unique().tolist()) <= {0.0, 1.0}
    for b in range(8):
        inter = ((xa[b] > 0.5) & (ma[b] > 0.5)).sum().item()
        union = ((xa[b] > 0.5) | (ma[b] > 0.5)).sum().item()
        assert union > 0 and inter / union > 0.85            # mask đi cùng ảnh sau lật/quay/co giãn/dịch


def test_soft_dice_loss():
    m = torch.zeros(2, 1, 8, 8); m[:, :, 2:5, 2:5] = 1
    assert soft_dice_loss((m * 40 - 20), m).item() < 0.05
    assert soft_dice_loss((1 - m) * 40 - 20, m).item() > 0.9
    assert soft_dice_loss(torch.full((2, 1, 8, 8), -20.0), torch.zeros(2, 1, 8, 8)).item() < 0.05   # cả batch không có mask


def test_segnet_infer_modes():
    dev = torch.device("cpu")
    x = (np.random.default_rng(0).random((3, 64, 64)) * 255).astype(np.uint8)
    for with_cls in (False, True):
        net = SegNet(dev, with_cls=with_cls, pretrained=False, topk_frac=0.05)
        s, maps = net.infer(x, bs=2, keep_maps=True)
        assert s.shape == (3,) and maps.shape == (3, 64, 64) and (maps >= 0).all() and (maps <= 1).all() and ((s >= 0) & (s <= 1)).all()
        if not with_cls:                                       # điểm = trung bình top-k của bản đồ
            k = int(round(0.05 * 64 * 64))
            assert np.allclose(s, [np.sort(p.ravel())[-k:].mean() for p in maps], atol=1e-5)


class _FakeDS:
    """Giống SourceDRR đủ cho seg_train: get(k, rng=None, with_mask=False), labels(), __len__."""
    def __init__(self, n_pos=8, n_neg=8, size=64, seed=0):
        r = np.random.default_rng(seed)
        self.imgs, self.masks, self.y = [], [], []
        yy, xx = np.mgrid[:size, :size]
        for i in range(n_pos + n_neg):
            img = (r.random((size, size)) * 60).astype(np.uint8)
            m = np.zeros((size, size), np.uint8)
            if i < n_pos:
                cy, cx = r.integers(15, size - 15, 2)
                m = (((yy - cy) ** 2 + (xx - cx) ** 2) < 49).astype(np.uint8)
                img = np.where(m > 0, 220, img).astype(np.uint8)
            self.imgs.append(img); self.masks.append(m); self.y.append(int(i < n_pos))

    def __len__(self): return len(self.y)
    def labels(self): return np.array(self.y)
    def get(self, k, rng=None, with_mask=False):
        return (self.imgs[k], self.y[k], self.masks[k]) if with_mask else (self.imgs[k], self.y[k])


def _args(arm):
    return SimpleNamespace(arm=arm, lr=2e-3, wd=1e-4, batch_size=4, cls_weight=1.0)


@pytest.mark.parametrize("arm", ["s", "j", "null_s"])
def test_fit_runs_and_selects(arm):
    torch.manual_seed(0)
    net = SegNet(torch.device("cpu"), with_cls=arm == "j", pretrained=False, topk_frac=0.02)
    hist, best, last, thr = ST.fit(net, _args(arm), _FakeDS(seed=1), _FakeDS(6, 6, seed=2), 3, np.random.default_rng(0))
    assert len(hist) == 3 and best is not None and 0.1 <= thr <= 0.9
    assert all(np.isfinite(h["loss"]) for h in hist) and sum(1 for h in hist if h.get("best")) >= 1
    assert "source_val_dice@0.5" in hist[0] and "source_val_auroc" in hist[0]


def test_fit_learns_easy_task():
    torch.manual_seed(0)
    net = SegNet(torch.device("cpu"), pretrained=False, topk_frac=0.02)
    hist, *_ = ST.fit(net, _args("s"), _FakeDS(12, 12, seed=1), _FakeDS(6, 6, seed=2), 8, np.random.default_rng(0))
    assert hist[-1]["loss"] < hist[0]["loss"]


def test_cyclic_partner_is_derangement():
    pos = np.array([3, 5, 9, 11, 20])
    p = ST.cyclic_partner(pos, np.random.default_rng(0))
    assert set(p) == set(p.values()) == set(pos.tolist()) and all(k != v for k, v in p.items())
    with pytest.raises(AssertionError):
        ST.cyclic_partner(np.array([1]), np.random.default_rng(0))


@pytest.mark.parametrize("arm", ["s", "null_s"])
def test_fit_on_segdrr(tmp_path, arm):
    """Tích hợp: vòng huấn luyện chạy trên SegDRR (cache tổng hợp 32x32) giống như trên bộ dữ liệu giả."""
    from drr_pipeline import dataset as D
    from drr_pipeline import seg_data as SD
    r = np.random.default_rng(0)
    yy, xx = np.mgrid[:32, :32]
    body = (((yy - 16) / 14.0) ** 2 + ((xx - 16) / 12.0) ** 2) < 1
    roles = {}
    for c in range(6):
        for kind_pos in (True, False):
            case = f"{'p' if kind_pos else 'n'}{c}"
            roles[case] = "positive" if kind_pos else "negative"
            M = np.zeros((6, 3, 32, 32), np.float32); R = np.zeros_like(M)
            M[:, 0] = body * r.uniform(80, 100, (6, 1, 1)); R[:, 0] = M[:, 0] * (0.3 + 0.3 * xx / 32)
            if kind_pos:
                M[:, 2, 8:16, 8:20] = 10.0; R[:, 2] = M[:, 2] * 1.0
            D.save_cache(D.cache_path(tmp_path, "moderate", "ap", case), {"M_normal": M, "R_normal": R, "M_positive": M, "R_positive": R})
    kw = dict(weights=[[1.0, 1.0, 1.0]], thresholds=[0.0], normal_w=[1.0, 1.0, 1.0], min_px=5, min_pct=0.0, eval_cell=(0, 0), case_roles=roles)
    tr = SD.SegDRR(tmp_path, "moderate", ["ap"], [c for c in roles if c[1] in "01234"], **kw)
    va = SD.SegDRR(tmp_path, "moderate", ["ap"], [c for c in roles if c[1] == "5"], eval_mode=True, **kw)
    torch.manual_seed(0)
    net = SegNet(torch.device("cpu"), with_cls=False, pretrained=False, topk_frac=0.02)
    hist, best, last, thr = ST.fit(net, _args(arm), tr, va, 2, np.random.default_rng(0))
    assert len(hist) == 2 and all(np.isfinite(h["loss"]) for h in hist) and best is not None


def test_patience_stops_early_and_keeps_best():
    torch.manual_seed(0)
    net = SegNet(torch.device("cpu"), with_cls=False, pretrained=False, topk_frac=0.02)
    a = _args("s"); a.patience = 1
    hist, best, last, thr = ST.fit(net, a, _FakeDS(seed=1), _FakeDS(6, 6, seed=2), 12, np.random.default_rng(0))
    assert len(hist) < 12 and best is not None                                   # dừng trước đủ epoch
    best_ep = max((h["epoch"] for h in hist if h.get("best")))
    assert len(hist) - 1 - best_ep == 1                                          # dừng đúng sau `patience` epoch không cải thiện
