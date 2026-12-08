"""Checkpoint tiếp tục: ngắt giữa chừng rồi chạy lại phải cho đúng lịch sử và trọng số như chạy liền mạch (CPU)."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from drr_pipeline import cls_train as CT  # noqa: E402
from drr_pipeline.cls_net import Net  # noqa: E402


class _Src:
    def __init__(self, n_case=6, poses=3):
        r = np.random.default_rng(0)
        self.items = [(f"c{c}", "ap", "positive" if c % 2 else "normal", p) for c in range(n_case) for p in range(poses)]
        self.x = r.integers(0, 255, (len(self.items), 64, 64), np.uint8)

    def __len__(self):
        return len(self.items)

    def labels(self):
        return np.array([int(i[2] == "positive") for i in self.items])

    def get(self, k, rng=None):
        return self.x[k], int(self.items[k][2] == "positive")


def _run(ckpt, patience=None, crash_after=None, monkeypatch=None):
    torch.manual_seed(0)
    a = SimpleNamespace(lr=1e-3, wd=1e-4, aug="strong", poses_per_case=1, drr_blur=0.0, drr_noise=0.0, pixel_adapt="none", batch_size=4,
                        select="source_val", patience=patience, warmup_epochs=0)
    src = _Src()
    d = CT.Data(arm="a0", n_tr=len(src), ytr=src.labels(), src_val=src, xv=src.x[:6], yv=src.labels()[:6], src_tr=src)
    net = Net(torch.device("cpu"), pretrained=False)
    if crash_after is not None:
        real = CT.save_atomic
        calls = []

        def crashing(obj, path):
            real(obj, path)
            calls.append(1)
            if len(calls) == crash_after:
                raise KeyboardInterrupt

        monkeypatch.setattr(CT, "save_atomic", crashing)
    try:
        return CT.fit(net, a, d, 4, np.random.default_rng(0), ckpt_path=ckpt, ckpt_meta={"run": "x"})
    finally:
        if crash_after is not None:
            monkeypatch.undo()


@pytest.mark.parametrize("patience,crash_after", [(None, 2), (1, 2)])
def test_resume_matches_uninterrupted(tmp_path, monkeypatch, patience, crash_after):
    hist, best, last = _run(None, patience)
    ck = tmp_path / "resume.pt"
    with pytest.raises(KeyboardInterrupt):
        _run(ck, patience, min(crash_after, len(hist)), monkeypatch)
    hist2, best2, last2 = _run(ck, patience)
    strip = lambda h: [{k: v for k, v in e.items() if k != "sec"} for e in h]
    assert strip(hist2) == strip(hist)
    for x, y in ((best, best2), (last, last2)):
        assert all(torch.equal(x[k], y[k]) for k in x)
