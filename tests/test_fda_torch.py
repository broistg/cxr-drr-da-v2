import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drr_pipeline import pixel_adapt as PA  # noqa: E402
from drr_pipeline.cls_train import fda_torch  # noqa: E402


def _batch(seed, n=7, size=64):
    return np.random.default_rng(seed).integers(0, 256, (n, size, size), dtype=np.uint8)


def test_fda_torch_matches_numpy_cpu_and_chunking():
    src, ref = _batch(0), _batch(1)
    dev = torch.device("cpu")
    assert np.array_equal(fda_torch(src, ref, 0.0, dev), src)
    for beta in (0.05, 0.1):
        np_out = np.stack([PA.fda(s, r, beta) for s, r in zip(src, ref)])
        th_out = fda_torch(src, ref, beta, dev, bs=3)
        assert th_out.shape == src.shape and th_out.dtype == np.uint8
        assert np.abs(th_out.astype(int) - np_out.astype(int)).max() <= 1
        assert (th_out == np_out).mean() > 0.999
        assert np.array_equal(th_out, fda_torch(src, ref, beta, dev, bs=64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_fda_torch_matches_numpy_cuda():
    src, ref = _batch(2, n=8, size=256), _batch(3, n=8, size=256)
    np_out = np.stack([PA.fda(s, r, 0.05) for s, r in zip(src, ref)])
    th_out = fda_torch(src, ref, 0.05, torch.device("cuda"), bs=4)
    assert th_out.shape == src.shape and th_out.dtype == np.uint8
    assert np.abs(th_out.astype(int) - np_out.astype(int)).max() <= 1
    assert (th_out == np_out).mean() > 0.999
