"""P1-K3c: phần numpy của nguồn trộn (không cần torch) và một thử nhỏ của vòng huấn luyện trộn (CPU, bỏ qua nếu không có torch)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drr_pipeline import cls_eval as CE  # noqa: E402
from drr_pipeline import mixsrc as MXS  # noqa: E402


def test_half_batch_and_weights():
    assert MXS.half_batch(32) == 16
    with pytest.raises(AssertionError):
        MXS.half_batch(1)
    w = MXS.loss_weights(np.array([1, 0, 1, 0]), np.array([True, True, False, False]))
    assert w.tolist() == [3.0, 1.0, 1.0, 1.0]                      # chỉ NIH dương nhân 3


def test_select_crit_is_mean():
    assert MXS.select_crit(0.9, 0.7) == pytest.approx(0.8)


def test_split_nih_folds_and_shuffle():
    n = 40
    x = np.arange(n * 4, dtype=np.uint8).reshape(n, 2, 2)
    y = (np.arange(n) % 4 == 0).astype(int)
    fold = np.arange(n) % 4
    pa = np.arange(n) % 2 == 0
    s = MXS.split_nih(x, y, fold, pa, 1)
    assert len(s["x"]) == 30 and len(s["xv"]) == 10 and s["pa_v"].sum() == 0 + (pa[fold == 1].sum())
    assert np.array_equal(s["y"], y[fold != 1])
    sh = MXS.split_nih(x, y, fold, pa, 1, np.random.default_rng(0))
    assert sh["y"].sum() == s["y"].sum() and not np.array_equal(sh["y"], s["y"])      # xáo nhãn huấn luyện
    assert np.array_equal(sh["yv"], y[fold == 1])                                      # nhãn giữ ra không đổi
    with pytest.raises(AssertionError):
        MXS.split_nih(x, y, fold, pa, 9)


def test_run_name_mix_suffix():
    a = SimpleNamespace(arm="a0", profile="moderate", views=["ap"], val_fold=1, seed=2, sign="consolidation", crossfit="x", target_fold="all", nih_target=None,
                        max_train_cases=0, poses_per_case=0, aug="default", pixel_adapt="none", drr_blur=0, drr_noise=0, adabn=False, shuffle_labels=False,
                        select="mix_mean", mix_nih=Path("m.csv"))
    assert CE.run_name(a).endswith("_mix_selmix")
    a.mix_nih, a.select = None, "source_val"
    assert CE.run_name(a).endswith("_cfall_selsrc")                                    # tên run cũ không đổi


def _d(**k):
    base = {"delta": 0.05, "lo": 0.02, "hi": 0.08}
    return {**base, **k}


def test_verdict_k3c():
    ok = dict(mx_gate_lo=0.70, mx_null=0.51, src_pa=0.85)
    assert MXS.verdict_k3c(_d(), _d(), folds_ge_r1=3, folds_ge_m1=4, **ok)["label"].startswith("trộn hai nguồn hơn")
    assert MXS.verdict_k3c(_d(), _d(), folds_ge_r1=2, folds_ge_m1=4, **ok)["label"] == "không kết luận"
    assert MXS.verdict_k3c(_d(delta=0.0, lo=-0.02, hi=0.02), _d(), folds_ge_r1=0, folds_ge_m1=4, **ok)["label"].startswith("trộn không giúp")
    assert MXS.verdict_k3c(_d(), _d(), folds_ge_r1=3, folds_ge_m1=4, mx_gate_lo=0.70, mx_null=0.65, src_pa=0.85)["label"].startswith("không đọc")      # null > 0,60
    assert MXS.verdict_k3c(_d(), _d(), folds_ge_r1=3, folds_ge_m1=4, mx_gate_lo=0.70, mx_null=0.51, src_pa=0.60)["label"].startswith("không đọc")      # PA < 0,70
    assert MXS.verdict_k3c(_d(), _d(), folds_ge_r1=3, folds_ge_m1=4, mx_gate_lo=0.70, mx_null=0.51, src_pa=0.85, complete=False)["label"].startswith("CHƯA HOÀN TẤT")
    assert MXS.verdict_k3c(_d(), _d(), folds_ge_r1=3, folds_ge_m1=4, mx_gate_lo=0.60, mx_null=0.51, src_pa=0.85)["conditions"]["MX vượt cổng B0 (cận dưới CI > 0,688)"] is False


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


def test_fit_mix_smoke():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from drr_pipeline import cls_train as CT
    from drr_pipeline.cls_net import Net
    r = np.random.default_rng(1)
    nih = {"x": r.integers(0, 255, (20, 64, 64), np.uint8), "y": (np.arange(20) % 3 == 0).astype(int),
           "xv": r.integers(0, 255, (12, 64, 64), np.uint8), "yv": (np.arange(12) % 2).astype(int), "pa_v": np.arange(12) % 2 == 0}
    a = SimpleNamespace(lr=1e-3, wd=1e-4, aug="default", poses_per_case=0, drr_blur=0.0, drr_noise=0.0, pixel_adapt="none", batch_size=8, select="mix_mean",
                        patience=None, warmup_epochs=0, adabn=False)
    src = _Src()
    d = CT.Data(arm="a0", n_tr=len(src), ytr=src.labels(), src_val=src, xv=src.x[:6], yv=src.labels()[:6], src_tr=src, mix=nih)
    torch.manual_seed(0)
    hist, best, last = CT.fit(Net(torch.device("cpu"), pretrained=False), a, d, 2, np.random.default_rng(0))
    assert len(hist) == 2 and all(0 <= h["nih_val_auroc"] <= 1 and np.isfinite(h["loss"]) for h in hist)
    assert hist[0]["n_images"] == 20                               # epoch = một lượt qua NIH huấn luyện
    assert sum(1 for h in hist if h.get("best")) >= 1
