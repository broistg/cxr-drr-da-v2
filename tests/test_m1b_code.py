import argparse

import numpy as np
import pytest

from drr_pipeline import cls_eval as CE
from drr_pipeline import pose_sampling as PS
from drr_pipeline import signs as SG


def test_groups_and_sample_epoch():
    items = [("c1", "ap", "positive", i) for i in range(20)] + [("c2", "ap", "normal", i) for i in range(20)] + [("c3", "ap", "positive", 0)]
    g = PS.groups_by_case(items)
    assert [len(x) for x in g] == [20, 20, 1]
    rng = np.random.default_rng(0)
    e = PS.sample_epoch(g, 1, rng)
    assert len(e) == 3 and len(set(items[k][0] for k in e)) == 3          # mỗi CT đúng một tư thế (CT ít tư thế vẫn có mặt)
    e2 = PS.sample_epoch(g, 4, rng)
    assert len(e2) == 4 + 4 + 1 and len(set(e2.tolist())) == len(e2)      # không lặp trong epoch
    assert set(PS.sample_epoch(g, 1, np.random.default_rng(1)).tolist()) != set(PS.sample_epoch(g, 1, np.random.default_rng(2)).tolist())
    with pytest.raises(ValueError):
        PS.sample_epoch(g, 0, rng)
    assert len(PS.sample_epoch([], 1, rng)) == 0


def _ns(**kw):
    d = dict(arm="a0", profile="moderate", views=["ap"], val_fold=0, seed=1, gamma=1.0, warmup_epochs=10, seed_labels=0, seed_supervised=False,
             seed_frac=0.0, max_train_cases=0, pixel_adapt="none", fda_beta=0.05, drr_blur=0.0, drr_noise=0.0, adabn=False, shuffle_labels=False,
             select="source_val")
    d.update(kw)
    return argparse.Namespace(**d)


def test_run_name_suffixes_for_m1b_and_old_names_unchanged():
    base = CE.run_name(_ns())
    assert base == "a0_moderate_ap_f0_s1_selsrc"                           # tên cũ không đổi khi cờ mới ở mặc định
    n = CE.run_name(_ns(poses_per_case=1, aug="strong"))
    assert "_pp1" in n and "_augstrong" in n and n != base
    assert CE.run_name(_ns(poses_per_case=0, aug="default")) == base


def test_new_sign_yamls():
    w = SG.load_sign("consolidation_w113")
    assert w["drr"]["kind"] == "weighted" and SG.drr_weights(w) == (1.0, 1.0, 3.0) and w["label_rule"] == SG.load_sign("consolidation")["label_rule"]
    v = SG.load_sign("consolidation_vis")
    assert v["label_rule"]["min_mask_px"] == 500 and v["label_rule"]["T2"] == pytest.approx(0.03) and SG.drr_weights(v) == (1.0, 1.0, 1.0)
    assert v["target"] == SG.load_sign("consolidation")["target"]


torch = pytest.importorskip("torch")


def test_augment_strong_shape_range_and_differs():
    from drr_pipeline.cls_net import Net
    torch.manual_seed(0)
    net = Net(torch.device("cpu"), pretrained=False)
    x = torch.rand(6, 1, 48, 48)
    y = net.augment_strong(x)
    assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1 and not torch.allclose(x, y)
    assert torch.isfinite(y).all()
    assert not torch.allclose(net.augment_strong(x), net.augment_strong(x))      # ngẫu nhiên
    # làm mờ: ảnh nhiễu trắng bị giảm phương sai cao tần
    noise = torch.rand(4, 1, 48, 48)
    sm = Net._gauss(noise, torch.full((4,), 1.5))
    assert sm.shape == noise.shape and float(sm.std()) < float(noise.std()) * 0.6


class _Src:
    """Nguồn giả: n_case CT, mỗi CT n_pose tư thế; ảnh dương sáng hơn ảnh âm."""

    def __init__(self, n_case=6, n_pose=8):
        self.items = [(f"c{c}", "ap", "positive" if c % 2 == 0 else "normal", p) for c in range(n_case) for p in range(n_pose)]

    def __len__(self):
        return len(self.items)

    def labels(self):
        return np.array([1 if it[2] == "positive" else 0 for it in self.items])

    def get(self, k, rng=None):
        self.n_get = getattr(self, "n_get", 0) + 1
        y = 1 if self.items[k][2] == "positive" else 0
        r = rng if rng is not None else np.random.default_rng(k)
        return np.clip(r.normal(90 + 60 * y, 10, (32, 32)), 0, 255).astype(np.uint8), y


def _fit(ppc, aug, epochs=2, src_val=None):
    from drr_pipeline import cls_train as CT
    from drr_pipeline.cls_net import Net
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    src = _Src()
    d = CT.Data(arm="a0", n_tr=len(src), ytr=src.labels(), src_val=src_val if src_val is not None else _Src(2, 4), xv=np.zeros((4, 32, 32), np.uint8), yv=np.array([0, 1, 0, 1]), src_tr=src)
    a = argparse.Namespace(lr=1e-3, wd=1e-4, batch_size=4, drr_blur=0.0, drr_noise=0.0, pixel_adapt="none", fda_beta=0.05, gamma=1.0, warmup_epochs=10,
                           select="source_val", patience=None, seed_frac=0.0, seed_supervised=False, poses_per_case=ppc, aug=aug)
    net = Net(torch.device("cpu"), pretrained=False)
    return CT.fit(net, a, d, epochs, rng)[0]


def test_fit_poses_per_case_changes_epoch_size_and_default_unchanged():
    h_default = _fit(0, "default")
    assert [h["n_images"] for h in h_default] == [48, 48]                  # mọi tư thế: 6 CT x 8
    h_one = _fit(1, "strong")
    assert [h["n_images"] for h in h_one] == [6, 6]                        # một tư thế mỗi CT
    assert all(abs(h["pos_frac"] - 0.5) < 1e-9 for h in h_one) and all(abs(h["pos_frac"] - 0.5) < 1e-9 for h in h_default)   # 3 CT dương / 3 CT âm
    h_two = _fit(2, "default")
    assert [h["n_images"] for h in h_two] == [12, 12]


def test_source_val_rendered_once_across_epochs():
    sv = _Src(2, 4)
    h = _fit(0, "default", epochs=3, src_val=sv)
    assert len(h) == 3 and sv.n_get == len(sv)                             # dựng ảnh source-val một lần, không phải mỗi epoch
    assert len({round(x["source_val_auroc"], 6) for x in h}) >= 1


def test_suite_filter_seeds_and_history_pos_frac():
    from drr_pipeline import suite as SU
    s = SU.load_suite("configs/suites/p1_m1b_consolidation.yaml")
    jobs = SU.expand(s)
    assert len(jobs) == 24 and len(SU.filter_seeds(jobs, [0])) == 8 and len(SU.filter_seeds(jobs, [1, 2])) == 16 and SU.filter_seeds(jobs, None) == jobs
    assert {j["seed"] for j in SU.filter_seeds(jobs, [0])} == {0}
