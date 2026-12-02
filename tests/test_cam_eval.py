import numpy as np
import pytest

from drr_pipeline import cam_eval as C
from drr_pipeline import localization as L

torch = pytest.importorskip("torch")


def _net():
    from drr_pipeline.cls_net import Net
    torch.manual_seed(0)
    return Net(torch.device("cpu"), pretrained=False)


def test_cam_shape_nonneg_and_positive_weights_light_up():
    net = _net()
    x = np.random.default_rng(0).integers(0, 255, (3, 256, 256)).astype(np.uint8)
    with torch.no_grad():
        net.model.fc.weight.copy_(torch.abs(net.model.fc.weight) + 0.1)
    cam = C.cam_maps(net, x, batch=2)
    assert cam.shape == (3, 256, 256) and cam.dtype == np.float32 and (cam >= 0).all() and cam.max() > 0


def test_cam_is_zero_when_all_weights_negative():
    net = _net()                                   # đặc trưng layer4 sau ReLU >= 0, nên w < 0 cho CAM = 0
    x = np.random.default_rng(1).integers(0, 255, (2, 256, 256)).astype(np.uint8)
    with torch.no_grad():
        net.model.fc.weight.copy_(-torch.abs(net.model.fc.weight) - 0.1)
    assert C.cam_maps(net, x).max() == 0


def test_cam_empty_input():
    assert C.cam_maps(_net(), np.zeros((0, 256, 256), np.uint8)).shape == (0, 256, 256)


def test_cam_scored_by_localize_rows_like_s_and_j():
    cam = np.zeros((1, 256, 256), np.float32)
    cam[0, 100:110, 100:110] = 1.0
    rows = [{"image_id": "a", "rows": 256, "cols": 256}]
    per = L.localize_rows(cam, rows, {"a": [(90, 90, 120, 120)]}, 0.5)
    assert per[0]["hit"] is True and per[0]["enrichment"] > 1


def test_aggregate_means_over_runs():
    r1 = [{"image_id": "a", "hit": True, "enrichment": 2.0, "chance": 0.02}, {"image_id": "b", "hit": False, "enrichment": float("nan"), "chance": 0.05}]
    r2 = [{"image_id": "a", "hit": False, "enrichment": 4.0, "chance": 0.02}]
    out = {d["image_id"]: d for d in C.aggregate([r1, r2])}
    assert out["a"]["hit"] == 0.5 and out["a"]["enrichment"] == 3.0 and out["a"]["n_runs"] == 2
    assert out["b"]["hit"] == 0.0 and np.isnan(out["b"]["enrichment"]) and out["b"]["n_runs"] == 1
