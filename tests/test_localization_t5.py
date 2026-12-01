"""P1-T5: hàm định vị bằng bản đồ xác suất (numpy)."""
import numpy as np

from drr_pipeline import localization as L


def _blob(size=256, box=(100, 80, 140, 120), v=0.9, bg=0.05):
    p = np.full((size, size), bg)
    p[box[1]:box[3], box[0]:box[2]] = v
    return p


def test_topk_dice_iou():
    p = _blob()
    assert abs(L.topk_score(p, 0.001) - 0.9) < 1e-9           # 65 pixel: chỉ lấy từ vùng sáng
    assert L.dice(p > 0.5, p > 0.5) == 1.0 and L.dice(np.zeros((4, 4), bool), np.zeros((4, 4), bool)) == 1.0
    assert L.dice(p > 0.5, np.zeros(p.shape, bool)) == 0.0
    assert L.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0 and L.box_iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0
    assert abs(L.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9
    assert L.best_iou(None, [(0, 0, 1, 1)]) == 0.0


def test_largest_component_box():
    p = _blob()
    p[10:13, 10:13] = 0.95                                     # thành phần nhỏ hơn không được chọn
    assert L.largest_component_box(p, 0.5) == (100, 80, 140, 120)
    assert L.largest_component_box(np.zeros((8, 8)), 0.5) is None


def test_best_dice_threshold():
    gt = _blob() > 0.5
    pr = _blob(v=0.8, bg=0.3)                                  # nền 0,3: ngưỡng 0,1 và 0,2 lấy cả nền (Dice thấp), từ 0,3 trở lên đúng
    t, d = L.best_dice_threshold([pr], [gt])
    assert t >= 0.3 and d == 1.0


def test_localize_rows_and_summary():
    size = 256
    rows = [{"image_id": "a", "rows": "256", "cols": "256"}, {"image_id": "b", "rows": "256", "cols": "256"}, {"image_id": "n", "rows": "256", "cols": "256"}]
    hit_map, miss_map = _blob(), _blob(box=(10, 10, 30, 30))
    boxes = {"a": [(100, 80, 140, 120)], "b": [(100, 80, 140, 120)]}   # "n": không có hộp -> bị bỏ
    per = L.localize_rows([hit_map, miss_map, hit_map], rows, boxes, 0.5, size)
    assert [d["image_id"] for d in per] == ["a", "b"]
    assert per[0]["hit"] is True and per[1]["hit"] is False
    assert per[0]["iou"] == 1.0 and per[1]["iou"] == 0.0
    assert abs(per[0]["chance"] - 40 * 40 / size ** 2) < 1e-9
    assert per[0]["enrichment"] > 10 and per[1]["enrichment"] < 1                    # đỉnh trong hộp: khối lượng tập trung; đỉnh ngoài hộp: dưới mức đều
    assert "enrichment_center" in per[0]
    s = L.summarize_localization(per)
    assert s["enrichment_gt1"] == 0.5 and s["enrichment_median"] > 0
    assert s["n_images"] == 2 and s["pointing"]["rate"] == 0.5 and s["iou_ge_0.5"] == 0.5
    assert L.summarize_localization([]) == {"n_images": 0}


def test_localize_rows_padding_region():
    """Ảnh chữ nhật: ảnh đã đệm vuông; điểm cực đại nằm trong phần đệm không được tính (vùng ảnh thật)."""
    size = 256
    rows = [{"image_id": "a", "rows": "128", "cols": "256"}]   # đệm 64 pixel trên và dưới (ở thang 256)
    p = np.zeros((size, size)); p[5, 128] = 1.0; p[128, 128] = 0.5     # đỉnh thật nằm ở phần đệm
    per = L.localize_rows([p], rows, {"a": [(100, 40, 160, 90)]}, 0.5, size)
    assert per[0]["peak_y"] == 128                                  # đỉnh bị giới hạn trong vùng ảnh thật
