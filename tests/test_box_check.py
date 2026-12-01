import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("box_check", ROOT / "scripts/diag/box_check.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def test_area_fraction_and_padding():
    rows = [{"image_id": "a", "split": "train_target", "rows": "100", "cols": "200"}, {"image_id": "b", "split": "test", "rows": "100", "cols": "100"}]
    boxes = {"a": [(0, 0, 100, 100)], "b": []}
    st = B.box_stats(rows, boxes)
    assert len(st) == 1 and st[0]["image_id"] == "a"
    assert abs(st[0]["area_frac"] - 0.5) < 0.03                         # hộp vuông 100x100 trong ảnh 100x200: nửa vùng ảnh thật
    sm = B.summarize(st)
    assert sm["n_images"] == 1 and sm["n_boxes"] == 1 and B.summarize([]) == {"n_images": 0}
