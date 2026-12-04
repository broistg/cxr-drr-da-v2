import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drr_pipeline.ptx_review import merge_review  # noqa: E402


def test_merge_review_maps_labels_and_never_guesses():
    rows = [{"scan_id": "a", "review_group": "present"}, {"scan_id": "b", "review_group": "present"},
            {"scan_id": "c", "review_group": "negated_random"}, {"scan_id": "d", "review_group": "uncertain"}]
    rev = [{"scan_id": "a", "decision": "present", "side_ok": "1", "note": "OK"},
           {"scan_id": "b", "decision": "historical_or_postop", "side_ok": "1", "note": "đã hết"},
           {"scan_id": "c", "decision": "negated"}, {"scan_id": "x", "decision": "present"}]
    out, st = merge_review(rows, rev)
    assert [r["decision"] for r in out] == ["yes", "no", "no", ""]
    assert out[1]["reviewer_label"] == "historical_or_postop" and out[1]["note"] == "đã hết"
    assert st["reviewed"] == 3 and st["unreviewed_scans"] == ["d"] and st["label_differs_from_auto"] == 1
    with pytest.raises(ValueError):
        merge_review(rows, [{"scan_id": "a", "decision": "yes"}])
