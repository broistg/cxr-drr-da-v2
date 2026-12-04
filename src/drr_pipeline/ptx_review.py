"""Gộp quyết định của người duyệt (nhãn present/uncertain/historical_or_postop/negated + side_ok + note) vào ``review_scans.csv`` theo scan.

Đầu ra dùng cho ``scripts/plan_ptx_download.py``: cột ``decision`` = yes (present) | unsure (uncertain) | no (historical_or_postop, negated).
Cột ``reviewer_label`` giữ nhãn gốc của người duyệt. Scan chưa có người duyệt: ``decision`` rỗng, KHÔNG tự điền nhãn của máy.
Chỉ dùng thư viện chuẩn.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

LABEL_TO_DECISION = {"present": "yes", "uncertain": "unsure", "historical_or_postop": "no", "negated": "no"}


def merge_review(rows: Iterable[dict], reviewed: Iterable[dict]) -> Tuple[List[dict], dict]:
    """Điền decision/side_ok/note cho `rows` (review_scans mới) từ `reviewed` (file người duyệt, khoá theo scan_id).
    Trả (các hàng đã gộp, thống kê). Nhãn lạ -> ValueError (không đoán)."""
    by = {r["scan_id"]: r for r in reviewed}
    out, stat = [], {"reviewed": 0, "unreviewed": 0, "label_differs_from_auto": 0, "unreviewed_scans": []}
    for r in rows:
        h = by.get(r["scan_id"])
        new = {**r, "reviewer_label": "", "decision": "", "side_ok": "", "note": ""}
        if h is None:
            stat["unreviewed"] += 1
            stat["unreviewed_scans"].append(r["scan_id"])
        else:
            lab = (h.get("decision") or "").strip().lower()
            if lab == "":
                stat["unreviewed"] += 1
                stat["unreviewed_scans"].append(r["scan_id"])
            else:
                if lab not in LABEL_TO_DECISION:
                    raise ValueError(f"{r['scan_id']}: nhãn người duyệt lạ {lab!r}")
                new.update(reviewer_label=lab, decision=LABEL_TO_DECISION[lab], side_ok=h.get("side_ok", ""), note=h.get("note", ""))
                stat["reviewed"] += 1
                stat["label_differs_from_auto"] += int(lab != r.get("review_group", "").replace("negated_random", "negated"))
        out.append(new)
    return out, stat
