"""Ca đối chứng cho mask giả tràn khí, và tổng kết theo tiêu chí viết TRƯỚC khi chạy (docs/specs/PTX_MASK_EVAL.md).

Đối chứng = CT ReX không có finding 2g và báo cáo có câu phủ định tràn khí rõ ràng (negatives.NEG_CONFIRMED). Chỉ dùng để ĐO khí
dương giả của bộ tạo mask, không dùng làm nhãn âm để huấn luyện. Hai nhóm:
  hard  : báo cáo khẳng định khí thũng/bóng khí/bleb (dễ gây dương giả nhất)
  plain : còn lại (có thể có bệnh khác: cố ý, không lọc)
Không nhận câu báo cáo ra ngoài; chỉ trả tên volume và nhóm.
"""
from __future__ import annotations

import random
import re
from typing import Iterable, List, Mapping, Optional, Sequence

from .. import negatives as N

HARD_TERM = re.compile(r"\bemphysem\w*|\bbull(?:a|ae|ous)\b|\bblebs?\b", re.I)


def candidates(entries: Iterable, reports: Mapping, sign: str = "pneumothorax") -> List[dict]:
    """entries: (split, volume_name, entry) như rex.iter_entries. Trả ca NEG_CONFIRMED kèm nhóm."""
    from ..ctrate import parse_volume_name
    out = []
    for split, name, entry in entries:
        v = parse_volume_name(name)
        sents = N.report_sentences(reports.get(split, {}).get(v.scan + ".nii.gz", {}))
        if N.classify(sign, entry, sents) != N.NEG_CONFIRMED:
            continue
        group = "hard" if N.mention_status(sents, HARD_TERM) == "affirmed" else "plain"
        out.append({"volume_name": name, "patient_id": v.patient, "source_split": split, "group": group})
    return out


def pick(cands: Sequence[dict], n_per_group: int, seed: int, exclude_patients: Iterable[str] = (),
         exclude_volumes: Iterable[str] = ()) -> List[dict]:
    """Xếp ngẫu nhiên có hạt giống, mỗi bệnh nhân một CT, bỏ bệnh nhân/volume đã dùng; trả theo thứ tự ưu tiên
    (mỗi nhóm có thể dài hơn n_per_group: phần dư là dự phòng khi CT không có trên kho)."""
    bad_p, bad_v = set(exclude_patients), set(exclude_volumes)
    out = []
    for g in ("plain", "hard"):
        pool = sorted((c for c in cands if c["group"] == g and c["patient_id"] not in bad_p
                       and c["volume_name"] not in bad_v), key=lambda c: c["volume_name"])
        random.Random(f"{seed}:{g}").shuffle(pool)
        seen = set()
        for c in pool:
            if c["patient_id"] in seen:
                continue
            seen.add(c["patient_id"])
            out.append(c)
    return out


def take(ordered: Sequence[dict], n_per_group: int, available: Optional[set] = None) -> List[dict]:
    """n_per_group ca đầu tiên mỗi nhóm (chỉ ca có CT nếu available được cho)."""
    out, cnt = [], {"plain": 0, "hard": 0}
    for c in ordered:
        if available is not None and c["volume_name"] not in available:
            continue
        if cnt[c["group"]] < n_per_group:
            out.append(c)
            cnt[c["group"]] += 1
    return out


# ------------------------------------------------------------------ tổng kết theo tiêu chí

def summarize(records: Sequence[dict], groups: Mapping[str, str], dev_cases: Iterable[str], crit: Mapping,
              source: str = "hu") -> dict:
    """records: metrics/<vol>.json của make_ptx_masks. groups: volume -> plain|hard cho đối chứng.
    dev_cases: ca dùng để tìm lỗi/sửa thuật toán (báo riêng, không tính vào kết luận)."""
    dev = {d if d.endswith(".nii.gz") else d + ".nii.gz" for d in dev_cases}
    pos = {"independent": [], "dev": []}
    ctl = {"plain": [], "hard": []}
    for r in records:
        m = (r.get("metrics") or {}).get(source)
        if m is None:
            continue
        name = r["volume_name"]
        if r.get("has_rex_2g"):
            row = {"volume_name": name, "ref_ml": m.get("ref_ml"), "pred_ml": m["pred_ml"], "tp_ml": m.get("tp_ml", 0.0),
                   "detected": (m.get("tp_ml") or 0.0) >= crit["detect_min_tp_ml"]}
            pos["dev" if name in dev else "independent"].append(row)
        elif name in groups:
            ctl[groups[name]].append({"volume_name": name, "pred_ml": m["pred_ml"],
                                      "false_positive": m["pred_ml"] >= crit["control_fp_ml"]})
    ind = pos["independent"]
    ctl_all = ctl["plain"] + ctl["hard"]
    det = sum(r["detected"] for r in ind) / len(ind) if ind else None
    fp = sum(r["false_positive"] for r in ctl_all) / len(ctl_all) if ctl_all else None
    verdict = None
    if det is not None and fp is not None:
        verdict = bool(det >= crit["min_detect_frac"] and fp <= crit["max_control_fp_frac"])
    return {"source": source, "criteria": dict(crit), "positives": pos, "controls": ctl,
            "detect_frac_independent": det, "control_fp_frac": fp,
            "control_fp_frac_by_group": {g: (sum(r["false_positive"] for r in v) / len(v) if v else None)
                                         for g, v in ctl.items()},
            "usable": verdict}
