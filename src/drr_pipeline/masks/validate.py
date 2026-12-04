"""So mask giả với mask tham chiếu (ReX 2g) trên cùng lưới CT (numpy/scipy).

Lưu ý diễn giải: train ReX chỉ chú giải tối đa 3 thể mỗi finding, nên voxel dự đoán ngoài mask ReX chưa chắc là dương giả;
PPV/Dice trên train là cận dưới. Ca không có mask tham chiếu chỉ báo thể tích dự đoán, không suy ra nhãn âm.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi


def compare(pred: np.ndarray, ref: Optional[np.ndarray], spacing: Sequence[float],
            sides: Mapping[str, int] = {"right": 1, "left": 2}, midline_x: Optional[float] = None) -> dict:
    """Chỉ số voxel và thành phần. pred: nhãn (0 nền); ref: bool hoặc None."""
    vml = float(np.prod(spacing)) / 1000.0
    p = pred > 0
    out = {"pred_ml": round(float(p.sum() * vml), 3)}
    for name, v in sides.items():
        out[f"pred_{name}_ml"] = round(float((pred == v).sum() * vml), 3)
    if ref is None:
        return out
    r = np.asarray(ref) > 0
    if r.shape != p.shape:
        raise ValueError(f"lưới khác nhau: pred {p.shape}, ref {r.shape}")
    tp = int((p & r).sum())
    ps, rs = int(p.sum()), int(r.sum())
    out.update({
        "ref_ml": round(rs * vml, 3), "tp_ml": round(tp * vml, 3),
        "dice": round(2 * tp / (ps + rs), 4) if ps + rs else None,
        "sensitivity": round(tp / rs, 4) if rs else None,
        "ppv": round(tp / ps, 4) if ps else None,
    })
    st = np.ones((3, 3, 3))
    rl, rn = ndi.label(r, structure=st)
    pl, pn = ndi.label(p, structure=st)
    hit_ref = np.unique(rl[p & r])
    hit_pred = np.unique(pl[p & r])
    out.update({"ref_components": rn, "ref_components_hit": int((hit_ref > 0).sum()),
                "pred_components": pn, "pred_components_hit": int((hit_pred > 0).sum())})
    # bên của mask tham chiếu: so với nhãn bên của dự đoán ở chỗ chồng nhau
    if tp:
        vals = pred[p & r]
        out["side_agreement_votes"] = {name: int((vals == v).sum()) for name, v in sides.items()}
    return out
