"""Dừng sớm theo chỉ tiêu chọn checkpoint (P1-T1/T3/T5, đăng ký 2026-12-02).

Checkpoint vẫn được chọn theo chỉ tiêu cũ (AUROC `source_val`, hoặc Dice cho T5); dừng sớm chỉ cắt các epoch sau đó khi chỉ tiêu không cải thiện
`patience` epoch liên tiếp. Quỹ đạo huấn luyện đến lúc dừng giống hệt run đủ epoch (lịch học cosine vẫn tính theo tổng số epoch đặt trước), nên checkpoint chọn
khác run đủ epoch chỉ khi có đỉnh MUỘN sau `patience` epoch không cải thiện (ví dụ khi tốc độ học giảm về cuối lịch cosine).
"""
from __future__ import annotations

from typing import Optional


def should_stop(ep: int, last_improve: int, patience: Optional[int], min_epoch: int = 0) -> bool:
    """True nếu đã `patience` epoch kể từ lần cải thiện gần nhất và đã qua `min_epoch` (ví dụ giai đoạn khởi động của nhánh a1)."""
    return bool(patience) and ep >= min_epoch and ep - last_improve >= patience
