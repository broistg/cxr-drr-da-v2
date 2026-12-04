# Sổ truy cập dữ liệu (cập nhật khi có thay đổi)

Mỗi dòng: ai đã tự ký/được cấp quyền. Trạng thái: `chưa` / `đã gửi` / `đã ký` / `không cần` (chỉ xem kết quả tổng hợp). Chỉ ghi tên và ngày; không ghi mật khẩu, token, email.
Cập nhật gần nhất: 2026-11-16. Các ô chưa biết để `?` (người phụ trách điền).

| Bộ dữ liệu | Thảo Ly | Công Vinh | Thiên Hữu | Tiến Đạt | Thầy | Bác sĩ | Đường dẫn trên máy lab / nhóm hệ thống |
|---|---|---|---|---|---|---|---|
| VinDr-PCXR (restricted) | ? | ? | ? | đã có (ngày ?) | ? | ? | ? |
| VinDr-CXR (credentialed) | chưa | chưa | chưa | chưa | ? | ? | |
| MS-CXR + MIMIC-CXR-JPG | chưa | chưa | chưa | chưa | ? | ? | |
| CT-RATE (HF) | ? | ? | ? | ? | ? | ? | |
| ReXGroundingCT (HF) | ? | ? | ? | ? | ? | ? | |
| SIIM-ACR (Kaggle) | ? | ? | ? | ? | ? | ? | |
| PTX-498 (Zenodo, mở) | không cần | không cần | không cần | không cần | không cần | không cần | |
| EFA-Net (xin tác giả) | ? | ? | ? | ? | ? | ? | |

## Quyết định về việc dùng dịch vụ đám mây (ghi 2026-12-04)
- **VinDr-PCXR lên Modal (Volume `cxr-drr-data`) để chạy P1-LMMD (`docs/specs/P1-LMMD-m5-v2.md`):** Công Vinh cho phép trong phiên làm việc ngày 2026-12-04. **Chưa có xác nhận bằng văn bản của PhysioNet** (`ACCESS_VINDR_PCXR.md` mục 6 vẫn còn mở): nếu cần, hỏi contact@physionet.org và lưu thư trả lời tại đây.
- Điều kiện nên giữ (đề xuất, chưa được nhóm xác nhận): Volume chỉ nằm trong không gian Modal mà mọi thành viên có quyền đều đã ký DUA (thoả thuận là cá nhân, cấm chia sẻ quyền truy cập); không công khai Volume; không chép ảnh về kho mã hay HF; xoá Volume dữ liệu VinDr sau khi xong thí nghiệm và ghi ngày xoá vào đây.
- **Đã đưa lên (2026-12-04):** VinDr-PCXR (9.125 PNG 256×256, `manifest.csv`, `crossfit.csv`, nhãn hộp `annotations_*.csv`) lên Volume Modal `cxr-drr-data` trong workspace `congvinh-doan1604` (Công Vinh xác nhận workspace chỉ có một mình bạn ấy). `check` trên Volume: đủ dữ liệu, 0 PNG thiếu.
- Ngày xoá Volume: ___

