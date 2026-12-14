# Kế hoạch kiểm định ngoài: dữ liệu bệnh viện Nhi Đồng 2 (CHỈ SPEC, chưa có dữ liệu)

Ngày viết: 2026-12-14  Người viết: đề xuất cho nhóm  Người duyệt: ___ (TS. Sách và bác sĩ Nhi Đồng 2: ___)  Trạng thái: **nháp**. Chỉ có hiệu lực khi có dữ liệu và thỏa thuận sử dụng; chưa chạy gì.

## 1. Mục tiêu
Có một kiểm định ngoài, một lần, trên ảnh bệnh viện mà không mô hình nào đã thấy, để kiểm chứng kết luận K1/K2: DRR có giá trị khi có K nhãn đích, và nguồn không kém nguồn thật. Đây là phần mạnh nhất cho báo cáo (khác VinDr-PCXR đã dùng nhiều lần cho chọn thiết kế).

## 2. Đóng băng TRƯỚC khi mở dữ liệu
- Mô hình: P-K, A-K, T-K ở K = 20 (cùng cấu hình K1/K2: 300 bước, batch 32, lr 1e-4, wd 1e-4); khởi tạo M1/R1/ImageNet; ensemble E_PA nếu K3a đạt. Không dò siêu tham số, không chọn lại checkpoint.
- Tập K = 20 nhãn có nhãn: lấy từ một **tập huấn luyện/hiệu chỉnh của bệnh viện** (tách theo bệnh nhân) hoặc, nếu chưa có, từ VinDr (zero-shot sang bệnh viện). Hai chế độ báo cáo riêng: (i) zero-shot (mô hình đã tinh chỉnh trên VinDr K = 20, không nhãn bệnh viện); (ii) K nhãn bệnh viện (K = 20, 5 bộ ngẫu nhiên cố định trước).
- Dấu hiệu: đông đặc trước (cùng định nghĩa nhãn với VinDr: hộp bác sĩ / nhãn chuyên gia; bác sĩ Nhi Đồng 2 xác nhận định nghĩa trước khi gán nhãn).
- Chỉ số chính: AUROC, CI 95% bootstrap theo **bệnh nhân**; phụ: độ nhạy ở đặc hiệu 90% với ngưỡng cố định từ tập hiệu chỉnh (không từ tập kiểm).
- Tập kiểm: dùng đúng một lần; nếu phải sửa mô hình sau khi thấy số thì tập kiểm đó cháy, ghi vào DECISIONS.

## 3. Luật đọc [đăng ký trước, khi duyệt]
- P-K đạt AUROC ≥ 0,70 với cận dưới CI > 0,60 → "chuyển được sang bệnh viện" (cho đông đặc).
- P-K − T-K cận dưới CI > 0 → "giá trị DRR khi có K nhãn được tái lập ngoài VinDr".
- Ngược lại: báo cáo trung thực, không đọc thêm. Nếu số ca dương < 30: chỉ mô tả, không đọc theo luật.

## 4. Dữ liệu, đạo đức, vận hành
- Cần: số ảnh dự kiến (≥ 30 dương), tuổi, tư thế, định dạng (DICOM/PNG), ẩn danh, văn bản cho phép sử dụng và nơi lưu (máy nào, thời hạn), người gán nhãn (≥ 1 bác sĩ nhi; lý tưởng 2 người + đồng thuận).
- Không đưa ảnh bệnh viện lên Kaggle/Colab/Modal/cloud khi chưa có văn bản cho phép; ghi nhật ký truy cập như `docs/ACCESS_REGISTER.md`.
- Sự khác biệt dự kiến cần ghi: thiết bị chụp, tư thế, tuổi, tỉ lệ dương; không điều chỉnh mô hình theo chúng sau khi thấy tập kiểm.

## 5. Việc cần nhóm quyết
Ai liên hệ bệnh viện; ngày dự kiến có dữ liệu; chế độ (i) hay (ii) ưu tiên; xác nhận định nghĩa nhãn đông đặc với bác sĩ.
