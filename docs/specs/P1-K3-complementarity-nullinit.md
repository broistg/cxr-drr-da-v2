# Đặc tả thí nghiệm: P1-K3 (a) ensemble P-K + A-K, (b) khởi tạo Null-R1 (đông đặc, VinDr-PCXR)

Ngày viết: 2026-12-14  Người viết: đề xuất cho nhóm  Người duyệt: ___ (điền tên và ngày; TS. Sách duyệt: ___)  Trạng thái: **nháp**, chờ nhóm duyệt TRƯỚC khi chạy. Chưa có số K3.
**Bối cảnh trung thực:** hướng này chọn SAU khi thấy số K1 (D68), K2 (D69) và X1 (D70); mọi luật ở mục 4 viết trước khi chạy K3b và trước khi tính K3a. Ghi "[đăng ký trước K3]" chứ không phải "đăng ký trước toàn đồ án".

## 1. Câu hỏi
K2 cho kết quả "DRR không kém thật": A-K (R1 thật) 0,743 và P-K (DRR) 0,755 ở K = 20, Δ = −0,012. Hai câu hỏi còn lại cho lập luận báo cáo:
- **K3a (bổ sung):** hai nguồn khác bản chất (DRR từ CT, X-quang người lớn thật) có sai số khác nhau không? Nếu trung bình hai mô hình hơn trung bình hai mô hình cùng nguồn thì DRR mang thông tin mà nguồn thật không có (và ngược lại): đây là cách khẳng định "DRR có giá trị riêng" mạnh hơn "không kém".
- **K3b (khởi tạo không nhãn):** lợi ích khởi tạo của A-K so với ImageNet (T-K) đến từ nhãn thật của R1 hay từ việc đã tiền huấn luyện trên ảnh X-quang? Cùng logic P-K so với N-K của K1, áp cho nguồn thật. Trả lời "phần nào của lợi ích là dấu hiệu, phần nào là thống kê ảnh".

## 2. Thiết kế
**K3a** (không GPU, không chạy thêm): dùng `predictions.csv` có sẵn của K1 (`outputs/p1_k1`) và K2 (`outputs/p1_k2`), 15 ô. Trộn = trung bình hạng trong từng ô (không cần hiệu chuẩn):
- E_PA = (P-K + A-K)/2, cùng ô (k, s): hai nguồn, cùng bộ K nhãn đích.
- E_PP = (P-K seed s + P-K seed s+1 mod 3)/2 và E_AA tương tự: ensemble cùng nguồn, số mạng bằng nhau. Hai seed khác nhau thì khác cả checkpoint khởi tạo và bộ K nhãn nên E_PP/E_AA có phần đa dạng hơn E_PA: phép so này **thận trọng** (bất lợi cho E_PA).
- Mô tả thêm: tương quan hạng P-K và A-K, E_PA so với từng mô hình đơn, theo K.

**K3b** (GPU, ~1–2 giờ): nhánh `AN` trong `scripts/train_k1.py` (`--arms AN`), khởi tạo từ Null-R1 `outputs/p1_r1/r1_consolidation_f{k mod 4}_s0_shuffled/best.pt` (4 run có sẵn: chỉ seed 0, fold giữ ra 0–3). **Quy tắc cố định trước:** ô (k, s) dùng Null-R1 của fold k mod 4, seed 0, cho mọi s; seed s chỉ đổi chuỗi batch tinh chỉnh và bộ K nhãn (như K1/K2). Cùng 15 ô, bộ K nhãn, 300 bước, cấu hình K1; ghép cặp với A/P/T/N có sẵn. Không chạy lại nhánh khác.
Mã: `src/drr_pipeline/k3.py`, `scripts/summarize_k3.py`, `r1_run_name(..., null=True)` và `check_r1_run(..., null=True)` trong `k1.py`, suite `configs/suites/p1_k3b.yaml`.

## 3. Chỉ số
Chính: Δ AUROC ghép cặp theo ô ở K = 20, CI 95% bootstrap theo ảnh chấm (1.000 lần; cùng `paired_delta` của K1). Báo SD giữa ô, Δ theo fold đích, số ô Δ > 0.

## 4. Cách đọc kết quả [đăng ký trước K3], K = 20
**K3a.** ENS_DELTA = 0,01.
- **Bổ sung:** E_PA − E_PP và E_PA − E_AA đều có cận dưới CI > 0, Δ TB ≥ +0,01 và Δ ≥ +0,01 ở ≥ 3/5 fold đích.
- **Không bổ sung:** cận trên CI của E_PA − E_PP hoặc E_PA − E_AA < 0.
- **Không kết luận:** còn lại (đa dạng nguồn chưa chứng minh). Không thêm seed hay đổi ngưỡng.
- **Không đọc:** loss tinh chỉnh P/A không giảm. Ô thiếu: chỉ mô tả.
**K3b.** Hai phép so đăng ký: A-K − AN-K (nhãn R1 có ích?) và AN-K − T-K (ảnh thật không nhãn có ích?).
- A − AN: CI loại 0, Δ ≥ +0,03, ≥ 3/5 fold → "nhãn thật của R1 là phần đóng góp" (nếu AN − T cận dưới CI ≤ 0) hoặc "cả nhãn thật lẫn ảnh thật không nhãn đều góp" (nếu AN − T cận dưới CI > 0).
- A − AN không đạt và AN − T cận dưới CI > 0 → "lợi ích khởi tạo không đến từ nhãn R1: thống kê ảnh/tiền tinh chỉnh, không phải dấu hiệu".
- Còn lại: "không kết luận". Không đọc nếu loss AN không giảm hoặc T-K ở K = tất cả < 0,60.
Mô tả (không luật): AN − N-K, AN − P-K, AUROC Null-R1 trước tinh chỉnh (kỳ vọng ≈ 0,5; nếu > 0,60 thì khởi tạo null rò tín hiệu, ghi chú).

## 5. Rủi ro và giới hạn
- K3b chỉ có MỘT checkpoint Null-R1 mỗi fold (seed 0) dùng cho cả 3 seed: 3 seed không độc lập về khởi tạo, SD giữa ô thấp hơn thực tế; CI bootstrap theo ảnh chấm không bao phần phương sai khởi tạo. Đọc kết quả nhẹ tay.
- Null-R1 xáo nhãn huấn luyện nhưng vẫn học thuộc nhiễu 30 epoch (chọn checkpoint bằng nhãn NIH giữ ra thật nên gần tiền huấn luyện ngẫu nhiên): "không nhãn" nghĩa là nhãn vô nghĩa, không phải tiền huấn luyện tự giám sát.
- K3a trộn hạng, không huấn luyện lại; không chứng minh ensemble có ích lâm sàng. Cả hai: chỉ đông đặc, VinDr-PCXR, ~42 ảnh dương mỗi fold đích, nhãn một bác sĩ, không có patient_id.

## 6. Việc trước khi chạy
1. Duyệt spec (điền người duyệt, ngày). 2. Kiểm `outputs/p1_r1/r1_consolidation_f{0..3}_s0_shuffled/best.pt` có đủ 4 file.
3. K3a: `python scripts/summarize_k3.py --part a` (không cần GPU; ghi `outputs/p1_k2/_summary_k3a.md`).
4. K3b: `python scripts/run_suite.py configs/suites/p1_k3b.yaml --dry-run`, rồi chạy thật (local hoặc Modal; VinDr theo quy định DUA); tổng hợp: `python scripts/summarize_k3.py --part b`.
