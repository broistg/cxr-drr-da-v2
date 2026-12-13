# Đặc tả thí nghiệm: P1-K2 khởi tạo từ nguồn X-quang thật (R1) rồi tinh chỉnh với K nhãn đích (đông đặc, VinDr-PCXR)

Ngày viết: 2026-12-13  Người viết: đề xuất cho nhóm  Người duyệt: ___ (điền tên và ngày; TS. Sách duyệt: ___)  Trạng thái: **nháp**, chờ nhóm duyệt TRƯỚC khi viết mã và chạy. Chưa có số K2.
Tên nhánh "A-K" (adult real) để không trùng "R-K" (Rad-DINO, mô tả) của K1.

## 1. Câu hỏi
K1 (D68) cho thấy DRR là khởi tạo tốt hơn ImageNet và hơn DRR nhãn xáo khi có K nhãn đích, nhưng không có đối chứng "nguồn thật". R1 (D67) cho thấy nguồn người lớn thật zero-shot tốt hơn M1 (0,684 so với 0,615). Câu hỏi: khi có K nhãn đích, khởi tạo từ nguồn thật (R1) có cho AUROC cao hơn, bằng, hay thấp hơn khởi tạo từ DRR (M1)?
H1 (DRR còn giá trị riêng): A-K không hơn P-K. H2 (thật ≥ DRR): A-K hơn P-K. Cả hai chiều đều là kết quả hợp lệ; bối cảnh: **hướng này chọn sau khi thấy số K1 và R1**; mọi luật ở mục 4 viết trước khi chạy.

## 2. Thiết kế
- Dùng đúng 15 ô và bộ K nhãn của K1 (cùng (fold đích k, seed s), cùng hoán vị nhãn và `neg_ratio`; `select_labeled` tất định theo (k, s, K)), nên ghép cặp trực tiếp với P-K, T-K, N-K đã có. **Không chạy lại P/N/T.**
- **A-K:** khởi tạo từ `best.pt` của run R1 (`outputs/p1_r1/r1_consolidation_f{k mod 4}_s{s}`; cùng quy tắc ghép fold nguồn `k mod 4` với K1), tinh chỉnh toàn mạng đúng cấu hình K1 (300 bước, batch 32, AdamW lr 1e-4, wd 1e-4, cosine, `pos_weight` 3, checkpoint bước cuối). K ∈ {10, 20, 40, tất cả}, K chính = 20: 15 ô × 4 K = 60 run ngắn.
- Không rò rỉ: R1 chỉ thấy NIH người lớn (chọn checkpoint bằng NIH giữ ra), chưa thấy ảnh VinDr nào.
- Cần mã: thêm nhánh "A" vào `train_k1.py` (cờ `--arms A`, `--init-root-r1`), thêm vào `summarize_k2` (hoặc mở rộng `summarize_k1`). Không đổi mã nhánh đã chạy; một test kiểm tính tất định của bộ K nhãn giữa các lần chạy (cùng danh sách ảnh với `labeled_ids` của K1).
- Chi phí: khoảng 60 run × 1–2 phút ≈ 1–2 giờ GPU.

## 3. Chỉ số
Chính: Δ ghép cặp theo ô A-K − P-K ở K = 20; CI 95% bootstrap theo ảnh chấm (1.000 lần, cùng cách K1 mục 4); báo SD giữa ô, Δ theo fold đích, số ô Δ > 0. Phụ: A-K − T-K (có thật khởi tạo ImageNet kém hơn), A-K − N-K; đường cong theo K; tầng MONOCHROME1; NIH nhi (mô tả).

## 4. Cách đọc kết quả (đăng ký trước)
Ở K = 20, EQ = 0,03 (cùng ngưỡng R1):
- **Thật hơn DRR:** cận dưới CI của A-K − P-K > 0 và Δ ≥ +0,03 ở ≥ 3/5 fold đích.
- **DRR không kém thật:** cận trên CI của A-K − P-K < +0,03 (A-K không hơn P-K đủ nhiều; gồm cả trường hợp A-K thấp hơn).
- **Không kết luận:** các trường hợp còn lại; không thêm K hay seed, không đổi ngưỡng.
- **Không đọc:** loss A-K không giảm (lỗi), hoặc T-K ở K = tất cả < 0,60 (như K1 mục 5).
- Tiền điều kiện mô tả: A-K − T-K ở K = 20 (nếu ≤ 0 thì khởi tạo R1 chưa hữu ích hơn ImageNet; ghi chú, không đổi luật).
- Cách phát biểu: "thật hơn DRR" chỉ cho thí nghiệm này (đông đặc, VinDr-PCXR, nguồn NIH người lớn nhãn máy, nguồn khác cỡ mẫu với DRR); không suy ra cho dấu hiệu khác hay nguồn thật khác.

## 5. Rủi ro
Nguồn R1 và M1 khác số ca dương và loại nhãn (nhãn máy so với nhãn hộp); nguồn R1 lệch tư thế (đã kiểm ở R1, giữ ra PA 0,850); không loại được rò rỉ bệnh nhân VinDr (như K1). Không dò siêu tham số trên fold chấm.

## 6. Việc trước khi chạy
1. Nhóm và TS. Sách duyệt (K chính, luật mục 4); ghi tên và ngày ở dòng đầu.
2. Xác nhận 12 `best.pt` R1 trong `outputs/p1_r1` (tải về từ Volume nếu cần).
3. Mã nhánh A + test; một run thử.
4. 60 run; tổng hợp; điền mục 7–8 và `docs/DECISIONS.md`.

## 7. Kết quả (điền sau khi chạy)
Chưa chạy.

## 8. Kết luận và quyết định
Theo mục 4.
