# Đặc tả thí nghiệm: P1-K1 tiền huấn luyện DRR rồi tinh chỉnh với K nhãn đích (đông đặc, VinDr-PCXR)

Ngày viết: 2026-12-11  Người viết: Claude (đề xuất cho nhóm)  Người duyệt: ___  Trạng thái: nháp (chờ nhóm và TS. Sách duyệt TRƯỚC khi viết mã và chạy)
Mã dự kiến (CHƯA viết): `--init-ckpt`, `--k-pos`, `--neg-ratio` cho `train_cls.py` nhánh a2; `scripts/diag/` tổng hợp K1; tái dùng `b0.py` và `diagnose.py m1-stack`.

## 1. Câu hỏi
H1: khi có một ít nhãn đích, khởi tạo bằng mô hình đã học trên DRR (M1) cho AUROC cao hơn khởi tạo ImageNet, và cao hơn các đường tắt rẻ hơn dùng cùng K nhãn (logistic trên yếu tố ngoài tổn thương; điểm M1 + metadata).
H0: DRR không thêm giá trị so với khởi tạo ImageNet hoặc so với đường tắt rẻ khi có K nhãn đích.
Bối cảnh (số đã có): M1 N = tất cả trên VinDr-PCXR 0,615, dưới B0 crossfit (cận trên 0,688); M1 chỉ-nguồn đã hết đường cải thiện phía nguồn (M1b, T5). Phân tích sau khi thấy số (`m1-stack`): M1 + metadata cho 0,688 với nhãn đích của các fold khác, nên "có K nhãn đích" là chế độ mà DRR đã cho thấy tín hiệu bổ sung. Thí nghiệm này hỏi chế độ đó trực tiếp và có đối chứng.

## 2. Dữ liệu
- Dấu hiệu: đông đặc (`configs/signs/consolidation.yaml`); đích VinDr-PCXR tập gộp cross-fit (`crossfit.csv`, 211 dương, âm = No finding), cùng fold như T1. Fold đích chỉ để chấm; nhãn lấy từ ảnh **ngoài fold**.
- Khởi tạo từ các `best.pt` M1 N = tất cả của T1 (chọn `source_val`; chưa thấy nhãn đích khi huấn luyện, nên không rò rỉ) và các `best.pt` null N = tất cả của T1.
- NIH nhi (đông đặc) làm đích xác nhận phụ, chấm không huấn luyện lại: dùng cùng mô hình tinh chỉnh (mô tả, không có ngưỡng).
- Giấy phép: VinDr-PCXR chỉ chạy trong nhóm (DUA); không lên Kaggle/Colab/cloud ngoài. DRR phái sinh không chia sẻ ngoài nhóm (chờ tác giả CT-RATE).
- Chưa kiểm: cross-fit chia theo ảnh, chưa có `patient_id` (D59); một bệnh nhân nhiều ảnh có thể nằm ở cả tập nhãn và tập chấm. Rò rỉ này làm tăng cả các nhánh học-từ-nhãn-đích lẫn B0-K; cần kiểm bằng `patient_id` hoặc ghi rõ khi báo cáo.

## 3. Cấu hình
**K** = số ảnh **dương** có nhãn (K nhỏ theo ảnh tổng sẽ gần như không có dương: 211/6.461 = 3,3%). Mỗi lần lấy K ảnh dương và `neg_ratio` = 3 lần số ảnh âm, ngẫu nhiên từ ngoài fold, theo (fold, seed, K); bộ nhãn dùng chung cho mọi nhánh để ghép cặp. K ∈ {10, 20, 40, tất cả (~158)}; **K chính = 20** (đăng ký trước); K = tất cả là "Trần".

| Nhánh | Mô tả | Chi phí |
|---|---|---|
| **P-K** | Khởi tạo từ `best.pt` M1, tinh chỉnh toàn mạng với K nhãn | 12 M1 × 4 K |
| **N-K** (đối chứng) | Khởi tạo từ `best.pt` null (nhãn xáo trên DRR), tinh chỉnh cùng cách | 12 × 4 K |
| **T-K** | Khởi tạo ImageNet, huấn luyện với K nhãn (nhánh a2 sẵn có) | 12 × 4 K |
| **B0-K** | Logistic L2 trên yếu tố ngoài tổn thương, huấn luyện với cùng K nhãn (CPU) | rẻ |
| **S-K** | Logistic trên [điểm M1 trung bình các run + metadata], cùng K nhãn (cách `m1-stack`, nhưng K nhãn) | rẻ |

- Tinh chỉnh: `lr` 1e-4, `wd` 1e-4, 15 epoch, `pos_weight` như a2, **checkpoint = epoch cuối** (không chọn theo nhãn đích: K nhỏ, tập chọn sẽ rò rỉ); cố định trước khi chạy, không dò siêu tham số trên fold chấm. 3 seed × 4 fold = 12 cặp (fold, seed) như T1.
- Số run mới: 3 nhánh mạng × 4 K × 12 = 144 run ngắn (mỗi run ≤ ~630 ảnh, vài phút GPU), không cần render DRR mới.
- Chọn K, siêu tham số, nhánh đối chứng: cố định ở đây, không đổi sau khi thấy số.

## 4. Chỉ số
- Chính: AUROC trên fold đích (ảnh ngoài các ảnh có nhãn), K = 20. Phụ: đường cong theo K; AP; độ nhạy tại độ đặc hiệu 90%.
- Thống kê: Δ ghép cặp theo (fold, seed) cho P-K − T-K, P-K − N-K, P-K − B0-K, P-K − S-K; CI 95% bootstrap theo ảnh chấm (ghép cặp), và SD giữa 12 cặp. Báo Δ theo fold.

## 5. Cách đọc kết quả (đăng ký trước)
- **DRR có giá trị khi có K nhãn** khi đủ tất cả ở K = 20: (a) P-K − T-K ≥ +0,03 ở ≥ 3/4 fold và CI ghép cặp loại 0; (b) P-K − N-K > 0, CI loại 0 (không phải "bất kỳ tiền huấn luyện nào"); (c) P-K − B0-K > 0, CI loại 0; (d) P-K − S-K ≥ 0 với CI không loại trừ (cận dưới > −0,02) **hoặc** P-K > S-K: nếu đường tắt rẻ S-K bằng hoặc hơn thì không cần tinh chỉnh toàn mạng.
- **Vượt đường tắt**: P-K (K = 20) > 0,688 (cận trên B0 crossfit của T1) **và** thắng B0-K theo (c). Khi cả hai đúng mới nói "học được thứ ngoài metadata"; nếu P-K chỉ ngang S-K, nói rõ là M1 bổ sung metadata, không nói là phát hiện tổn thương.
- **Không có giá trị** khi cận trên CI của P-K − T-K < +0,03 ở K = 20 **hoặc** (b) không đạt (null cũng giúp ngang M1).
- **Không kết luận** trong các trường hợp còn lại (không thêm run K khác, không đổi ngưỡng).
- **Không đọc** khi Trần (T-K, K = tất cả) < 0,688: giám sát trên nhãn đích đầy đủ còn dưới B0, nên nhãn/dữ liệu đích là giới hạn, không phải tiền huấn luyện.
- **Điều kiện dừng:** (a) N-K ≈ P-K ở mọi K (cả hai chỉ học từ nhãn đích); (b) loss không giảm trong tinh chỉnh (lỗi); (c) thiếu đĩa/GPU.
- Đường cong theo K chỉ mô tả; chỉ K = 20 có luật kết luận.

## 6. Rủi ro và kiểm soát
- **Đường tắt metadata:** tinh chỉnh trên nhãn đích học được tuổi, MONOCHROME1, độ sáng, kích thước. Kiểm soát: B0-K và S-K cùng K nhãn; báo theo tầng (tuổi, MONOCHROME1) như `m1-strata`.
- **K nhỏ, nhiễu cao:** 12 cặp, bộ nhãn mẫu ngẫu nhiên: giữa-bộ-nhãn dao động lớn; báo SD, đọc theo fold. K = 10 chỉ mô tả.
- **Rò rỉ theo bệnh nhân** (mục 2) và **nhãn một bác sĩ** (đã biết).
- **Không so với Giai đoạn 0** (ít dương mỗi fold hơn, D59).
- **Phân tích sau khi thấy số:** việc chọn hướng này xuất hiện sau khi thấy M1 + metadata = 0,688; ghi vào báo cáo là đề xuất sau khi thấy số, nhưng mọi luật ở mục 5 được viết trước khi chạy.
- Tương quan với M8 (Rad-DINO + K nhãn, PROTOCOL) và M7: nên chạy M8 cùng K làm đường tham chiếu mạnh hơn T-K (spec riêng); nếu M8 ≥ P-K, giá trị của DRR là "không cần mô hình nền".

## 7. Kết quả (điền sau khi chạy)
Chưa chạy.

## 8. Kết luận và quyết định
Theo mục 5. Nếu "DRR có giá trị khi có K nhãn", hướng tiếp là tiền huấn luyện DRR dài hơn/nhiều tư thế rồi tinh chỉnh; nếu không, kết thúc nhánh DRR cho đông đặc và chuyển trọng tâm báo cáo sang các kết quả âm và phân tích M1 + metadata.

## 9. Việc còn thiếu trước khi chạy
- Duyệt của nhóm và TS. Sách (K chính, đối chứng, ngưỡng).
- Mã: `--init-ckpt` (nạp `best.pt`, không nạp trạng thái tối ưu), `--k-pos`/`--neg-ratio` (lấy mẫu có seed, ghi danh sách ảnh vào `metrics.json`), tổng hợp ghép cặp P-K/N-K/T-K/B0-K/S-K.
- Kiểm `patient_id` hoặc ghi rõ giới hạn; xác nhận `best.pt` của 12 run M1 và null còn trên máy chạy.
