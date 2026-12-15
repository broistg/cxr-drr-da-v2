# Đặc tả thí nghiệm: P1-M8 Rad-DINO đóng băng + K nhãn, đông đặc, VinDr-PCXR

Ngày viết: 2026-12-13. Người soạn: Thảo Ly. Người duyệt: Thảo Ly, 2026-12-14. Trạng thái: **đã chạy đủ 60 R-K + 15 R-null; còn thiếu đối chứng K1**.

Cập nhật kết quả và rút gọn trình bày 2026-12-16; giữ thiết kế đã đăng ký. Mã: `scripts/run_m8.py`, cấu hình: [m8.yaml](../../configs/m8.yaml). Nhánh R-K là mô tả theo [spec K1](P1-K1-drr-pretrain-klabels.md).

## 1. Câu hỏi

Rad-DINO đóng băng + logistic với K nhãn đích đạt kết quả thế nào so với P-K (DRR rồi tinh chỉnh), L-K (ImageNet đóng băng) và các đối chứng đường tắt?
- **H1 tham chiếu:** R-K cao hơn P-K tại **K=20**.
- **H0:** R-K không cao hơn P-K. M8 có dùng nhãn đích, không phải zero-shot.

## 2. Dữ liệu

- VinDr-PCXR tập gộp **D59**, cùng manifest và `crossfit.csv` 5 fold của K1; kiểm checksum theo [split_checksums.json](../../configs/split_checksums.json), không chia lại.
- **6.261 ảnh = 211 dương + 6.050 âm**, lọc từ 6.461 ảnh crossfit. Dương = có Consolidation, kể cả đồng mắc; âm = chỉ No finding; loại vai trò khác theo [consolidation.yaml](../../configs/signs/consolidation.yaml).
- **15 ô = 5 fold × 3 seed (0,1,2).** Mỗi ô chỉ chấm fold giữ ra; `target_crossfit.split_for_fold` dùng `SPLIT_SEED=0`. Val ngoài fold chỉ chọn ngưỡng phụ; nhãn học lấy từ `train_labeled`, không giao val/fold chấm.
- **K ∈ {10,20,40,all} là số ảnh dương, thêm 3K âm; K chính = 20.** `all` lấy hết dương trong tập học và 3 lần số đó âm, không dùng toàn bộ ảnh âm.
- Dùng đúng `k1.select_labeled` và thứ tự manifest của K1 để các bộ K lồng nhau. Khi ghép đối chứng phải khớp `labeled_ids`, không chỉ seed. Dữ liệu/đầu ra mức ảnh giữ local theo [DATA_ACCESS](../DATA_ACCESS.md).

## 3. Cấu hình

- Backbone `microsoft/rad-dino`, revision khóa trong YAML; luôn đóng băng/eval, không augmentation. FP32, batch 1, tắt autocast/TF32; thiếu VRAM thì dùng CPU, không giảm độ phân giải hoặc đổi precision.
- PNG xám 256 → chia 255 → resize bilinear antialias **518×518** → lặp 3 kênh → chuẩn hóa bằng mean/std của processor. Đây là adapter repo, không phải toàn bộ pipeline AutoImageProcessor.
- Đặc trưng **1.536 chiều** = `pooler_output` (CLS) nối mean patch token. Trích một lần; **logistic L2 C=1**, dùng `k1.logreg_scores`. Scaler chỉ fit trên bộ K nhãn từng ô, không chọn C/PCA/model bằng val/test.
- **60 fit R-K** (15 ô × 4 K) và **15 fit Rnull_20**. Null dùng cùng ID/đặc trưng/scaler/C với R_20, chỉ xáo nhãn học bằng `default_rng([20261213,k,s,20]).permutation(y_train)`; giữ số lớp và nhãn val/chấm.
- Đối chứng K1: P/N/T/L/PL/B0/S theo K và M1_init/NULL_init, chỉ tái dùng khi khớp dữ liệu, ID/nhãn/fold/seed/K và bộ nhãn học. Khởi tạo nguồn theo K1: fold CT = k mod 4, cùng seed. B0 phải cùng K nhãn; không thay bằng mốc B0 tổng hợp. R-null không thay N-K hoặc null M1.

## 4. Chỉ số

- **Chính:** AUROC trung bình 15 ô ở K=20, kèm SD giữa ô và CI 95%. Phụ: AP, đường cong K, AUROC theo fold (trung bình 3 seed).
- Độ nhạy ở đặc hiệu 90%: chọn ngưỡng bằng nhãn val ngoài fold rồi chấm fold giữ ra; báo cả đặc hiệu thực tế. Chỉ số phụ này dùng thêm nhãn val.
- Tại K=20: Δ R−P, R−L, R−B0, R−S và R−Rnull. CI ghép cặp theo `k1.paired_delta`: **1.000 bootstrap, seed 0**, lấy mẫu ảnh trong từng fold, cùng chỉ số cho 3 seed/mọi nhánh; tính chỉ số mỗi ô rồi trung bình.
- CI AUROC/AP dùng cùng cơ chế; bỏ mẫu không tính được, ghi số mẫu hợp lệ. Không xem 3 dự đoán/ảnh là 3 quan sát độc lập. Báo SD Δ, Δ từng fold, số fold Δ ≥ +0,03 và số ô Δ > 0.

## 5. Cách đọc kết quả (đăng ký trước)

- R_20 vượt null riêng khi cận dưới CI Δ > 0; CI chứa 0 là chưa phân biệt được, không phải tương đương. Không chỉ dùng AUROC >0,5 để kết luận.
- Các phép so báo ngưỡng +0,03 và số fold đạt (tham chiếu ≥3/5 fold); giữ nhánh mô tả, không thay luật hiệu quả K1 hoặc suy ra vượt mọi đường tắt từ một phép so.
- Điều kiện “không đọc” của K1: T-all và L-all đều <0,60; kiểm bằng đối chứng thực tế khớp dữ liệu.
- Hoàn tất toàn bộ spec cần đủ 75 fit và các phép so đối chứng. Thiếu ảnh/ô, sai ID/bộ nhãn học, điểm không hữu hạn hoặc lỗi hội tụ: dừng phần tương ứng, không tổng hợp tập con như đầy đủ.
- Không đổi K, seed, C, biểu diễn hoặc hoán vị null sau khi thấy số.

## 6. Rủi ro và kiểm soát

- Nhãn một bác sĩ, âm chỉ No finding. Không suy ra khả năng định vị tổn thương.
- Kiểm gần trùng trên 6.461 ảnh crossfit: cảnh báo nếu >5% ảnh dương có cặp r >0,98 ở fold khác; không tự loại ảnh/đổi fold. Kiểm này không loại trừ tái khám cùng bệnh nhân.
- Lưu cấu hình, hash dữ liệu/model/mã, môi trường, ID bộ nhãn học, scaler/classifier, dự đoán chấm/val và nhãn null trong run. Cache kiểm hash/ID/precision khi dùng lại; máy khác có thể tính mới từ ảnh/checkpoint.

## 7. Kết quả (ghi nhận 2026-12-16)

Run: `outputs/p1_m8_rad_dino_consolidation/d59_run01/`; [báo cáo](../../outputs/p1_m8_rad_dino_consolidation/d59_run01/REPORT.md), [metrics](../../outputs/p1_m8_rad_dino_consolidation/d59_run01/metrics.json). **Đủ 15 ô, 60 R-K + 15 null; bootstrap 1.000/1.000 hợp lệ.** Checksum 15 ô khớp, các fit đạt kiểm hội tụ.

| Nhánh | AUROC TB ± SD | CI 95% AUROC | AP TB | CI 95% AP |
|---|---:|---|---:|---|
| R_10 | 0,796 ± 0,033 | [0,772; 0,823] | 0,253 | [0,223; 0,310] |
| **R_20** | **0,835 ± 0,033** | **[0,808; 0,861]** | **0,332** | **[0,295; 0,399]** |
| R_40 | 0,858 ± 0,017 | [0,831; 0,885] | 0,369 | [0,323; 0,437] |
| R_all | 0,868 ± 0,031 | [0,842; 0,894] | 0,404 | [0,353; 0,474] |
| Rnull_20 | 0,471 ± 0,105 | [0,449; 0,494] | 0,046 | [0,041; 0,063] |

- **Δ R_20−null = +0,364 [CI 95%: +0,327; +0,399]**, SD Δ = 0,109; Δ >0 ở **15/15 ô**, Δ ≥+0,03 ở **5/5 fold**.
- Tại K=20: độ nhạy **0,620**, đặc hiệu thực tế **0,900** trên fold chấm (TB 15 ô; ngưỡng chọn trên val). Các K còn lại lưu trong metrics từng ô.
- K=all dùng **151,153,153,151,151 dương** theo fold 0…4, kèm 3K âm. Chạy RTX 3050 4 GB, FP32; bước đặc trưng **24,01 phút**, không phải tổng thời gian run.
- Gần trùng: **0/211 ảnh dương** có cặp r >0,98 ở fold khác; chưa chứng minh độc lập bệnh nhân. Cohort/hash PNG khớp M7.

| Fold | AUROC R_20 | AUROC Rnull_20 | Δ R_20−null |
|---|---:|---:|---:|
| 0 | 0,826 | 0,481 | +0,345 |
| 1 | 0,852 | 0,394 | +0,458 |
| 2 | 0,858 | 0,587 | +0,271 |
| 3 | 0,798 | 0,448 | +0,350 |
| 4 | 0,843 | 0,447 | +0,396 |

Mỗi fold là TB 3 seed; Δ tính trước khi làm tròn. Revision/hash checkpoint, dữ liệu và phiên bản thư viện nằm trong `provenance.json`/`env.json` của run.

## 8. Kết luận và quyết định

- **R_20 đạt AUROC 0,835; AP 0,332 và vượt null riêng**, với cận dưới CI Δ +0,327 >0. Giữ K=20 là kết quả chính; các K khác mô tả đường cong.
- **Chưa kết luận R_20 hơn P_20 hoặc vượt các đường tắt.** Còn thiếu đối chứng K1 khớp để tính Δ với P/L/B0/S và kiểm điều kiện T-all/L-all <0,60; chưa hoàn tất toàn bộ spec.
- Giữ nguyên cấu hình, bổ sung phép so khi có artifact phù hợp. Ghi nhận [D75](../DECISIONS.md#d75); không thay luật kết luận K1.
