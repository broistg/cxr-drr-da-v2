# Đặc tả thí nghiệm: P1-K1 tiền huấn luyện DRR rồi tinh chỉnh với K nhãn đích (đông đặc, VinDr-PCXR)

Ngày viết: 2026-12-11 (sửa đổi 1 cùng ngày, trước khi viết mã và chạy: xem mục 10)  Người viết: đề xuất cho nhóm  Người duyệt: ___ (điền tên và ngày; TS. Sách duyệt: ___)  Trạng thái: đã duyệt theo EXPERIMENT_DESIGN_OVERVIEW 2026-12-12, chờ ghi tên và ngày; mã đã viết, chưa chạy
Mã (viết 2026-12-12, mục 9b): `scripts/train_k1.py` (mọi nhánh của một ô, gồm probe L/PL/B0/S), `src/drr_pipeline/k1.py`, `scripts/summarize_k1.py`, `scripts/diag/k1_neardup.py`. Tái dùng `b0.py`, `target_crossfit.split_for_fold`.

## 1. Câu hỏi
H1: khi có một ít nhãn đích, khởi tạo bằng mô hình đã học trên DRR (M1) cho AUROC cao hơn khởi tạo ImageNet (tinh chỉnh toàn mạng **và** probe tuyến tính đóng băng), và cao hơn các đường tắt rẻ dùng cùng K nhãn (logistic trên yếu tố ngoài tổn thương; điểm M1 + metadata).
H0: DRR không thêm giá trị so với ImageNet hoặc so với đường tắt rẻ khi có K nhãn đích.
Bối cảnh (số đã có): M1 N = tất cả trên VinDr-PCXR 0,615, dưới B0 cross-fit (cận trên 0,688); các sửa phía nguồn (M1b) và định vị (T5) không qua luật. Phân tích sau khi thấy số (`m1-stack`): M1 + metadata 0,688 so với metadata 0,643, dùng nhãn đích của các fold khác. Vì vậy "có K nhãn đích" là chế độ duy nhất mà DRR đã cho thấy tín hiệu bổ sung; thí nghiệm này hỏi chế độ đó trực tiếp và có đối chứng. **Hướng này được chọn sau khi thấy số**; mọi luật ở mục 5 viết trước khi chạy.

## 2. Dữ liệu
- Dấu hiệu: đông đặc (`configs/signs/consolidation.yaml`); đích VinDr-PCXR tập gộp cross-fit (`crossfit.csv`, 5 fold đích, 211 dương, âm = No finding). Với fold đích k: chấm ảnh của fold k; ảnh có nhãn lấy từ `train_labeled` của `split_for_fold(..., k)` (ngoài fold k), không bao giờ từ fold k.
- **Ô thí nghiệm = (fold đích k, seed s), k ∈ {0..4}, s ∈ {0, 1, 2}: 15 ô.** Khởi tạo P-K của ô (k, s) = `best.pt` của run M1 N = tất cả T1 với fold CT nguồn `k mod 4`, seed s (M1 chưa thấy ảnh đích nào nên ghép nào cũng không rò rỉ; quy tắc này cố định trước). N-K dùng run null tương ứng. Mỗi ảnh đích được chấm bởi 3 ô (3 seed).
- Checkpoint (chung với T6, mục 0a): ưu tiên `best.pt` của T1 (seed 0–2); nếu không còn thì chạy lại 12 M1 + 12 null `nall` đúng cấu hình T1 (24 run) TRƯỚC khi chạy K1. Quyết định ghi vào mục 7 trước khi thấy số K1.
- NIH nhi (đông đặc): chấm các mô hình P-K, T-K ở K = 20 (mô tả, không ngưỡng).
- Giấy phép: VinDr-PCXR chỉ chạy trên máy của người đã ký DUA hoặc Volume Modal đã ghi ở `ACCESS_REGISTER.md`; không lên Kaggle/Colab. DRR không chia sẻ ngoài nhóm.
- **Kiểm rò rỉ theo bệnh nhân (bắt buộc trước khi chạy, CPU):** manifest chưa có `patient_id`. Tính tương quan ảnh thu nhỏ 32 × 32 giữa mỗi ảnh dương và mọi ảnh của các fold khác; cặp có r > 0,98 coi là gần trùng. Ghi số ảnh dương có cặp gần trùng ở fold khác. Không loại ảnh nào (giữ `crossfit.csv` đã băm); nếu > 5% ảnh dương có cặp gần trùng, mọi kết luận "vượt đường tắt" ghi kèm cảnh báo rò rỉ.

## 3. Cấu hình
**K** = số ảnh **dương** có nhãn; thêm `neg_ratio` = 3 lần số ảnh âm, lấy ngẫu nhiên từ `train_labeled` theo (k, s, K) với seed cố định; danh sách ảnh ghi vào `metrics.json`. Cùng một bộ nhãn cho mọi nhánh trong một (k, s, K) để ghép cặp. K ∈ {10, 20, 40, tất cả}; **K chính = 20**. K = tất cả (~168 dương + 3× âm) là "Trần có giới hạn" (cùng `neg_ratio`, không dùng hết ~4.800 ảnh âm).

| Nhánh | Mô tả | Run |
|---|---|---|
| **P-K** | Khởi tạo từ `best.pt` M1, tinh chỉnh toàn mạng | 15 ô × 4 K = 60 |
| **N-K** | Khởi tạo từ `best.pt` null (nhãn xáo trên DRR), tinh chỉnh cùng cách | 60 |
| **T-K** | Khởi tạo ImageNet, tinh chỉnh cùng cách (nhánh a2) | 60 |
| **L-K** | ResNet-18 ImageNet đóng băng (GAP 512-d) + logistic L2 (C = 1, chuẩn hoá đặc trưng) | CPU/GPU suy luận |
| **PL-K** (mô tả) | Đặc trưng M1 đóng băng + cùng logistic | suy luận |
| **B0-K** | Logistic trên 7 yếu tố B0 (`b0.py`), cùng K nhãn | CPU |
| **S-K** | Logistic trên [logit điểm M1 của run khởi tạo, metadata B0], cùng K nhãn | CPU |
| R-K (tuỳ chọn, mô tả) | Rad-DINO đóng băng + logistic (M8 của PROTOCOL); chỉ làm nếu còn thời gian | suy luận |

- **Tinh chỉnh (P-K, N-K, T-K):** **300 bước tối ưu cố định** (batch 32, lấy mẫu có hoàn lại từ tập K nhãn), AdamW lr 1e-4, wd 1e-4, cosine trên 300 bước, `pos_weight` = 3, tăng cường mặc định của a2. Checkpoint = bước cuối (không chọn bằng nhãn đích). Số bước cố định thay "15 epoch" để mọi K có cùng số bước cập nhật (15 epoch với K = 10 chỉ ~30 bước, làm ImageNet thiệt hơn tiền huấn luyện).
- Tổng: 180 run ngắn (~1–2 phút/run trên L4/A100) ≈ 4–6 giờ GPU, không render DRR.
- Mọi lựa chọn ở mục này cố định; không dò siêu tham số trên fold chấm.

## 4. Chỉ số
- Chính: AUROC trên fold đích, K = 20, trung bình 15 ô. Phụ: đường cong theo K; AP; độ nhạy tại độ đặc hiệu 90%.
- Thống kê: Δ ghép cặp theo ô cho P-K − T-K, P-K − L-K, P-K − N-K, P-K − B0-K, P-K − S-K. CI 95% bootstrap theo ảnh chấm (1.000 lần; cùng chỉ số mẫu cho mọi nhánh; mỗi lần lấy mẫu tính Δ của từng ô rồi lấy trung bình 15 ô). Báo SD giữa ô và Δ theo fold đích (trung bình 3 seed).

## 5. Cách đọc kết quả (đăng ký trước)
Ở K = 20:
- **DRR có giá trị khi có K nhãn** khi đủ tất cả:
  (a) P-K − T-K: Δ gộp ≥ +0,03, CI loại 0, và Δ ≥ +0,03 ở ≥ 3/5 fold đích;
  (a') P-K − L-K: CI loại 0 (dương);
  (b) P-K − N-K: CI loại 0 (dương), để loại "bất kỳ tiền huấn luyện nào trên DRR";
  (c) P-K − B0-K: CI loại 0 (dương);
  (d) P-K − S-K: cận dưới CI > −0,02.
- **Chỉ bổ sung metadata:** (a), (a'), (b) đạt nhưng (d) không đạt: nói "M1 bổ sung cho metadata", không nói "tinh chỉnh toàn mạng có ích".
- **Không có giá trị:** cận trên CI của P-K − T-K < +0,03 **hoặc** cận trên CI của P-K − L-K < 0 **hoặc** (b) không đạt.
- **Không kết luận:** các trường hợp còn lại (không thêm K, seed; không đổi ngưỡng).
- **Không đọc:** khi T-K và L-K ở K = tất cả đều < 0,60 (nhãn/dữ liệu đích là giới hạn, không phải khởi tạo), hoặc loss huấn luyện P-K/T-K không giảm (lỗi).
- Đường cong theo K, PL-K, R-K, NIH nhi: chỉ mô tả. Bỏ điều kiện "P-K > 0,688" của bản nháp (0,688 là B0 với ~170 dương, không cùng K).
- Lệch PROTOCOL mục 4: "fold" ở đây là fold đích (5), không phải fold CT nguồn, vì nhãn và ảnh chấm chia theo fold đích; ngưỡng "≥ 3/5" thay "≥ 3/4".

## 6. Rủi ro và kiểm soát
- **Đường tắt metadata:** tinh chỉnh học được tuổi, MONOCHROME1, độ sáng. Kiểm soát: B0-K, S-K cùng K nhãn; báo theo tầng MONOCHROME1 như `m1-strata`.
- **K nhỏ, nhiễu cao:** 15 ô, bộ nhãn khác nhau theo seed; báo SD, đọc theo fold. K = 10 chỉ mô tả.
- **Rò rỉ theo bệnh nhân** (mục 2) làm tăng mọi nhánh dùng nhãn đích như nhau, nhưng có thể làm P-K/T-K tăng hơn logistic (mạng nhớ ảnh gần trùng). Ghi kết quả kiểm gần trùng cạnh mọi bảng.
- **Nhãn một bác sĩ** (đã biết). **Không so với Giai đoạn 0** (D59).
- Kết luận không áp dụng cho việc "DRR một mình đủ" (T1 đã trả lời là không).

## 7. Kết quả (điền sau khi chạy)
Checkpoint dùng: **T1 gốc** (nhóm chốt 2026-12-12, không chạy lại; ghi trước khi thấy số K1). Kiểm gần trùng (2026-12-12, `outputs/p1_k1/_neardup.md`): **0 / 211 ảnh dương** có cặp r > 0,98 ở fold khác (r lớn nhất 0,975) → theo luật mục 2 không cần cảnh báo rò rỉ. **Giới hạn của phép kiểm (đo 2026-12-12):** dịch một ảnh 8 px (3 %) đã làm r còn ~0,87, nên phép kiểm chỉ bắt bản sao y hệt, không bắt ảnh tái khám của cùng bệnh nhân. Kiểm mô tả bổ sung bằng cosine đặc trưng ImageNet: độ giống lớn nhất của ảnh dương với fold khác (q99 0,968) không cao hơn mức nền của ảnh âm ngẫu nhiên (q99 0,974); xem mắt 16 cặp giống nhất: đều là các trẻ khác nhau (khác tuổi, vóc dáng). Không có bằng chứng rò rỉ, nhưng cũng không loại trừ được; báo cáo ghi như vậy.
Chạy 2026-12-13 (15 ô; báo cáo đầy đủ `outputs/p1_k1/_summary_k1.md`). Cấu hình đúng mục 3 và 9b, không đổi gì sau khi thấy số. Mỗi ô chấm khoảng 1.250 ảnh của fold đích (khoảng 42 dương). CI 95% bootstrap theo ảnh chấm (1.000 lần). Ghi chú: cảnh báo PyTorch "lr_scheduler.step() before optimizer.step()" ở `k1.py` dòng 150 là hành vi bình thường của AMP khi bước đầu bị `GradScaler` bỏ qua; không đổi tính toán.

**AUROC theo nhánh và K (TB 15 ô ± SD giữa ô)**

| nhánh | K = 10 | K = 20 | K = 40 | K = tất cả |
|---|---|---|---|---|
| P-K (M1 → tinh chỉnh) | 0,733 ± 0,034 | 0,755 ± 0,036 | 0,776 ± 0,035 | 0,823 ± 0,023 |
| N-K (null → tinh chỉnh) | 0,633 ± 0,051 | 0,670 ± 0,055 | 0,718 ± 0,048 | 0,780 ± 0,033 |
| T-K (ImageNet → tinh chỉnh) | 0,652 ± 0,030 | 0,687 ± 0,037 | 0,728 ± 0,044 | 0,789 ± 0,026 |
| L-K (ImageNet đóng băng + logistic) | 0,592 ± 0,040 | 0,603 ± 0,045 | 0,623 ± 0,052 | 0,673 ± 0,046 |
| PL-K (M1 đóng băng + logistic, mô tả) | 0,646 ± 0,044 | 0,662 ± 0,055 | 0,676 ± 0,056 | 0,669 ± 0,038 |
| B0-K (7 yếu tố B0) | 0,579 ± 0,063 | 0,610 ± 0,056 | 0,629 ± 0,058 | 0,647 ± 0,044 |
| S-K (logit M1 + B0) | 0,619 ± 0,047 | 0,660 ± 0,051 | 0,674 ± 0,052 | 0,689 ± 0,046 |
| M1_init / NULL_init (chưa tinh chỉnh, mô tả) | 0,629 ± 0,081 / 0,515 ± 0,076 | | | |

Kiểm nhất quán: B0-K ở K = tất cả 0,647 = B0 cross-fit đã có; NULL_init 0,515 gần null T1 0,517; M1_init 0,629 gần M1 T1 0,615.

**Phép so ở K = 20 (Δ = P-K − X-K, ghép cặp theo ô)**

| X | Δ TB [CI95] | SD giữa ô | fold Δ ≥ +0,03 | ô Δ > 0 |
|---|---|---|---|---|
| T-K | +0,068 [+0,048; +0,088] | 0,028 | 5/5 | 15/15 |
| L-K | +0,152 [+0,123; +0,181] | 0,041 | 5/5 | 15/15 |
| N-K | +0,085 [+0,062; +0,108] | 0,059 | 5/5 | 15/15 |
| B0-K | +0,145 [+0,111; +0,182] | 0,070 | 5/5 | 15/15 |
| S-K | +0,096 [+0,067; +0,128] | 0,060 | 5/5 | 15/15 |

Điều kiện mục 5: (a), (a'), (b), (c), (d) đều đạt. Điều kiện đọc: T-K ở K = tất cả 0,789 và L-K 0,673 (không rơi vào "không đọc"); loss P-K/T-K giảm ở 120/120 run.

**Mô tả (không dùng để kết luận).** Đường cong P-K − T-K: K = 10 +0,081 [+0,058; +0,102] (4/5 fold); 20 +0,068 (5/5); 40 +0,047 [+0,027; +0,068] (4/5); tất cả +0,034 [+0,015; +0,055] (3/5). Tầng MONOCHROME1 (K = 20): P-K 0,738, N-K 0,649, T-K 0,665, L-K 0,589, PL-K 0,647, B0-K 0,584, S-K 0,634. NIH nhi (K = 20, trọng số tư thế / PA): M1_init 0,641 / 0,705, P_20 0,686 / 0,748, T_20 0,632 / 0,639. Kiểm gần trùng: 0/211 (đã ghi ở trên).

## 8. Kết luận và quyết định
Theo mục 5 (đã chạy): **DRR có giá trị khi có K nhãn đích** (K = 20), so với khởi tạo ImageNet (tinh chỉnh và probe), so với DRR nhãn xáo (N-K, loại giải thích "bất kỳ tiền huấn luyện trên ảnh DRR"), và so với đường tắt rẻ (B0-K, S-K). Báo cáo nêu DRR như nguồn tiền huấn luyện cho chế độ ít nhãn.

Giới hạn khi phát biểu:
1. **Không so với dữ liệu thật.** K1 không có nhánh khởi tạo từ nguồn X-quang thật; R1 (D67) cho thấy nguồn người lớn thật zero-shot tốt hơn M1 (0,684 so với 0,615). Chỉ được nói "DRR tốt hơn ImageNet và hơn DRR nhãn xáo", không nói "DRR đáng giá hơn dữ liệu thật". Phép kiểm này là spec P1-K2 (nháp).
2. **Không so mức tuyệt đối với cổng 0,688** (đã bỏ ở mục 10: khác K và số ca dương).
3. **Giá trị giảm khi K tăng** (Δ +0,081 → +0,034); lợi ích lớn nhất khi nhãn đích khan hiếm.
4. CI theo ảnh; 15 ô là 5 fold × 3 seed (không độc lập): mức đáng tin hơn là 5/5 fold dương và SD giữa ô (0,028) nhỏ hơn Δ (+0,068). Mức tuyệt đối có thể cao hơn thực do thiếu `patient_id` (kiểm gần trùng chỉ bắt bản sao y hệt); ảnh hưởng chủ yếu lên mọi nhánh tinh chỉnh như nhau, nhưng không loại được hoàn toàn.
5. Nhãn đích một bác sĩ; mọi mục "mô tả" không dùng để kết luận.
Ghi vào `docs/DECISIONS.md` (D68).

## 9. Việc trước khi chạy (thứ tự)
1. Nhóm và TS. Sách duyệt (K chính, nhánh, ngưỡng); ghi tên và ngày ở dòng đầu.
2. Xác nhận checkpoint (mục 2), chung với T6.
3. Mã: `--init-ckpt` (nạp trọng số, không nạp trạng thái tối ưu), `--k-pos`/`--neg-ratio`/`--steps`; `k1_probe.py`; `summarize_k1.py`; test trên dữ liệu giả; một run thử P-K và T-K trên GPU.
4. Kiểm gần trùng (CPU).
5. Chạy 180 run + probe; tổng hợp; điền mục 7–8 và `docs/DECISIONS.md`.

## 9b. Mã (2026-12-12)
Viết thành script riêng chạy MỘT ô (fold đích, seed) cho mọi nhánh và mọi K trong một tiến trình (nạp ảnh một lần, ghép cặp chắc chắn) thay cho các cờ `--init-ckpt/--k-pos/--neg-ratio/--steps` của `train_cls.py`: `scripts/train_k1.py`, `src/drr_pipeline/k1.py`, `configs/suites/p1_k1.yaml`, `scripts/summarize_k1.py`, `scripts/diag/k1_neardup.py`, `tests/test_k1.py`. Chỉ là tổ chức mã; cấu hình mục 3 và luật mục 5 không đổi. Chi tiết cài đặt cố định trước khi chạy: bộ K nhãn lồng nhau theo K trong mỗi ô (cùng hoán vị, seed cố định theo (k, s)); `val` của `split_for_fold` cố định seed 0 (chỉ dùng cho ngưỡng độ nhạy tại đặc hiệu 90 %); K = tất cả là ~151–153 ảnh dương (không phải ~168: 10 % ảnh có nhãn thuộc `val`); S-K dùng 7 yếu tố B0 + logit M1 (cùng yếu tố với B0-K, để S − B0 tách riêng phần M1). Lệnh: `docs/RUNBOOK_FINAL_RUNS.md` mục 3.

## 10. Sửa đổi 1 (2026-12-11, trước khi có mã và trước khi chạy)
So với bản nháp đầu cùng ngày: (1) thêm L-K (probe ImageNet đóng băng; chẩn đoán 2026-12-04 cho probe này 0,733 với nhãn đích cross-fit, nên T-K một mình là đối chứng yếu) và PL-K, R-K mô tả; (2) định nghĩa ô (fold đích, seed) và cách ghép checkpoint, thay câu "12 cặp như T1" (đích có 5 fold, nguồn có 4); (3) 300 bước cố định thay 15 epoch; (4) bỏ điều kiện P-K > 0,688; (5) thêm bước kiểm gần trùng thay cho `patient_id`; (6) phương án khi không còn `best.pt` của T1.
