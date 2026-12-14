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
- Mã (viết 2026-12-14, trước khi chạy K2): nhánh A trong `scripts/train_k1.py` (`--arms A --init-root-r1 outputs/p1_r1`; không nằm trong nhánh mặc định của K1 nên suite K1 không đổi), `src/drr_pipeline/k1.py` (`r1_run_name`, `check_r1_run` kiểm đúng run R1: không null, đúng fold giữ ra `k mod 4` và seed; `verdict_k2`), `configs/suites/p1_k2.yaml` (15 ô), `scripts/summarize_k2.py` (ghép ô K1 và K2; DỪNG nếu ảnh chấm hoặc `labeled_ids` khác nhau), test trong `tests/test_k1.py`. Mã nhánh đã chạy (P, N, T, probe) không đổi.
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
3. Mã nhánh A + test: đã viết (mục 2). Chạy thử một ô: `python scripts/train_k1.py --target-fold 0 --seed 0 --arms A --steps 20 --out-dir outputs/p1_k2_smoke` (số không dùng).
4. Chạy local: `python scripts/run_suite.py configs/suites/p1_k2.yaml --dry-run` (15 ô), rồi `python scripts/run_suite.py configs/suites/p1_k2.yaml`; Modal: `modal run --detach cloud/modal_suite.py::suite --suite-file configs/suites/p1_k2.yaml`. Tổng hợp: `python scripts/summarize_k2.py --k1-root outputs/p1_k1 --root outputs/p1_k2` (cần cả `outputs/p1_k1`, có `labeled_ids`); điền mục 7–8 và `docs/DECISIONS.md`.

## 7. Kết quả (chạy 2026-12-14; báo cáo đầy đủ `outputs/p1_k2/_summary_k2.md`)
Cấu hình đúng mục 2 (cùng 15 ô, cùng bộ K nhãn và chuỗi batch với K1; P, N, T lấy từ K1, không chạy lại). CI 95% bootstrap theo ảnh chấm (1.000 lần). Mọi con số ghi "sau khi thấy số K1/R1".

| nhánh | K = 10 | K = 20 | K = 40 | K = tất cả |
|---|---|---|---|---|
| A-K (R1 thật → tinh chỉnh) | 0,721 ± 0,042 | 0,743 ± 0,033 | 0,767 ± 0,040 | 0,807 ± 0,024 |
| P-K (M1 DRR → tinh chỉnh) | 0,733 ± 0,034 | 0,755 ± 0,036 | 0,776 ± 0,035 | 0,823 ± 0,023 |
| T-K (ImageNet → tinh chỉnh) | 0,652 ± 0,030 | 0,687 ± 0,037 | 0,728 ± 0,044 | 0,789 ± 0,026 |
| N-K (null → tinh chỉnh) | 0,633 ± 0,051 | 0,670 ± 0,055 | 0,718 ± 0,048 | 0,780 ± 0,033 |
| R1_init (chưa tinh chỉnh, mô tả) | 0,682 ± 0,035 | | | |

Δ ghép cặp theo ô ở K = 20: **A-K − P-K = −0,012 [−0,030; +0,007]** (SD giữa ô 0,034; 5/15 ô dương; 0/5 fold đạt +0,03; theo fold k0 −0,028, k1 −0,002, k2 +0,012, k3 −0,037, k4 −0,007); A-K − T-K +0,056 [+0,038; +0,072] (5/5 fold, 14/15 ô); A-K − N-K +0,073 [+0,052; +0,092] (5/5 fold, 14/15 ô). Đường cong A-K − P-K (mô tả): K = 10 −0,012 [−0,030; +0,008]; 20 −0,012; 40 −0,008 [−0,026; +0,010]; tất cả −0,016 [−0,033; +0,001]. MONOCHROME1 (K = 20): A-K 0,727, P-K 0,738, T-K 0,665, N-K 0,649. Điều kiện đọc đạt (T-K tất cả 0,789; loss giảm ở 180/180 run).

## 8. Kết luận và quyết định
Theo mục 4 (đã chạy): **"DRR không kém thật"** (cận trên CI của A−P = +0,007 < +0,03; điều kiện "thật hơn DRR" không đạt).
Giới hạn khi phát biểu:
1. Luật là một chiều: nó nói R1 không hơn DRR đủ nhiều, không chứng minh tương đương hai chiều (cận dưới −0,030 chạm biên; ở K = tất cả −0,016 [−0,033; +0,001]).
2. **Lợi ích của khởi tạo trong K1 không riêng DRR:** khởi tạo từ nguồn X-quang người lớn thật cũng hơn ImageNet (+0,056) và hơn DRR nhãn xáo (+0,073) với mức gần như bằng DRR. Điểm zero-shot không dự đoán giá trị sau tinh chỉnh (R1_init 0,682 so với M1_init 0,629, nhưng sau tinh chỉnh P-K ≥ A-K).
3. Không nói DRR có ưu thế riêng so với dữ liệu thật công khai. Giá trị riêng còn lại của DRR (nhãn vị trí chính xác, dấu hiệu không có nhãn người lớn công khai) chưa được chứng minh (T5 âm).
4. Giới hạn như K1: khoảng 42 dương mỗi fold đích, thiếu `patient_id`, nhãn một bác sĩ; R1 và M1 khác số ca dương và loại nhãn; chỉ cho đông đặc, VinDr-PCXR, nguồn NIH người lớn nhãn máy; K2 chọn sau khi thấy số K1/R1.
Ghi vào `docs/DECISIONS.md` (D69).
