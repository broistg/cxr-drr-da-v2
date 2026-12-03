# Đặc tả thí nghiệm: P1-M4 (M4 AdaBN trên đông đặc)

Ngày viết: 2026-12-03  Người viết: đề xuất (nháp)  Người duyệt: ___ (chưa)  Trạng thái: **nháp**
(Viết và duyệt **trước khi chạy**. Sửa sau khi có số phải ghi riêng, có ngày. Quy tắc chung: `docs/PROTOCOL.md`, `docs/PLAN_PHASE1.md`.)

## 1. Câu hỏi
Khi đã có bộ phân loại M1 (`a0`, ResNet-18 học trên DRR từ CT người lớn), phương pháp thích nghi miền **không cần nhãn đích** tại thời điểm đánh giá là **M4 (AdaBN — cập nhật lại thống kê BatchNorm bằng pool ảnh đích không nhãn)** có cải thiện AUROC phát hiện đông đặc trên X-quang ngực nhi thật (VinDr-PCXR) so với M1 không?
- **H1:** AUROC gộp cross-fit của M4 vượt M1 ít nhất `+0,03` ở `≥ 3/4` fold nguồn, CI ghép cặp không chứa `0`, và `M4 − Null-M4 > 0`.
- **H0:** Chênh lệch nhỏ hơn `+0,03` hoặc CI ghép cặp chứa `0` (việc căn chỉnh thống kê BatchNorm không đủ thu hẹp khoảng cách miền DRR → VinDr-PCXR).

**Điều kiện cổng (từ `docs/PLAN_PHASE1.md`):** Chỉ chạy và kết luận nhánh DA này khi kết quả **M1 của Track 1 (`p1_t1_consolidation`, `N = tất cả`)** đã vượt cận trên CI của B0 cross-fit (`0,688`) và thắng null.

## 2. Dữ liệu
- **Dấu hiệu:** `configs/signs/consolidation.yaml` (`plain` DRR, `w = [1, 1, 1]`, `T2 = 0.0`, `min_mask_px = 25`, view `ap`).
- **Nguồn CT:** CT-RATE + ReXGroundingCT 2b, nhánh âm ghép cặp **Rm** (`data/processed/source_splits/consolidation_Rm.yaml`: 522 CT dương, 522 CT âm, 4 fold theo bệnh nhân, `N = tất cả`, một volume mỗi scan).
- **Đích chính:** VinDr-PCXR, tập gộp cross-fit `K = 5` fold (`data/processed/vindr_pcxr/crossfit.csv`, 6.461 ảnh; 211 ảnh dương `Consolidation`, âm = `No finding`).
  - **Chống rò rỉ đích:** Vì M4 (AdaBN) dùng **ảnh đích không nhãn** (`pool`), **cấm** dùng `--target-fold all`. Với mỗi `--target-fold k ∈ {0, 1, 2, 3, 4}`, pool không nhãn chỉ lấy từ 4 fold đích còn lại (mọi vai trò `ALL_ROLES`, không dùng nhãn), và chỉ chấm trên ảnh của fold `k`. Ghép dự đoán 5 fold đích lại để mỗi ảnh VinDr được chấm đúng một lần.
- **Đích phụ (tùy chọn, không đưa vào quyết định chính):** NIH nhi `< 18` tuổi bị **hoãn** khỏi nhánh thích nghi miền theo `docs/BACKLOG.md` (chỉ mở khi M1 vượt B0 metadata `0,708`, thắng null và tầng PA > 0,5 với `≥ 30` bệnh nhân dương).
- **Giấy phép/truy cập:** VinDr-PCXR (PhysioNet restricted, DUA cá nhân), CT-RATE + ReXGroundingCT (đã có cache DRR và kiểm QC `0 lỗi`). Không đưa dữ liệu lên nền tảng ngoài.

## 3. Cấu hình
- **Suite:** `configs/suites/p1_m4_consolidation.yaml` (`scripts/train_cls.py`).
- **Hồ sơ:** `profile: moderate`, `views: [ap]`, `resample_mm: 1.0`, kiến trúc ResNet-18 (khởi tạo ImageNet), `batch_size: 32`, `lr: 1e-4`, `wd: 1e-4`, tối đa 60 epoch, dừng sớm `--patience 20` (đồng bộ với `p1_t1_consolidation.yaml`).
- **Chọn checkpoint:** `--select source_val` (không dùng nhãn đích).
- **Các biến thể:**
  - **M1 (mốc so sánh):** Dùng lại `test_no_adabn` lưu sẵn trong từng `metrics.json` của M4 và đối chiếu `nall_f0..f3` từ `p1_t1_consolidation`.
  - **M4 (AdaBN):** `--arm a0 --adabn` × 4 fold nguồn × 5 fold đích × 3 seed = **60 run**. Huấn luyện trên DRR như M1; khi đánh giá fold đích `k`, ước lượng lại thống kê BatchNorm (`Net.adapt_bn`, tối đa 3.000 ảnh, `seed = 4242`) trên pool đích không nhãn của 4 fold còn lại, giữ nguyên trọng số.
  - **Đối chứng Null-M4 (`≥ 12` run):** `--arm a0 --adabn --shuffle-labels` × 4 fold nguồn × 5 fold đích × 1 seed (`seed = 0`) = **20 run**.
  - **Đối chứng B0:** Dùng kết quả B0 cross-fit đã đo (`0,688` cận trên CI; `docs/specs/P1-B0-vindr-pcxr-signs.md`).
- **Tổng số run trong suite:** **80 run** (60 M4 + 20 Null-M4).

## 4. Chỉ số
- **Chính:** AUROC gộp ngoài fold (cross-fit trên toàn bộ 5 fold đích VinDr-PCXR, trung bình theo 3 seed × 4 fold nguồn).
- **Phụ:** AP, độ nhạy tại độ đặc hiệu 90% (ngưỡng chọn trên `target_val` ngoài fold), `auroc_positive_vs_airway` (phát hiện đông đặc so với âm khó đường thở).
- **Thống kê:** CI 95% bootstrap theo ảnh test (`2.000` lần) + SD giữa run (seed × fold); `Δ(M4 − M1)` ghép cặp theo ảnh và cùng fold/seed; `thật − null` cùng fold nguồn.

## 5. Cách đọc kết quả (đăng ký trước)
Theo quy tắc `docs/PROTOCOL.md` mục 4:
- **"Có hiệu quả"** khi thỏa đồng thời:
  1. `Δ = AUROC(M4) − AUROC(M1) ≥ +0,03` ở **`≥ 3/4` fold nguồn**;
  2. CI 95% ghép cặp theo ảnh của `Δ` **không chứa `0`**;
  3. `AUROC(M4) − AUROC(Null-M4) > 0` cùng fold nguồn;
  4. `AUROC(M4)` vượt cận trên CI của B0 cross-fit (`0,688`).
- **"Không có hiệu quả"** khi: `Δ < +0,03` và CI ghép cặp chứa `0` (hoặc `Δ ≤ 0`). Kết luận: giữ M1 hoặc chuyển sang thử M2/M3/M5.
- **"Không kết luận"** khi: `Δ ≥ +0,03` nhưng CI ghép cặp chứa `0` hoặc chỉ đạt ở 2/4 fold → tăng từ 3 lên tối đa 5 seed trước khi đọc lại; không đổi ngưỡng sau khi thấy số.
- **Điều kiện dừng sớm:** (a) `Null-M4` cho AUROC `> 0,60` (nghi rò rỉ hoặc đường tắt từ pool đích); (b) `loss` sinh `NaN` (ví dụ lỗi FP16 trên GPU không tương thích); (c) thiếu dung lượng đĩa/GPU.

## 6. Rủi ro, kiểm soát và tối ưu tính toán
- **Rò rỉ fold đích:** Đã chặn cứng bằng `train_cls.py` (`--target-fold 0..4` bắt buộc khi bật AdaBN); tuy nhiên `manifest.csv` VinDr-PCXR chưa có `patient_id` nên cross-fit chia theo ảnh.
- **Chi phí tính toán:** Khi chạy M4 qua `train_cls.py --adabn`, mỗi cặp `(val-fold, target-fold)` sẽ huấn luyện lại M1 dù `adapt_bn` chỉ chạy lúc đánh giá (60 run huấn luyện trùng lặp). Nhóm có thể chọn: (a) chạy trọn bộ qua suite để thống nhất log và có sẵn `test_no_adabn` trong từng `metrics.json`, hoặc (b) đánh giá lại `adapt_bn` trực tiếp trên 12 checkpoint `best.pt` của `p1_t1_consolidation` (`nall_f0..f3`) cho 5 fold đích (tiết kiệm thời gian GPU, ghi rõ trong báo cáo).
- **Lỗi FP16 trên GPU Turing không Tensor Core (GTX 1660 Ti):** Đã đo ngày 2026-12-02: `cls_net.Net` với `torch.autocast(dtype=torch.float16)` sinh `NaN` ngay lượt forward đầu tiên trên GTX 1660 Ti (`cu126`). Không chạy nguyên trạng trên GTX 1660 Ti khi chưa thêm tùy chọn tắt AMP/chạy FP32 hoặc chuyển sang GPU có Tensor Core (lab A100 / RTX / L4).

## 7. Kết quả (điền sau khi chạy)
- Suite/REPORT: ___  Số run: ___  Ngày chạy: ___

## 8. Kết luận và quyết định
Theo mục 5; liên kết mục `D-xx` trong `docs/DECISIONS.md`.
