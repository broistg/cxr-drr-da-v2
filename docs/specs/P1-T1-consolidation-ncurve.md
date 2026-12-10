# P1-T1: Đông đặc, đường cong số CT nguồn (N) (đặc tả đăng ký trước)

Ngày viết: 2026-11-25  Người viết: Claude (đề xuất cho nhóm)  Người duyệt: ___ (chưa)  Trạng thái: **nháp**
(Viết và duyệt trước khi chạy. Sửa sau khi có số phải ghi riêng, có ngày. Quy tắc chung: `docs/PROTOCOL.md`, `docs/PLAN_PHASE1.md` Track 1.)

## 1. Câu hỏi
Thêm CT nguồn đa dạng (ReX nhóm 2b) có làm tăng AUROC phát hiện đông đặc trên X-quang thật không, hay đã bão hoà sớm (E9 Giai đoạn 0 thấy bão hoà ở ~5 CT khi chỉ có COVID)?
- H1: AUROC(N = 200) − AUROC(N = 10) ≥ +0,03.
- H0: chênh lệch dưới ngưỡng đó hoặc nằm trong nhiễu giữa run, tức CT thêm không phải điểm nghẽn.

## 2. Dữ liệu
- **Dấu hiệu:** `configs/signs/consolidation.yaml` (DRR thường, `min_mask_px = 25`, view `ap`). Dương DRR = mask chiếu đủ pixel; âm DRR = ảnh từ CT âm hoặc pose "thường" của CT dương theo `case_roles` (D60).
- **Nguồn CT:** CT-RATE + ReXGroundingCT 2b; 522 CT dương trong kế hoạch tải (train 514, val 4, test 4); một volume mỗi scan. **Âm chính: nhánh Rm** (`data/processed/source_splits/consolidation_Rm.yaml`: 522 dương, âm ghép theo tuổi/spacing/hãng máy, `roles` trong yaml). Nhánh R và N chỉ là ablation đã đăng ký ở P1-NEG, không chạy trong T1.
- **Chia fold nguồn:** 4 fold theo bệnh nhân (`make_source_folds.py`), `--val-fold` là fold giữ lại làm `source_val`; 3 seed.
- **Tập con theo N (lồng nhau):** với mỗi (seed, fold), xáo CT dương của các fold huấn luyện theo seed rồi lấy N đầu: **N ∈ {10, 30, 100, 200, tất cả}** (tất cả ≈ 385 mỗi fold). Ca âm cùng số lượng với ca dương được lấy từ ca âm Rm của các fold huấn luyện. **Chưa có:** yaml không lưu cặp dương–âm (`match_negatives` có trả cặp nhưng `make_source_folds.py` không ghi); nếu muốn giữ cặp khi lấy tập con thì phải thêm trường `pairs` (xem mục 6); mặc định ở đây lấy ngẫu nhiên có hạt giống từ ca âm Rm cùng fold và ghi rõ là không còn ghép 1:1 ở mức tập con.
- **Đích chính (quyết định):** VinDr-PCXR, dương = hộp Consolidation (211 ảnh: 176 huấn luyện, 35 test), âm = "No finding", cross-fit 5 fold theo ảnh (`make_target_folds.py`, D59; manifest chưa có `patient_id`).
- **Đích xác nhận:** NIH nhi < 18 tuổi (115 bệnh nhân/278 ảnh dương; 1.345 bệnh nhân âm No Finding), chấm toàn bộ (M1 không dùng nhãn đích), báo cáo tầng PA/AP và có trọng số tư thế (PLAN mục 1, điều 9; D62).
- Giấy phép/truy cập: VinDr-PCXR (PhysioNet, đã có); NIH: chưa kiểm giấy phép (ghi vào `ACCESS_REGISTER.md`).

## 3. Cấu hình
- Biến thể: **M1** (`train_cls.py --arm a0 --sign consolidation --splits …/consolidation_Rm.yaml --select source_val --max-train-cases N`); B0 (VinDr crossfit: `baseline_b0.py --crossfit …`; NIH: `nih_shortcut_check.py`); **null** = nhãn xáo (`--shuffle-labels`) cùng khung và fold, ≥ 12 run, chạy ở N = 10 và N = 200. DA (FDA, AdaBN, LMMD) **không** nằm trong T1 (chỉ mở khi M1 có tín hiệu; đặc tả riêng).
- Hồ sơ: profile `moderate`, view `ap`, `resample_mm` 1,0 (D56 bàn ablation 256/384/512, không chạy ở đây), ResNet-18, mặc định `train_cls.py`.
- Số run M1: 5 giá trị N × 3 seed × 4 fold nguồn = 60; null: 2 × 12 = 24. Thời gian mỗi run (đo 2026-12-02, A100, ảnh dựng sẵn `SegDRR`): N = 10 ≈ 6,4 s/epoch, N = tất cả ≈ 54,2 s/epoch (≈ 54 phút nếu đủ 60 epoch); ngoại suy tuyến tính toàn suite T1 ≈ 30 giờ GPU khi chạy đủ 60 epoch, có dừng sớm (mục 8) sẽ ít hơn. Chia việc nhiều máy: `run_suite.py --shard i/n`, `docs/ASSIGNMENTS.md`.
- Chọn checkpoint: `source_val`.

## 4. Chỉ số
- **Chính:** AUROC gộp ngoài fold trên VinDr-PCXR (trung bình theo seed), theo từng N. **Phụ:** AP, độ nhạy tại độ đặc hiệu 90%, AUROC trên NIH nhi (gộp, PA, AP).
- Thống kê: CI bootstrap theo ảnh test (VinDr) hoặc theo bệnh nhân (NIH); SD giữa run (3 seed × 4 fold); Δ ghép cặp so với N = 10 cùng fold và seed; "thật − null" cùng fold.

## 5. Cách đọc kết quả (đăng ký trước; quyết định chỉ dựa trên đích chính VinDr)
- **"CT thêm có ích"** khi: Δ = AUROC(N = 200) − AUROC(N = 10) ≥ +0,03, ở ≥ 3/4 fold nguồn, CI ghép cặp không chứa 0, và AUROC(N = 200) − null(N = 200) > 0.
- **"Không có ích (bão hoà)"** khi: Δ < +0,03 **và** CI ghép cặp chứa 0 (hoặc |Δ| ≤ SD giữa run). Kết luận: CT thêm không phải điểm nghẽn; dồn nguồn lực vào mục tiêu (thích nghi miền, đích).
- **"Không kết luận"** khi: các điều kiện trên không rõ (ví dụ Δ ≥ +0,03 nhưng CI chứa 0): thêm seed (tối đa 3 → 5) trước khi đọc lại; không đổi ngưỡng sau khi thấy số.
- **Điều kiện "DRR học được tổn thương" (độc lập với đường cong):** AUROC của M1 (N = tất cả) vượt cận trên CI của B0 crossfit và thật − null > 0 (spec P1-B0 mục 4, quy tắc 2).
- **Đích NIH (xác nhận):** đọc theo hướng; không dùng để đổi kết luận chính. Chỉ được nói "xác nhận trên NIH nhi" khi tầng PA có ≥ 30 bệnh nhân dương (chưa biết: ước tính ~21% ảnh dương là PA) và AUROC tầng PA cùng chiều với đích chính; nếu tầng PA không đủ, ghi "không kết luận trên NIH".
- **Điều kiện dừng:** (a) QC mắt ≥ 20 ca DRR dương và âm thấy lỗi hình học (lật trái–phải, trước/sau) hoặc mask không khớp tổn thương; (b) null cho AUROC > 0,60 (đường tắt chưa hiểu); (c) cache DRR hoặc ổ đĩa lab thiếu chỗ.

## 6. Rủi ro, kiểm soát, việc mã còn thiếu
- **Đường tắt nguồn (dương/âm):** Rm cân bằng metadata (AUROC 0,486); chưa kiểm DRR-vs-DRR (cần có cache DRR: Track 9).
- **Hình học:** FOV DRR cắt ở bụng trên, mask ReX thô; CT chụp nằm, X-quang trẻ em; nguồn là người lớn, đích VinDr-PCXR trung vị 1 tuổi (khoảng cách giải phẫu lớn).
- **Nhãn ReX 2b** gộp đông đặc/xẹp, chưa lọc theo thể con.
- **Đích VinDr:** hộp một bác sĩ; fold theo ảnh (chưa có `patient_id`) có thể rò rỉ giữa fold.
- **NIH:** nhãn máy rút từ báo cáo; AP chiếm 79,1% ca dương so với 39,5% ca âm; điện cực, dây, chữ ký hiệu bên.
- **Đã làm trong mã (2026-11-25):** `--max-train-cases` với yaml có `roles` là số CT DƯƠNG, kèm số CT âm bằng nhau, giữ cặp Rm nếu yaml có `pairs` và không bao giờ lấy ca ở fold validation (`train_data.subset_train_cases`; tập lồng nhau theo N khi cùng seed); `make_source_folds.py` ghi `pairs` (yaml Rm cũ: `--pairs-only`, xem RUNBOOK); `train_cls.py --target-fold all` chấm mọi ảnh đích cho M1/null (ngưỡng độ nhạy tại độ đặc hiệu 90% chọn trên một phần của chính tập chấm nên hơi lạc quan; AUROC/AP không bị ảnh hưởng); `eval_nih.py` + `nih_eval.py` cho NIH nhi; suite `configs/suites/p1_t1_consolidation.yaml` (84 run); `scripts/summarize_p1_t1.py` (2026-12-03) áp mục 5 lên kết quả: Δ N=200 − N=10 ghép cặp theo fold/seed (CI theo ảnh), ≥ 3/4 fold, thật − null, điều kiện độc lập và điều kiện dừng; ngưỡng chép từ spec, không sửa sau khi thấy số; thiếu run thì ghi TẠM.
- **Còn thiếu trước khi chạy cả suite** (cập nhật 2026-12-02): (1) đã có hai run thử trên GPU thật (N = 10 và N = tất cả, fold 0, seed 0) và đã chấm NIH nhi qua `eval_nih.py` đường torch; chỉ là kiểm kỹ thuật, các số chưa dùng để kết luận (một run N = tất cả chọn epoch 2/60, siêu tham số chưa thử); (2) `run_rex_stream.py` cho 522 CT dương và ca âm Rm (nếu cache chưa đủ); (4) QC mắt ≥ 20 ca DRR.

## 7. Kết quả (điền 2026-12-03)
Suite `configs/suites/p1_t1_consolidation.yaml`, 84 run (7 ô x 12 cặp fold x seed), chạy đủ trên một máy, cấu hình mặc định (`patience 20`). Tổng hợp: `scripts/summarize_p1_t1.py` (`outputs/p1_t1/_summary_t1.md`), NIH: `eval_nih.py --all`. CI VinDr bootstrap theo ảnh (1000 lần) nên KHÔNG tính dao động giữa run (SD giữa run 0,04–0,06).

| N | AUROC VinDr [CI95] | AP | epoch chọn (TB) | Δ so với N=10 [CI95 theo ảnh] | AUROC NIH trọng số (PA) |
|---|---|---|---|---|---|
| 10 | 0,590 [0,564; 0,616] | 0,052 | 9,8 | | 0,577 (0,591) |
| 30 | 0,601 [0,578; 0,625] | 0,054 | 14,0 | +0,011 [−0,002; +0,024] | 0,602 (0,613) |
| 100 | 0,575 [0,551; 0,599] | 0,049 | 15,2 | −0,015 [−0,037; +0,005] | 0,587 (0,640) |
| 200 | 0,551 [0,527; 0,576] | 0,045 | 13,9 | −0,039 [−0,067; −0,012] | 0,594 (0,666) |
| tất cả | 0,615 [0,588; 0,642] | 0,068 | 2,8 | +0,025 [+0,004; +0,046] | 0,639 (0,701) |
| null N=10 | 0,504 [0,492; 0,518] | 0,038 | | | 0,528 (0,491) |
| null N=200 | 0,528 [0,515; 0,541] | 0,043 | | | 0,553 (0,548) |

Thật − null: N=10 +0,086 [+0,061; +0,108]; N=200 +0,023 [−0,007; +0,055]. Số fold có Δ(200 − 10) ≥ +0,03: 0/4. Tầng PA của NIH có ≥ 48 bệnh nhân dương.
Thống kê mô tả ở mức run, tính sau khi thấy kết quả từ `_summary.csv` của NIH (không đổi kết luận): Δ AUROC PA (N=200 − 10) = +0,075 (11/12 cặp dương), (tất cả − 10) = +0,110 (12/12); AUROC trọng số (200 − 10) = +0,016 (7/12). AUROC NIH chưa trọng số của null dao động 0,37–0,71 (SD 0,10), trong khi chỉ số trọng số 0,43–0,60: điểm số lẫn với tư thế, nên chỉ đọc chỉ số trọng số và theo tầng.
Mức run trên VinDr (mô tả, `summarize_p1_t1.py` bản 2026-12-03; trung bình ± SE [CI bootstrap theo run], số cặp dương): Δ(200 − 10) −0,039 ± 0,016 [−0,067; −0,006], 2/12; Δ(30 − 10) +0,011 ± 0,010, 9/12; Δ(100 − 10) −0,015 ± 0,017, 8/12; Δ(tất cả − 10) +0,025 ± 0,015 [−0,004; +0,052], 9/12; thật − null N=10 +0,086 ± 0,014 [+0,058; +0,110], 11/12; N=200 +0,023 ± 0,021 [−0,015; +0,064], 8/12.

### 7a. Phân tích bổ sung SAU KHI CÓ SỐ (2026-12-10; mô tả, KHÔNG đổi mục 5, mục 8 hay cổng 0,688)
Tất cả mục dưới đây được chọn sau khi đã thấy kết quả mục 7; không thuộc quy tắc đăng ký. Nguồn: `outputs/p1_t1` (các tệp `_summary_t1_registered_nullall2.md`, `_diag_m1_strata_20runs.md`, `_diag_m1_stack*.md`, `cam_pointing.csv`).
- **Null N = tất cả (12 run, seed 0–2):** AUROC VinDr 0,517 [0,502; 0,533]; thật − null +0,098 [+0,069; +0,127], mức run +0,098 ± 0,016, 11/12 cặp dương. NIH (trọng số tư thế / PA): thật 0,639 / 0,701, null 0,518 / 0,484. Kết luận mục 8 không đổi: 0,615 < 0,688.
- **20 run M1 N = tất cả** (thêm 8 run seed 3, 4 đã chạy): AUROC 0,602 ± 0,063; điểm trung bình theo run (ensemble) 0,657 (chỉ mô tả; ensemble không thuộc quy tắc).
- **Theo tầng (`diagnose.py m1-strata`, 20 run):** M1 phẳng theo tuổi (<6 th 0,632; 6–12 th 0,613; 12–24 th 0,631; ≥ 24 th 0,614). Trong tầng MONOCHROME1 M1 0,612 so với B0 metadata 0,606 và B0 đầy đủ 0,612; chỉ thua rõ ở tầng "tuổi không rõ" (19 dương: 0,531 so với 0,785 / 0,749), nơi B0 khai thác việc thiếu tuổi.
- **M1 + metadata (`diagnose.py m1-stack`):** hồi quy logistic ngoài-fold (cùng `crossfit.csv`) trên [metadata, logit điểm M1] so với metadata một mình: 0,643 → 0,688, Δ +0,045 [+0,023; +0,070] (CI theo ảnh, ghép cặp), 20/20 run dương; với B0 đầy đủ 0,647 → 0,683, Δ +0,036 [+0,019; +0,056], 19/20. Đối chứng hoán vị cột M1: Δ −0,002 và −0,001. Mô hình ghép dùng nhãn đích của các fold khác nên **không so được với cổng 0,688**; chỉ cho biết M1 bổ sung thông tin ngoài metadata.
- **CAM của M1 trên hộp tổn thương (`cam_pointing.py`, 211 ảnh dương, TB 20 run):** pointing game 0,041 [0,029; 0,055] so với mức ngẫu nhiên 0,021; enrichment trung vị 1,06 [0,97; 1,15], trung bình 1,14 [1,07; 1,22]; 54% ảnh có enrichment > 1. CAM 8 × 8 thô so với hộp nhỏ; CI chỉ theo ảnh. Không có bằng chứng rằng tín hiệu bổ sung nằm ở vùng tổn thương.
- **AdaBN trên checkpoint có sẵn (thăm dò, không phải M4):** 20 run 0,603 → 0,655, Δ +0,052 [+0,035; +0,069], 17/20 dương, chủ yếu giảm phương sai (≈ ensemble); vẫn < 0,688; không có null AdaBN.
- Biến thể phía nguồn: xem spec `P1-M1b-source-side-variants.md` (kết quả do người chạy M1b điền). Giả thuyết khoảng cách tuổi: spec `P1-T6-age-gap.md` (chưa chạy).

## 8. Kết luận và quyết định (2026-12-03; theo mục 5, ngưỡng không đổi)
- **Đường cong N: không kết luận.** Δ(200 − 10) = −0,039 không đạt ≥ +0,03 (0/4 fold), và CI theo ảnh nằm dưới 0 nên cũng không thoả định nghĩa "bão hoà" (cần CI chứa 0). Hành động đăng ký cho trường hợp này: thêm seed (3 → 5) trước khi đọc lại. Đường cong không đơn điệu (0,590; 0,601; 0,575; 0,551; 0,615); trong bằng chứng này không có cơ sở nói thêm CT làm tăng AUROC trên VinDr.
- **Điều kiện độc lập (DRR học được tổn thương): không đạt.** AUROC(N = tất cả) 0,615 < 0,688 (cận trên B0 crossfit). Điều kiện dừng (b) không kích hoạt (null 0,504 và 0,528).
- **NIH nhi (xác nhận):** tầng PA đủ bệnh nhân (≥ 30) nhưng chiều Δ(200 − 10) ngược VinDr, nên "không xác nhận". AUROC trọng số N=tất cả 0,639 chưa vượt B0 metadata của NIH (0,672; cận trên 0,708).
- **Mức run (mô tả):** kết quả tiêu cực ở N=200 vững khi tính cả dao động giữa run (2/12 cặp dương, CI theo run vẫn dưới 0); lợi ích của N=tất cả so với N=10 thì không vững (CI theo run chứa 0, 9/12 cặp dương); thật − null ở N=200 không phân biệt được với 0.
- **QC mắt (điều kiện dừng a):** Claude xem hai bảng ảnh 2026-12-03 (12 DRR dương, 12 DRR âm, 6 ảnh VinDr thật mỗi dấu hiệu): không thấy lỗi lật trái–phải hay trước/sau (vòm gan bên trái ảnh, hơi dạ dày/ruột bên phải như ảnh thật), nhưng nhiều viền mask không có vùng tăng đậm độ nhìn thấy (đã biết ở D64) và đây không phải xác nhận của nhóm hay bác sĩ; DRR khác ảnh VinDr thật rõ về khung hình (thấy cả vú, cánh tay, bụng trên) và độ tương phản xương sườn. Nhóm/bác sĩ cần xác nhận.
- **Chưa kiểm:** giả thuyết (chưa kiểm) rằng mask ReX nhạt (D64) và hộp VinDr nhỏ làm tín hiệu yếu; giả thuyết NIH nhi lớn tuổi gần người lớn hơn VinDr (trung vị 1 tuổi).
- Quyết định về thêm seed và hướng tiếp: nhóm. Ghi nhận ở `docs/DECISIONS.md` D66.

**Bổ sung 2026-12-02 (trước khi chạy suite): dừng sớm.** Mỗi run dừng khi chỉ tiêu chọn checkpoint (AUROC `source_val`) không cải thiện **20 epoch liên tiếp** (`--patience 20`, mặc định trong suite); tối đa vẫn 60 epoch. Lý do: run `nall_f0` (seed 0) chọn epoch 2/60 và run N = 10 chọn epoch 16/60 theo `source_val`; thời gian đo được 54,2 s/epoch (N = tất cả) và 6,4 s/epoch (N = 10). Quỹ đạo đến lúc dừng giống hệt run 60 epoch (lịch cosine tính theo 60 epoch), nên checkpoint chọn chỉ khác khi có đỉnh muộn sau 20 epoch không cải thiện (ví dụ khi tốc độ học giảm cuối lịch). Quy tắc chọn, ngưỡng và điều kiện dừng của đặc tả không đổi. Các run đã chạy trước bổ sung (đủ 60 epoch, không dừng sớm) được giữ; `metrics.json` ghi `args.patience` (null nếu không dừng sớm) và `epochs_run`.
