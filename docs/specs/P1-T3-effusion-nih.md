# P1-T3: Tràn dịch màng phổi, đích NIH nhi (đặc tả đăng ký trước)

Ngày viết: 2026-11-25  Người viết: Claude (đề xuất cho nhóm)  Người duyệt: ___ (chưa)  Trạng thái: **nháp**
(Quy tắc chung: `docs/PROTOCOL.md`, `docs/PLAN_PHASE1.md` Track 3, quyết định D62.)

## 1. Câu hỏi
DRR sinh từ CT người lớn có giúp phát hiện tràn dịch màng phổi trên X-quang ngực của trẻ em và thiếu niên (NIH < 18 tuổi) vượt mức mà metadata (tuổi, giới, tư thế) tự đạt được không?
- H1: AUROC của M1 trên NIH nhi vượt cận trên CI của B0 metadata (0,697) và vượt null.
- H0: AUROC của M1 không vượt B0 metadata, tức mô hình có thể chỉ khai thác tư thế/nguồn.

## 2. Dữ liệu
- **Dấu hiệu:** `configs/signs/pleural_effusion.yaml` (DRR thường, `min_mask_px = 25`, view `ap`). Ghi chú: yaml còn ghi đích VinDr-PCXR và "thử trên người lớn trước"; cần cập nhật theo D62 (mục 6).
- **Nguồn CT:** ReX nhóm 2e, **154 CT dương** (loại ca chỉ dày màng phổi; chưa lọc tay, xem rủi ro), âm **Rm** (`…/pleural_effusion_Rm.yaml`: 154 dương, âm ghép theo tuổi/spacing/hãng máy; còn dư giới SMD −0,20, đã biết và không sửa); 4 fold nguồn theo bệnh nhân × 3 seed; huấn luyện dùng tất cả CT dương của các fold huấn luyện (~115 mỗi fold); không có đường cong N.
- **Đích chính:** NIH ChestX-ray14 nhi, tuổi < 18: **453 ảnh/139 bệnh nhân dương** Effusion; âm = "No Finding" (3.049 ảnh/1.345 bệnh nhân); ca có nhãn bệnh khác là `other`, không làm âm. Chia theo bệnh nhân (`data/processed/nih_peds/manifest.csv`, `folds.yaml`, seed 0). M1 không dùng nhãn đích nên chấm trên toàn bộ.
- **Phụ:** (a) NIH ≥ 18 tuổi cho phép so "khoảng cách tuổi" (Track 6): cùng bộ dữ liệu, cùng cách rút nhãn; (b) nhạy cảm tuổi < 15; (c) VinDr-PCXR 14 + 3 ảnh dương: chỉ mô tả (không đánh giá được theo quy tắc ≥ 30 dương của P1-B0).
- Giấy phép NIH: chưa kiểm (ghi vào `ACCESS_REGISTER.md`).

## 3. Cấu hình
- **M1** (`train_cls.py --arm a0 --sign pleural_effusion --splits …/pleural_effusion_Rm.yaml --select source_val`); B0 = `nih_shortcut_check.py` (đã chạy: tuổi 0,499; tuổi+giới 0,512; tuổi+giới+tư thế **0,659 [0,619, 0,697]**); null = nhãn xáo (`--shuffle-labels`), ≥ 12 run, cùng fold; M7 zero-shot (rẻ, tuỳ chọn). Biến thể DA (FDA, AdaBN) chỉ như thăm dò thứ cấp; không có quy tắc "hiệu quả" cho DA ở đây.
- Số run: M1 4 fold × 3 seed = 12; null 12.
- Chọn checkpoint: `source_val`. Hồ sơ như P1-T1 (`moderate`, `ap`, `resample_mm` 1,0).

## 4. Chỉ số
- **Chính:** AUROC trên NIH nhi gộp, có trọng số theo tư thế (âm được đánh trọng số để tỉ lệ AP/PA bằng ca dương), CI bootstrap theo bệnh nhân (≥ 1.000 lần).
- **Phụ (bắt buộc báo cáo):** AUROC riêng tầng PA và tầng AP; AP, độ nhạy tại độ đặc hiệu 90% (ngưỡng chọn trên `source_val`, không trên NIH).
- Số bệnh nhân dương theo tầng PA/AP phải được in cùng AUROC.

## 5. Cách đọc kết quả (đăng ký trước)
- **"Có tín hiệu"** khi: AUROC gộp có trọng số tư thế của M1 > 0,697 (cận trên B0) với cận dưới CI bootstrap > 0,5, **và** "thật − null" dương (trung bình 12 cặp run), **và** AUROC tầng PA > 0,5 với cận dưới CI > 0,5 khi tầng PA có ≥ 30 bệnh nhân dương.
- **"Chưa chứng minh"** khi: AUROC của M1 nằm trong [0,619, 0,697] hoặc dưới B0: kết quả không tách được khỏi metadata.
- **"Không kết luận"** khi: tầng PA < 30 bệnh nhân dương hoặc CI quá rộng (độ rộng > 0,15): báo cáo số, không kết luận hướng; không nới ngưỡng.
- **"Nghi đường tắt":** AUROC tầng PA ≈ 0,5 trong khi tầng AP cao hơn rõ (> 0,10), hoặc null > 0,60: ghi nhận trước khi đọc kết quả chính.
- So tuổi (Track 6): chênh AUROC giữa NIH ≥ 18 và NIH < 18 chỉ được đọc trong cùng tầng tư thế.
- **Điều kiện dừng:** QC DRR (mục 5 của P1-T1, điều a); nguồn không đủ CT dương sau lọc (< 100 CT dương).

## 6. Rủi ro, kiểm soát, việc mã còn thiếu
- **Sinh lý:** CT nằm so với X-quang đứng/AP: dịch phân bố khác; ca tràn dịch trong NIH nhi thường kèm bệnh nặng, tư thế AP chiếm 69,3% ca dương so với 39,5% ca âm.
- **Nhãn:** NIH nhãn máy rút từ báo cáo, chỉ mức ảnh; ReX 2e chưa kiểm tay (có thể lẫn tràn dịch màng ngoài tim hoặc dày màng phổi).
- **Tuổi:** NIH nhi 73% từ 10 tuổi trở lên; không đại diện nhũ nhi (VinDr-PCXR trung vị 1 tuổi, dữ liệu bệnh viện Nhi Đồng 2 sẽ là đích nhũ nhi).
- **Thiết bị:** điện cực, dây, chữ ký hiệu bên có trong ảnh NIH, không có trong DRR; chưa đo ảnh hưởng (Track 9).
- **Đã làm trong mã (2026-11-25):** `eval_nih.py` + `nih_eval.py` (AUROC gộp, trọng số tư thế, riêng PA/AP, bootstrap theo bệnh nhân, cờ "KHÔNG KẾT LUẬN" khi tầng < 30 bệnh nhân dương); `configs/signs/pleural_effusion.yaml` có đích NIH; suite `configs/suites/p1_t3_effusion.yaml` (24 run); `scripts/summarize_p1_t3.py` (2026-12-03) áp mục 5 (AUROC trọng số tư thế so với B0 0,697, thật − null, tầng PA ≥ 30 bệnh nhân dương, cờ "nghi đường tắt"); CI bootstrap theo bệnh nhân.
- **Còn thiếu** (cập nhật 2026-12-02): (1) `train_cls.py` và `eval_nih.py` đường torch đã chạy thử trên GPU với run T1 (kiểm kỹ thuật); chưa có run tràn dịch nào; (2) `run_rex_stream.py` cho 154 CT dương và âm Rm (nếu cache chưa đủ); (3) tải đủ ảnh NIH nhi (`fetch_nih_images.py --all`); chấm cả suite bằng một lệnh `eval_nih.py --sign pleural_effusion --all --out-root outputs/p1_t3`; thời gian ước tính suite T3 ≈ 8 giờ GPU (đủ 60 epoch, ngoại suy tuyến tính); (4) `train_cls.py` vẫn nạp ảnh VinDr-PCXR để ghi log (không dùng chọn checkpoint).

## 7. Kết quả (điền 2026-12-03)
Suite `configs/suites/p1_t3_effusion.yaml`, M1 12 run + null 12 run, chạy đủ trên một máy, cấu hình mặc định (`patience 20`). Tổng hợp: `scripts/summarize_p1_t3.py` (`outputs/p1_t3/_summary_t3.md`); CI bootstrap theo bệnh nhân (1000 lần), trung bình theo run. Bệnh nhân dương: tất cả 139, PA 85, AP 87.

| chỉ số | AUROC [CI95] | SD giữa run |
|---|---|---|
| gộp, trọng số tư thế (chính) | 0,684 [0,652; 0,715] | 0,067 |
| gộp, không trọng số | 0,701 [0,674; 0,728] | 0,077 |
| chỉ PA | 0,736 [0,692; 0,778] | 0,078 |
| chỉ AP | 0,661 [0,621; 0,699] | 0,065 |

Thật − null (ghép cặp): trọng số tư thế +0,154 [+0,124; +0,183]; PA +0,195 [+0,146; +0,243]; AUROC null (trọng số) 0,530.
Mô tả sau khi thấy kết quả (không đổi kết luận): thật − null theo run (trọng số) +0,155, SE 0,028, 12/12 cặp dương; AUROC trọng số theo fold nguồn 0,603 / 0,735 / 0,701 / 0,699 (fold 0 yếu nhất, run thấp nhất 0,522); AUROC AP thấp hơn PA 0,074 (không thoả cờ "nghi đường tắt" AP − PA > 0,10); null trọng số 0,39–0,64 (SD 0,071), null chưa trọng số 0,39–0,69.

## 8. Kết luận và quyết định (2026-12-03; theo mục 5, ngưỡng không đổi)
- **Theo quy tắc đăng ký: "chưa chứng minh".** AUROC trọng số tư thế 0,684 không vượt cận trên B0 metadata 0,697 (CI [0,652; 0,715] chồng B0). Các điều kiện còn lại (thật − null dương; PA > 0,5 với cận dưới > 0,5; PA ≥ 30 bệnh nhân dương) đều đạt, nên điều kiện duy nhất không đạt là ngưỡng B0.
- **Nhận xét không đổi kết luận.** M1 thắng null rõ (12/12 cặp). Cận 0,697 là của B0 CHƯA trọng số tư thế (tuổi+giới+tư thế 0,659 [0,619; 0,697]), còn chỉ số chính của M1 đã trọng số tư thế; bộ đoán chỉ dựa tư thế bằng ~0,5 theo cấu tạo khi trọng số, nên so 0,684 với 0,697 là ngưỡng chặt hơn so sánh cùng chỉ số. Đây là điểm bất cân xứng của spec, phát hiện sau khi thấy số.
- **Đề xuất sửa đổi (CHƯA ÁP DỤNG, đặt sau khi thấy kết quả; cần nhóm duyệt):** tính B0 metadata bằng đúng chỉ số trọng số tư thế (`scripts/nih_shortcut_check.py`, bảng "B0 metadata có trọng số tư thế", thêm 2026-12-03) và so M1 với cận trên đó. Số đã tính (`outputs/eda/nih_shortcut.md`, 2026-12-03): B0 metadata có trọng số tư thế của tràn dịch với tuổi+giới+tư thế = 0,514 [0,480; 0,547] (đông đặc 0,468 [0,428; 0,509]), tức ~0,5 như dự đoán. So với cận trên 0,547, M1 (0,684 [0,652; 0,715]) vượt xa và mọi điều kiện còn lại đạt, nên kết quả theo quy tắc sửa đổi sẽ là "có tín hiệu"; kết luận này chỉ có giá trị mô tả sau-khi-thấy-số và KHÔNG thay kết luận gốc "chưa chứng minh". Hạn chế vẫn còn: fold 0 yếu (0,603), NIH nhãn máy rút, chưa kiểm điện cực/dây/chữ ký hiệu bên. Nếu nhóm áp dụng, kết luận theo quy tắc gốc ("chưa chứng minh") vẫn giữ trong hồ sơ, kèm ghi rõ sửa đổi đặt sau khi thấy số; kết quả theo quy tắc sửa đổi chỉ được gọi là phân tích sau-khi-thấy-số.
- Liên kết: `docs/DECISIONS.md` D66.

**Bổ sung 2026-12-02 (trước khi chạy suite): dừng sớm.** Mỗi run dừng khi chỉ tiêu chọn checkpoint (AUROC `source_val`) không cải thiện **20 epoch liên tiếp** (`--patience 20`, mặc định trong suite); tối đa vẫn 60 epoch. Lý do: run `nall_f0` (seed 0) chọn epoch 2/60 và run N = 10 chọn epoch 16/60 theo `source_val`; thời gian đo được 54,2 s/epoch (N = tất cả) và 6,4 s/epoch (N = 10). Quỹ đạo đến lúc dừng giống hệt run 60 epoch (lịch cosine tính theo 60 epoch), nên checkpoint chọn chỉ khác khi có đỉnh muộn sau 20 epoch không cải thiện (ví dụ khi tốc độ học giảm cuối lịch). Quy tắc chọn, ngưỡng và điều kiện dừng của đặc tả không đổi. Các run đã chạy trước bổ sung (đủ 60 epoch, không dừng sớm) được giữ; `metrics.json` ghi `args.patience` (null nếu không dừng sớm) và `epochs_run`.
