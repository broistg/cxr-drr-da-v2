# Đặc tả thí nghiệm (phần chính): LMMD (M5, M5c) có giúp thích nghi miền DRR → X-quang thật không

Ngày viết: 2026-12-04  
Người viết: Vinh  
Người duyệt: Vinh  
Trạng thái: **đã duyệt, chưa chạy**
Phạm vi xin duyệt: **chỉ phần chính** (M1, B1, M5, M5c, B1-M5). Các nhánh mở rộng (mục 11) KHÔNG nằm trong phạm vi này; duyệt riêng sau khi có kết quả phần chính. (Chú ý: "P1" trong tên tệp là Giai đoạn 1 của dự án; "phần chính/mở rộng" ở đây là cách chia trong spec này, không phải P0/P1.)
Thay bản nháp 2026-11-24 (`P1-LMMD-m5.md`, chưa từng được commit, đã bỏ). Quy tắc chung: `docs/PROTOCOL.md` mục 3–6 (không chép lại, chỉ dẫn chiếu). Cross-fit: D59. Nguồn âm: D60/D61.
**Không lệch PROTOCOL.** Bản cũ dùng "≥ 4/5 fold đích" (lệch so với "≥ 3/4 fold" của PROTOCOL mục 4); bản này bỏ chỗ lệch đó và dùng đúng quy tắc PROTOCOL (mục 5).

## 1. Câu hỏi
Khi nguồn là DRR (từ CT) và đích là X-quang thật (VinDr-PCXR), thêm LMMD (căn chỉnh đặc trưng 512-d sau GAP theo từng lớp, nhãn giả mềm cho ảnh đích không nhãn) có tăng AUROC trên ảnh thật so với M1 không, và phần tăng (nếu có) đến từ LMMD hay từ việc cho ảnh đích đi qua BatchNorm?
- **A1 (M5 − M1):** M5 có hiệu quả theo PROTOCOL mục 4 (mục 5 dưới đây).
- **A2 (M5c − M1):** phần do ảnh đích đi qua BatchNorm ở chế độ train, không có LMMD (M5c không phải source-only sạch).
- **A3 (M5 − M5c):** phần do LMMD thuần. **A1 và A3 cùng trả lời "LMMD có giúp không"; A2 chỉ giải thích nguồn gốc.**
- H0: Δ(M5 − M1) trong (−0,03; +0,03). Kết quả "không kết luận" là kết quả hợp lệ (mục 6).
Giới hạn của câu trả lời: chỉ cho cấu hình đăng ký (γ = 1, khởi động 10 epoch, không tinh chỉnh). "Không giúp" ở đây không có nghĩa LMMD không thể giúp.

## 2. Dữ liệu (đã kiểm 2026-12-04 trên annotations VinDr-PCXR tại `C:\drr-data\vindr-pcxr`)
- **Dấu hiệu:** đông đặc (`configs/signs/consolidation.yaml`, `box_classes: [Consolidation]`). Dấu hiệu khác của Thiên Hữu (danh sách: ___) chạy sau cùng quy trình, spec riêng nếu quy tắc đọc khác.
- **Nguồn:** `data/processed/source_splits/consolidation_Rm.yaml` (4 fold CT theo bệnh nhân, `roles`), DRR plain (D57), profile `moderate`, view `ap`, N = tất cả CT (không quét N).
- **Đích:** VinDr-PCXR tập gộp, K = 5 fold cross-fit (`crossfit.csv`, D59, đã ghi mã băm trong `configs/split_checksums.json`; KHÔNG dựng lại). Tập chấm: **211 ảnh dương** (176 train + 35 test) và **6.050 ảnh âm "No finding"** (5.143 + 907); theo `crossfit.csv` thật (2026-12-04, mã băm khớp): dương 43/41/41/43/43 và âm 1.210 mỗi fold đích 0–4. `crossfit.csv` có 6.461 dòng vì gồm thêm 200 ảnh dương của dấu hiệu khác (vai trò `other_finding` với đông đặc); các ảnh này không được chấm. 2.864 ảnh chỉ có hộp lớp khác không thuộc tập chấm nhưng nằm trong pool không nhãn của LMMD (`ALL_ROLES`, `train_cls.py`). Mô hình cho fold đích k không thấy ảnh fold k và không dùng nhãn đích.
- **Ghép fold nguồn × đích: `paired`.** Fold đích t dùng fold CT nguồn t mod 4 làm `source_val` (5 tổ hợp: fold nguồn 0 ghép với fold đích 0 và 4). 3 seed. Chọn `paired` thay vì `full` (20 tổ hợp, gấp 4 chi phí) vì ngân sách; `full` là độ nhạy tuỳ chọn sau.
- **M1 chạy ngay trong suite (không dùng lại M1 của T1).** T1 chưa chạy nên chưa có M1 để dùng lại; chạy lại được tránh phải sửa mã. M1 của suite dùng cờ như M1 của T1 (`--arm a0`, N = tất cả, `--select source_val`) khác ở `--target-fold k` và không dừng sớm. Khi T1 xong, đối chiếu hai M1 như kiểm tái lập (mô tả, không thay thế).

## 3. Cấu hình (suite do `scripts/make_lmmd_suite.py --sign consolidation --arm-tag Rm --pairing paired --null-m5`: 25 biến thể × 3 seed = **75 run**)
| Mã | Cờ `train_cls.py` | Run | Vai trò |
|---|---|---|---|
| M1 | `--arm a0` | 15 | đường cơ sở source-only |
| B1 | M1 + `--shuffle-labels` | 15 | null của M1 (≥ 12) |
| M5 | `--arm a1 --gamma 1 --warmup-epochs 10` | 15 | LMMD chính |
| M5c | `--arm a1 --gamma 0 --warmup-epochs 10` | 15 | BN ảnh đích, không LMMD |
| B1-M5 | M5 + `--shuffle-labels` | 15 | null của M5 |
Chung: ResNet-18 ImageNet, 60 epoch (không dừng sớm), batch 32, AdamW lr 1e-4, wd 1e-4, `--select source_val`. λ = 0 ở epoch 0–10, sau đó γ·(2/(1+e^(−10p)) − 1). Chạy trên Modal (`docs/MODAL.md`, `cloud/modal_lmmd.py`), GPU mặc định L4. **Thời gian và chi phí chưa đo**: đo bằng `smoke` trước khi chạy suite, ghi vào `docs/COMPUTE.md`.

## 3b. Trình tự chạy từng bước và cổng dừng (đăng ký trước; Công Vinh yêu cầu "chạy từng cái, thấy không đủ thì khoan chạy tiếp")
Chạy theo bước, mỗi bước xong thì chạy `summarize_lmmd.py` và đọc mục "Cổng dừng" (mã `lmmd_summary.gates`, ngưỡng không chỉnh tay). Chỉ dừng theo các cổng dưới đây (đã viết trước khi có số), không dừng vì "số chưa đẹp": dừng theo kết quả mà không có quy tắc trước sẽ làm thiên lệch kết luận.
| Bước | Chạy | Run | Cổng để sang bước sau |
|---|---|---|---|
| 1 | M1, B1 | 30 | M1 (AUROC gộp, trung bình seed) **> 0,688** (cận trên CI của B0 cross-fit đông đặc, P1-NEG mục 4) **và** CI ghép cặp của M1 − B1 dương **và** AUROC của B1 ≤ **0,60** (T1 mục 5(b): null cao hơn là đường tắt chưa hiểu). Không đạt: **dừng**, kết luận "M1 không có tín hiệu ở đích nên thích nghi miền không diễn giải được" (PLAN_PHASE1: DA chỉ mở khi M1 có tín hiệu), không chạy M5. |
| 2 | M5 | 15 | Kỹ thuật: `lmmd` hữu hạn, nhãn giả không sụp (mục 5); lỗi thì sửa và chạy lại run lỗi, không tính. Kết quả: nếu CI của Δ(M5 − M1) nằm trong (−0,03; +0,03) thì verdict là **"không có hiệu quả" và là kết luận cuối** (kết luận này không phụ thuộc M5c hay null của M5), **dừng**, không chạy bước 3. Còn lại ("có thể có hiệu quả" hoặc "không kết luận") thì sang bước 3. |
| 3 | M5c, B1-M5 (`--null-m5`) | 30 | Hết. Đọc kết luận đầy đủ theo mục 5 (cần null của M5 để tuyên bố "có hiệu quả"). |
Hệ quả: chạy tối thiểu 45 run (dừng ở bước 2), tối đa 75. **Dừng vì lý do khác** (hết ngân sách, lỗi hạ tầng) trước khi xong bước 3 thì **không được tuyên bố "có hiệu quả"** (thiếu null); chỉ báo kết quả mô tả và ghi rõ "chưa hoàn tất". Khi dừng sớm, `seal_evidence.py --variants M1 B1 M5` niêm phong đúng phần đã chạy và `EVIDENCE.md` ghi rõ phần không chạy.
Giữ nguyên **cùng một mã, cùng một suite, cùng một commit** qua các bước (suite đầy đủ sinh một lần bằng `make_lmmd_suite.py --null-m5`, commit trước bước 1; `modal ... suite --only ...` chỉ chọn run, không đổi cấu hình). Đổi mã giữa các bước phải ghi D-xx và chạy lại các run bị ảnh hưởng.

## 4. Chỉ số
- **Chính:** AUROC trên tập gộp (mỗi ảnh chấm đúng một lần), trung bình seed, ở checkpoint chọn bằng `source_val`. Báo kèm epoch cuối. Phụ: AP, độ nhạy tại đặc hiệu 90%.
- **Thống kê:** `scripts/summarize_lmmd.py`: CI bootstrap theo ảnh (hạt giống cố định, cùng lần lấy mẫu cho mọi biến thể), SD giữa seed, Δ ghép cặp so với M1, Δ theo fold nguồn, thật − null, Δ(M5 − M5c).
- **Chẩn đoán đăng ký trước (không dùng chọn mô hình):** `target_pseudo_pos_rate` và `lmmd` theo epoch (trong `metrics.json`).

## 5. Cách đọc kết quả (đăng ký trước; đúng PROTOCOL mục 4, cài trong `lmmd_summary.verdict`, không chỉnh tay)
"Fold" = **fold CT nguồn** (4 fold, đúng nghĩa của PROTOCOL mục 2). Δ_g của fold nguồn g = Δ AUROC (trung bình seed) trên các ảnh đích mà các run có `source_val` = g chấm.
- **M5 "có hiệu quả"** khi: Δ_g ≥ **+0,03** ở **≥ 3/4 fold nguồn**, **và** CI ghép cặp (theo ảnh) của Δ gộp (M5 − M1) không chứa 0 (dương), **và** "thật − null" (M5 − B1-M5) dương ở chính các fold đó.
- **"LMMD là nguyên nhân":** M5 có hiệu quả và CI của Δ(M5 − M5c) dương. Nếu Δ(M5 − M5c) có CI chứa 0: lợi đến từ BatchNorm/ảnh đích, không tách được LMMD. Nếu CI âm: M5c tốt hơn M5.
- **"Không có hiệu quả":** CI của Δ gộp nằm trong (−0,03; +0,03). Còn lại: **"không kết luận"** (thêm seed 3 → 5 trước khi đọc lại; không đổi ngưỡng).
- **Chọn bảng:** chính theo `source_val`. Epoch đánh số từ 0; λ = 0 ở epoch ≤ 10. Nếu hơn một nửa số run M5 chọn epoch ≤ 10 thì Δ(M5 − M1) và Δ(M5 − M5c) đọc ở epoch cuối (quy ước, không dựa trên kiểm định). Δ nào trái dấu giữa `source_val` và epoch cuối thì "không kết luận" cho Δ đó. Mọi run lưu cả hai checkpoint và hai tệp dự đoán.
- **Cảnh báo (báo kèm kết quả):** tỉ lệ nhãn giả dương ở epoch được chọn < 0,02 hoặc > 0,98 ở đa số run M5 (sụp nhãn giả); null của M5 cao hơn null của M1 > 0,03 (LMMD tự tạo tín hiệu từ cấu trúc ảnh đích).
- **Báo song song, không dùng quyết định:** Δ gộp + CI ghép cặp cho mọi biến thể (thước đo hiệu ứng; tính được cho cả thí nghiệm khác từ dự đoán từng ảnh, ghi "sau khi có số, không đăng ký trước"); Δ theo fold đích (x/5, mô tả).

## 6. Độ mạnh thống kê (đã kiểm; giữ để người duyệt biết trước)
Sai số chuẩn AUROC (Hanley–McNeil, AUROC 0,68): ≈ 0,046 mỗi fold đích (42 dương), ≈ 0,021 gộp 211 dương. Mô phỏng nhị chuẩn đúng cỡ mẫu và đúng quy tắc mục 5 (4 nhóm fold nguồn có 86/41/41/43 dương: fold nguồn 0 ghép với fold đích 0 và 4; bản mô phỏng dùng 84/42/42/42 xấp xỉ; giả định tương quan điểm M1–M5 ρ = 0,8, **chưa đo**; chưa tính nhiễu huấn luyện giữa seed nên là cận lạc quan): khi Δ thật = 0, dương giả ≈ 0%; Δ thật = +0,03 → qua ≈ 30%; +0,05 → ≈ 78%; +0,08 → ≈ 100%. Nghĩa là quy tắc ít khi báo sai nhưng hay trả lời "không kết luận" với hiệu ứng nhỏ (≤ +0,04). Đó là hệ quả có chủ đích của quy tắc bảo thủ trong PROTOCOL; **ngưỡng không được nới sau khi thấy số**.

## 7. Chẩn đoán khoảng cách miền (phần chính, bước phân tích sau khi chạy, mô tả)
Từ `best.pt` đã niêm phong (mục 9), trên fold đích chưa thấy: proxy A-distance (bộ phân loại tuyến tính DRR-vs-thật trên đặc trưng 512-d, CV theo ảnh) và MMD² đặc trưng cho M1, M5c, M5. Kỳ vọng nếu LMMD hoạt động: giảm so với M1. **Mã chưa có** (không chặn việc chạy huấn luyện vì checkpoint được lưu). Ghi "sau khi có số, không đăng ký trước".

## 8. Rủi ro và kiểm soát
- Tỉ lệ dương nguồn (~1:1) khác đích (~3%): nhãn giả lệch; theo dõi mục 4–5.
- Khoảng cách giải phẫu (nguồn người lớn, đích trẻ em trung vị 1 tuổi): căn chỉnh đặc trưng có thể không bắc được cầu.
- `source_val` không thấy ảnh đích nên có thể chọn epoch trước khi LMMD có tác dụng: xử lý bằng quy tắc dự phòng (mục 5).
- Fold đích theo ảnh (manifest chưa có `patient_id`) có thể rò rỉ giữa fold; áp dụng như nhau cho mọi biến thể, nhưng M5 có pool lớn hơn nên có thể lợi hơn: ghi vào báo cáo.
- Mã a1 mới chạy trên dữ liệu giả CPU (kể cả kiểm tiếp tục sau ngắt), **chưa trên GPU và dữ liệu thật**: `smoke` trên Modal trước khi chạy suite (mục 10).
- **Dữ liệu VinDr-PCXR thuộc PhysioNet restricted (DUA cá nhân).** `docs/ACCESS_VINDR_PCXR.md` mục 4 cấm sao chép lên dịch vụ đám mây khi chưa có xác nhận; quyết định cho phép của Công Vinh (2026-12-04) đã ghi ở `docs/ACCESS_REGISTER.md`, chưa có xác nhận bằng văn bản của PhysioNet. M5/M5c cần ảnh đích trong lúc huấn luyện nên chạy trên Modal nghĩa là chép ảnh lên Volume. Cổng này đã được mở (mục 10, dòng 1); điều kiện giữ Volume nằm ở `ACCESS_REGISTER.md`.

## 9. Bằng chứng (yêu cầu bắt buộc; ảnh chụp màn hình KHÔNG phải bằng chứng)
Mọi tuyên bố về kết quả phải truy được về tệp có mã băm, tạo bởi mã đã đóng băng, có thể kiểm lại độc lập.
**Trước khi chạy (đóng băng):**
1. Commit toàn bộ mã và spec này; thẻ có chú thích (annotated) `p1-lmmd-prereg`, trong chú thích ghi sha256 của spec và của tệp suite. Sinh suite đầy đủ một lần: `python scripts/make_lmmd_suite.py --sign consolidation --arm-tag Rm --pairing paired --null-m5` → `configs/experiments/p1_lmmd_consolidation_Rm.yaml` (75 run; Modal chỉ ghi bản của lần phát lệnh vào `_modal_*.yaml`, không đè tệp này). Sha256 của spec và suite nằm trong chú thích của thẻ (`git show p1-lmmd-prereg`).
2. `python scripts/verify_splits.py --only consolidation_Rm.yaml crossfit.csv` phải khớp `configs/split_checksums.json` (cả ở máy phát lệnh và `check` trên Volume).
3. Lưu đầu ra của `smoke` và `check`, kèm số đo thời gian/epoch.
**Trong lúc chạy (mã tự ghi, đã cài và kiểm bằng test):** mỗi run có `provenance.json` (args đã giải, **mã băm cây mã nguồn** tính ngay trong container, commit/dirty của máy phát lệnh, mã băm tệp đầu vào, GPU/torch/`MODAL_TASK_ID`, ghi nhận chạy tiếp và mã đổi giữa các lần), `metrics.json` (lịch sử từng epoch), `predictions_test.csv` và `predictions_test_last.csv` (điểm từng ảnh), `best.pt`, `last.pt`, `SHA256SUMS` (kiểm bằng `sha256sum -c`); log ở `_modal_logs/`.
**Sau khi chạy:**
1. `modal volume get cxr-drr-outputs p1_lmmd outputs/`; không sửa tệp nào trong run.
2. `python scripts/summarize_lmmd.py --runs-dir outputs/p1_lmmd --sign consolidation --pairing paired` → `_summary_consolidation.{md,json}` (có mục "Kết luận máy móc" theo mục 5).
3. `python scripts/seal_evidence.py --runs-dir outputs/p1_lmmd --sign consolidation --suite configs/experiments/p1_lmmd_consolidation_Rm.yaml --spec docs/specs/P1-LMMD-m5-v2.md` (thêm `--variants M1 B1 M5` nếu dừng ở bước 2, `--variants M1 B1` nếu dừng ở bước 1) → `EVIDENCE.{json,md}`. Phải báo **ĐẠT**: đủ run theo suite (75, hoặc đúng số của các bước đã chạy), không thiếu/trùng, mọi `SHA256SUMS` đúng, **một** phiên bản mã duy nhất, không run nào đổi mã giữa chừng, `splits` và `crossfit` khớp mã băm đã đăng ký, không đầu vào nào thiếu. Nếu có vấn đề: ghi rõ và không kết luận cho đến khi giải quyết.
4. `python scripts/seal_evidence.py --verify ...` (người khác chạy lại từ đầu): kiểm mã băm và **tính lại bảng tổng hợp từ predictions** so với bảng đã lưu.
5. Lưu `outputs/p1_lmmd` (không gồm `resume.pt`) vào kho bền (kho riêng của nhóm; KHÔNG chép ảnh VinDr) kèm sha256 của gói nén; commit `EVIDENCE.*`, `_summary_*`, suite và spec; ghi số Modal app/run vào `docs/DECISIONS.md` (D-xx).
**Phạm vi bằng chứng:** chứng minh số liệu báo cáo đến từ các dự đoán và mã này, không chứng minh được huấn luyện lại sẽ trùng từng bit (GPU không tất định; kết quả sau resume có thể lệch nhỏ). Kết luận chỉ lấy từ `_summary_*` do mã sinh ra từ predictions đã niêm phong; số gõ tay hoặc đọc từ màn hình không được dùng.

## 10. Cổng trước khi chạy (tình trạng 2026-12-04; dòng 1, 3, 4 theo lời Công Vinh, chưa kiểm độc lập)
| # | Điều kiện | Tình trạng |
|---|---|---|
| 1 | Đưa VinDr-PCXR lên Modal | **Công Vinh cho phép (2026-12-04)**; chưa có xác nhận bằng văn bản của PhysioNet (xem `ACCESS_REGISTER.md`). Volume phải thuộc không gian Modal chỉ có người đã ký DUA |
| 2 | Trên máy phát lệnh: `source_splits/consolidation_Rm.yaml`, `vindr_pcxr/{manifest.csv, PNG}`, `crossfit.csv` đúng mã băm | **ĐÃ CÓ (2026-12-04)**: `yaml` và `crossfit.csv` khớp mã băm đăng ký (`verify_splits.py` OK); `manifest.csv` của nhóm; 9.125 PNG tạo từ DICOM (0 lỗi) và manifest tạo lại từ DICOM trùng từng byte với manifest của nhóm; cache DRR đủ 1.044/1.044 ca theo `yaml` |
| 3 | `smoke` trên Modal (GPU, dữ liệu thật) | Một thành viên nhóm đã chạy (theo Công Vinh). **Chạy lại một lần bằng mã mới**: bản này thêm ghi `provenance.json`/`SHA256SUMS` vào `train_cls.py`, chưa từng chạy trên GPU/Modal; smoke chỉ ~10 phút. Lưu đầu ra làm bằng chứng và ghi giây/epoch vào `docs/COMPUTE.md` |
| 4 | Secret Modal `huggingface` đọc được repo DRR | Công Vinh xác nhận đã ổn; `modal run ...::check` sẽ kiểm lại dữ liệu trên Volume |
| 5 | Git: commit, gắn thẻ có chú thích `p1-lmmd-prereg`, cây sạch (trừ tệp dữ liệu bị gitignore) | **Làm 2026-12-04**: hash commit và thẻ xem `git show p1-lmmd-prereg` |
| 6 | Mã: test qua, ghi bằng chứng + quy tắc 3/4 + cổng dừng có test | **ĐẠT** (362 test, môi trường `cxrda`) |
| 7 | Spec đã duyệt (tên + ngày ở dòng đầu) | **ĐÃ DUYỆT** (Vinh, 2026-12-04) |

## 11. Ngoài phạm vi duyệt này (phần mở rộng; viết quy tắc đọc riêng sau khi có phần chính)
M4 (AdaBN chạy riêng, báo Δ kèm CI, không quy tắc quyết định); M5-orc (nhãn thật làm nhãn giả: cận trên, dùng nhãn đích nên không phải phương pháp); M5-marg (MMD không điều kiện lớp, cần mã); M5-γ ∈ {0,1; 0,3; 3} (độ nhạy, báo hết không chọn); `--pairing full`; dấu hiệu khác và đích NIH nhi (D62, `train_cls.py` chưa đọc đích NIH).

## 12. Kết quả (điền sau khi chạy)
## 13. Kết luận và quyết định
Chưa chạy.

## 14. Sửa đổi 1 (2026-12-11; trước khi chạy run nào của suite; chờ người duyệt Công Vinh quyết)
Tệp này khôi phục từ thẻ `p1-lmmd-prereg` (thẻ không nằm trên nhánh `main`); mục 1–13 giữ nguyên.

**Tình trạng cổng bước 1 (mục 3b) theo bằng chứng đã có, ngoài suite:** M1 đông đặc N = tất cả của T1 = 0,615 [0,588; 0,642] (12 run, `patience 20`); 20 run = 0,602; biến thể tốt nhất của M1b (`m1_vis`, 20 run) = 0,637. Cả ba đều dưới 0,688. Null T1 = 0,517 (≤ 0,60). Các M1 này khác M1 của suite ở dừng sớm và `--target-fold all`, nên đây không phải bước 1 chạy đúng suite, nhưng không có lý do để kỳ vọng M1 của suite vượt 0,688 khi 52 run M1/M1b ở mọi biến thể đều dưới.

**Phương án A (đề xuất): không chạy suite.** Kết luận ghi trong mục 13: "Không chạy. Cổng bước 1 (M1 > 0,688) được đánh giá bằng bằng chứng T1 và M1b là không đạt; theo PLAN_PHASE1 thích nghi miền chỉ mở khi M1 có tín hiệu vượt B0, nên M5/M5c không diễn giải được. Không có tuyên bố nào về hiệu quả của LMMD." Lý do: (1) giữ đúng cổng đã đăng ký; (2) nhãn giả của LMMD đến từ M1 ~0,6 AUROC với tỉ lệ dương đích ~3%, nên căn chỉnh theo lớp khó có tác dụng; (3) thời gian còn lại dành cho T6, K1, R1. Hạ tầng (Modal, suite, `summarize_lmmd.py`, `seal_evidence.py`) vẫn giữ để dùng lại.

**Phương án B (chỉ khi TS. Sách hoặc nhóm yêu cầu một số liệu thích nghi miền có kiểm soát): bỏ cổng bước 1 có ghi chép, chạy bước 1 và 2.** Chạy `--only` M1, M5 (30 run, cùng suite, cùng commit). Chi phí chưa đo (60 epoch, không dừng sớm; ước ≥ 25 giờ GPU L4 tổng). Luật đọc giữ mục 5 với hai giới hạn đăng ký trước: (i) không chạy bước 3 nên **không được tuyên bố "có hiệu quả"** (thiếu null M5); (ii) kết quả chỉ có thể là "không có hiệu quả" (CI của Δ(M5 − M1) trong (−0,03; +0,03)) hoặc "mô tả, chưa hoàn tất". Báo cáo ghi rõ cổng bước 1 đã trượt và bị bỏ qua có chủ ý ngày 2026-12-11.

**Không làm trong cả hai phương án:** M5c, null M5, `--pairing full`, γ khác 1.

Quyết định: ___ (A / B)  Người quyết: ___  Ngày: ___. Ghi vào `docs/DECISIONS.md`. Nhớ xoá Volume Modal có ảnh VinDr sau khi xong (sau khi xong mọi thí nghiệm cần VinDr trên Modal, kể cả K1 nếu K1 chạy ở đó) và ghi ngày vào `docs/ACCESS_REGISTER.md`.

**Cập nhật 2026-12-13:** thích nghi miền trên cặp người lớn → người lớn (đích NIH) được viết thành spec riêng `docs/specs/P1-M5A-lmmd-adult.md`. Spec này (đích VinDr-PCXR) không đổi và chưa chạy.
