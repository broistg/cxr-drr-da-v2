# Đặc tả thí nghiệm: P1-R1 nguồn X-quang người lớn thật (NIH) so với nguồn DRR, đông đặc, đích VinDr-PCXR

Ngày viết: 2026-12-11  Người viết: đề xuất cho nhóm  Người duyệt: ___ (điền tên và ngày)  Trạng thái: đã duyệt theo EXPERIMENT_DESIGN_OVERVIEW 2026-12-12, chờ ghi tên và ngày; **sửa đổi 1 (mục 10) phải có trước khi chạy**
Mã (viết 2026-12-12): `scripts/prep_nih_adults.py --mode r1`, `scripts/fetch_nih_hf.py`, `scripts/qc_nih_images.py`, `scripts/train_real_src.py`, `configs/suites/p1_r1.yaml`, `scripts/summarize_r1.py`. Tái dùng `Net`, bộ đọc ảnh VinDr (`load_png_split`), `eval_nih.py`.

## 1. Câu hỏi
Đồ án dùng DRR vì nhãn X-quang nhi khan hiếm. Mốc tự nhiên mà hội đồng sẽ hỏi: nếu thay DRR bằng **X-quang người lớn thật có nhãn công khai** (NIH ChestX-ray14) thì phát hiện đông đặc trên VinDr-PCXR tốt hơn bao nhiêu? Mốc này tách hai nguồn của kết quả âm T1: (i) DRR không giống X-quang thật, (ii) khác biệt người lớn → trẻ nhỏ/bộ dữ liệu.
- **Q1 (chính):** R1 (ResNet-18 học trên NIH người lớn) so với M1 (học trên DRR, T1) trên VinDr-PCXR.
- **Q2:** R1 có vượt cận trên B0 cross-fit 0,688 không.
H0 (Q1): AUROC(R1) − AUROC(M1) nằm trong (−0,03; +0,03).

## 2. Dữ liệu
- **Nguồn:** NIH ChestX-ray14 (CC0), `Data_Entry_2017.csv`. Tuổi 18–100. Dương = có nhãn `Consolidation`; âm = chỉ `No Finding`; ảnh nhãn bệnh khác bị bỏ (cùng quy tắc như NIH nhi, D62). **Loại mọi bệnh nhân có bất kỳ ảnh nào lúc < 18 tuổi** (1.600 bệnh nhân) để NIH nhi vẫn độc lập.
- Số đã đếm (2026-12-11): 2.023 bệnh nhân dương (4.345 ảnh; 1.121 bệnh nhân có ảnh PA), 23.543 bệnh nhân âm. **Đính chính 2026-12-12:** 23.543 tính cả 1.664 bệnh nhân dương có ảnh No Finding ở lần khám khác; sau khi loại họ (bệnh nhân dương không làm âm) còn 21.879 bệnh nhân âm, vẫn dư cho 6.069 cần lấy.
- **Mẫu đã tạo (2026-12-12, seed 0, cố định):** `data/processed/nih_r1/` 8.092 ảnh = 2.023 dương (978 PA) + 6.069 âm (5.081 PA), 4 fold ~506/1.517; ảnh đã tải (`fetch_nih_hf.py`) và kiểm chất lượng (`qc.md`). Lệch tư thế: dương AP 52 %, âm AP 16 % (đường tắt ở nguồn; xem mục 6).
- **Mẫu (seed 0, cố định trước khi huấn luyện):** mọi bệnh nhân dương, 3× số đó bệnh nhân âm ngẫu nhiên; **1 ảnh/bệnh nhân** (ngẫu nhiên; dương lấy ảnh có nhãn đông đặc). ~8.100 ảnh (~3 GB). 4 fold theo bệnh nhân (phân tầng theo nhãn).
- Mẫu này có thể trùng bệnh nhân với mẫu người lớn của T6; không ảnh hưởng vì T6 không chấm R1 và R1 không chấm NIH người lớn.
- **Đích:** VinDr-PCXR tập gộp (`crossfit.csv`, mọi ảnh dương/âm, giống M1 `--target-fold all`; không dùng nhãn đích). Đích phụ: NIH nhi (mô tả; xem mục 6).
- Giấy phép: huấn luyện chỉ dùng NIH công khai nên chạy được trên nền tảng ngoài (Modal/Kaggle); **chấm VinDr chỉ trên máy người đã ký DUA** hoặc Volume Modal đã ghi ở `ACCESS_REGISTER.md`.

## 3. Cấu hình
- ResNet-18 khởi tạo ImageNet, ảnh 256 px xám → 3 kênh, cùng tiền xử lý và chuẩn hoá như khi chấm M1 trên VinDr; tăng cường mặc định của M1.
- AdamW lr 1e-4, wd 1e-4, batch 32, tối đa 30 epoch, cosine; `pos_weight` = 3.
- **Chọn checkpoint:** AUROC trên fold NIH người lớn giữ ra (tương tự `source_val` của M1: chỉ dữ liệu nguồn); dừng sớm `patience` 5.
- **R1:** 4 fold × 3 seed = 12 run. **Null-R1:** nhãn xáo, 4 fold × seed 0 = 4 run (kiểm tính đúng; lệch PROTOCOL "≥ 12 null" vì R1 không phải phương pháp được tuyên bố "có hiệu quả", chỉ là mốc).
- Ước tính: ~10 phút/run trên L4 → ~3 giờ GPU tổng. Mọi lựa chọn ở đây cố định; không dò siêu tham số trên VinDr.

## 4. Chỉ số
- Chính: AUROC trên VinDr tập gộp, trung bình 12 run. Δ = R1 − M1 (M1: 12 run N = tất cả của T1, seed 0–2). CI 95% bootstrap theo ảnh (1.000 lần, cùng chỉ số mẫu cho cả hai nhánh; mỗi lần tính TB AUROC theo run của mỗi nhánh rồi lấy hiệu). Báo SD giữa run, AP, độ nhạy tại đặc hiệu 90%.
- Phụ: AUROC theo tầng MONOCHROME1 và tầng tuổi (như `m1-strata`); NIH nhi PA/AP/trọng số tư thế.

## 5. Cách đọc kết quả (đăng ký trước)
**Điều kiện đọc:** AUROC trên fold NIH người lớn giữ ra của R1 ≥ 0,70 (R1 học được bài toán ở nguồn) và Null-R1 trên VinDr ≤ 0,60. Không đạt: "không đọc".
- **Q1:**
  - **X-quang người lớn thật tốt hơn DRR:** Δ ≥ +0,03 và cận dưới CI > 0.
  - **Tương đương:** CI của Δ nằm trong (−0,03; +0,03).
  - **DRR tốt hơn:** Δ ≤ −0,03 và cận trên CI < 0.
  - **Không kết luận:** còn lại.
- **Q2:** "R1 vượt đường tắt" khi AUROC R1 > 0,688; ngược lại "R1 cũng không vượt B0".
- **Cách đọc chung (đăng ký trước, mô tả):**
  - R1 không vượt 0,688 **và** Q1 "tương đương" hoặc "DRR tốt hơn": nút thắt chính không phải độ thật của DRR mà là khoảng cách người lớn → trẻ nhỏ / bộ dữ liệu / nhãn VinDr; DRR ngang X-quang người lớn thật như nguồn.
  - R1 vượt 0,688 **và** Q1 "X-quang thật tốt hơn": độ thật của DRR là nút thắt chính.
  - Các tổ hợp khác: báo như trên, không thêm diễn giải.

## 6. Rủi ro và kiểm soát
- Nhãn NIH do máy rút từ báo cáo; "Consolidation" lẫn Infiltration/Pneumonia. Nhãn VinDr là hộp của một bác sĩ. Hai định nghĩa nhãn khác nhau làm R1 thiệt, giống như mask ReX làm M1 thiệt; ghi trong báo cáo.
- Số ảnh dương nguồn khác nhau (R1 ~2.000 ảnh; M1 522 CT × nhiều tư thế). Không cân bằng số lượng; R1 là mốc "dữ liệu thật công khai sẵn có", không phải so sánh cùng cỡ.
- **NIH nhi là cùng bệnh viện, cùng máy, cùng cách rút nhãn với nguồn R1** nên R1 có lợi thế lớn ở đó: chỉ mô tả, không so với M1 trên NIH nhi.
- VinDr chia theo ảnh, nhưng R1 và M1 đều không dùng nhãn VinDr nên không có rò rỉ đích.
- **Lệch tư thế ở nguồn (đo 2026-12-12):** dương AP 52 % so với âm 16 %, và ảnh dương thường có chữ "PORTABLE", dây điện tim, ống. AUROC giữ ra ≥ 0,70 (điều kiện đọc) có thể đạt nhờ đường tắt này. Báo kèm (mô tả, không đổi luật): AUROC giữ ra chỉ PA (ghi mỗi epoch) và mốc logistic [tuổi, tuổi², giới, AP] trên nguồn (`summarize_r1.py`). **Đã đo mốc này (chỉ nhãn NIH, chưa chạy R1): 0,706 (chỉ PA 0,570)**, tức điều kiện đọc ≥ 0,70 đạt được bằng metadata. Đề xuất sửa đổi cho nhóm quyết trước khi chạy: `docs/DATA_CHECK_FINAL_RUNS.md` mục 5.
- Tiền xử lý: NIH là MONOCHROME2; VinDr có MONOCHROME1 (đã chuyển khi tạo PNG). Kiểm mắt 10 ảnh mỗi bộ sau tiền xử lý trước khi huấn luyện.

## 7. Kết quả (chạy 2026-12-13; báo cáo đầy đủ `outputs/p1_r1/_summary_r1.md`)
Cấu hình đúng mục 3 và Sửa đổi 1 (mục 10), không đổi gì sau khi thấy số. M1 so sánh = 12 run T1 gốc (N = tất cả, seed 0–2). VinDr: 6.261 ảnh, 211 dương. CI bootstrap theo ảnh (1.000 lần).

| nhánh | AUROC VinDr TB ± SD | AP TB | độ nhạy @ đặc hiệu 90 % |
|---|---|---|---|
| R1 (12 run) | 0,684 ± 0,030 | 0,081 | 0,272 |
| M1 (T1 gốc, 12 run) | 0,615 ± 0,059 | 0,094 | 0,211 |
| Null-R1 (4 run) | 0,509 ± 0,049 | 0,038 | 0,121 |

- **Điều kiện đọc (Sửa đổi 1):** AUROC NIH người lớn giữ ra chỉ PA **0,850** (cần ≥ 0,70, đạt; toàn bộ 0,885, mô tả; mốc metadata 0,706 và chỉ PA 0,570). Null-R1 VinDr **0,509** (cần ≤ 0,60, đạt).
- **Δ = R1 − M1 = +0,069 [+0,040; +0,097]** (CI theo ảnh, không gồm dao động giữa run; SD giữa run: R1 0,030, M1 0,059).
- Theo tầng VinDr (mô tả): MONOCHROME1 R1 0,692 / M1 0,622; MONOCHROME2 0,461 / 0,644 (22 dương / 52 ảnh, không đọc được); tuổi < 6 tháng 0,653 / 0,626; 6–12 0,664 / 0,622; 12–24 0,704 / 0,643; ≥ 24 0,695 / 0,621.
- NIH nhi (mô tả; cùng bệnh viện và cách rút nhãn với nguồn R1 nên R1 có lợi thế, không so với M1): gộp 0,827, trọng số tư thế 0,734, PA 0,796, AP 0,740.
- Epoch được chọn (`best_epoch` trong `metrics.json`, kiểm chất lượng huấn luyện, không dùng để đổi cấu hình): ___ (điền; lệnh: `Get-ChildItem outputs/p1_r1 -Recurse -Filter metrics.json | % { $m = Get-Content $_.FullName -Raw | ConvertFrom-Json; "{0}: best_epoch={1} epochs_run={2}" -f $_.Directory.Name, $m.best_epoch, $m.epochs_run }`; nếu phần lớn best_epoch ≤ 2 thì chọn checkpoint đang thiên về tư thế, ghi vào mục 8).
- Giới hạn: nhãn NIH do máy rút từ báo cáo (Consolidation lẫn Infiltration/Pneumonia); nhãn VinDr là hộp của một bác sĩ; nguồn lệch tư thế (dương AP nhiều hơn âm); số ca dương nguồn khác M1 (R1 là mốc "dữ liệu thật công khai sẵn có", không so cùng cỡ).

## 8. Kết luận và quyết định
Theo mục 5 (đã chạy; điều kiện đọc đạt):
- **Q1: X-quang người lớn thật tốt hơn DRR** (Δ +0,069, cận dưới CI +0,040 > +0,03).
- **Q2: R1 không vượt B0** (0,684 ≤ 0,688). Hai số sát nhau; không tuyên bố R1 hơn B0.
- Cách đọc chung: tổ hợp khác; báo như trên, không thêm diễn giải (mục 5).

Diễn giải (không thêm điều kiện mới): (1) R1 học được tổn thương trên nguồn, không chỉ tư thế (giữ ra 0,850 so với mốc metadata 0,570 chỉ PA), nhưng chuyển sang đích nhi VinDr chỉ còn 0,684: khoảng cách nguồn-đích (người lớn/nhi, nhãn máy/nhãn hộp bác sĩ) vẫn lớn. (2) Với dấu hiệu đông đặc và đích VinDr-PCXR, DRR làm nguồn thay thế yếu hơn dữ liệu thật công khai; giá trị còn lại của DRR phải được kiểm ở chỗ khác (K1: tiền huấn luyện rồi thêm K nhãn đích; nhãn vị trí mà dữ liệu thật không có). (3) Không kết luận "dữ liệu thật luôn hơn DRR cùng cỡ" (không cùng cỡ mẫu và nhãn). (4) Ghi vào `docs/DECISIONS.md` (D67) và đặt cạnh T1, T6 trong báo cáo (ba thí nghiệm cùng trả lời "vì sao M1 không vượt B0"). Không chạy thêm R1; ghép R1 với M1 hay metadata nếu làm là "sau khi thấy số".


## 9. Việc trước khi chạy (2026-12-12: bước 2–3 đã làm; mã `train_real_src.py`, `configs/suites/p1_r1.yaml`, `summarize_r1.py`, test `tests/test_r1_t6_prep.py`; lệnh `docs/RUNBOOK_FINAL_RUNS.md` mục 4)
1. Nhóm duyệt; ghi tên và ngày ở dòng đầu.
2. Mã chọn mẫu + tải ảnh (`fetch_nih_images.py --manifest ... --all`), kiểm số bệnh nhân/ảnh khớp mục 2.
3. `train_real_src.py` + test trên dữ liệu giả; một run thử.
4. 16 run; chấm VinDr trên máy có DUA; tổng hợp; điền mục 7–8.

## 10. Sửa đổi 1 (2026-12-13, TRƯỚC khi chạy bất kỳ run R1 nào; chưa ai thấy số R1)
**Lý do.** `docs/DATA_CHECK_FINAL_RUNS.md` mục 1 và 5: logistic chỉ trên [tuổi, tuổi², giới, AP] đã cho AUROC **0,706** trên nguồn R1 (cross-fit 4 fold; chỉ PA **0,570**). Điều kiện đọc ở mục 5 ("AUROC giữ ra ≥ 0,70") vì vậy đạt được mà không cần nhìn tổn thương (nguồn lệch tư thế: dương AP 52 % so với âm AP 16 %). Hai số trên đo từ nhãn và metadata của mẫu, không từ đầu ra của R1.
**Thay đổi (chỉ điều kiện đọc ở mục 5).** "AUROC trên fold NIH người lớn giữ ra của R1 ≥ 0,70" → "**AUROC giữ ra chỉ ảnh PA** (trung bình 12 run R1; `heldout_auroc_PA` trong `metrics.json`) **≥ 0,70**". Giữ nguyên: Null-R1 trên VinDr ≤ 0,60, luật Q1 (±0,03), Q2 (0,688), cách đọc chung. Mục 4 báo thêm (mô tả): AUROC giữ ra toàn bộ và hai mốc metadata (0,706; PA 0,570). Mã: `summarize_r1.py` dùng AUROC giữ ra chỉ PA cho điều kiện đọc.
**Giới hạn.** (i) Chọn checkpoint và dừng sớm vẫn theo AUROC giữ ra toàn bộ (cấu hình huấn luyện ở mục 3 không đổi, để không đổi run sau khi viết luật); chọn theo toàn bộ có thể ưu tiên epoch học tư thế. (ii) Tập giữ ra chỉ PA nhỏ hơn: AUROC PA dao động hơn. (iii) Nếu AUROC PA < 0,70 thì kết quả là "không đọc (điều kiện đọc không đạt)", một kết quả hợp lệ và phải ghi như vậy; không hạ ngưỡng sau khi thấy số.
