# Đặc tả thí nghiệm: P1-T6 khoảng cách tuổi của M1 (NIH nhi và người lớn)

Ngày viết: 2026-12-09 (sửa đổi 1 ngày 2026-12-11, trước khi chấm người lớn: mục 0a)  Người viết: đề xuất cho nhóm  Người duyệt: ___ (điền tên và ngày)  Trạng thái: đã duyệt theo EXPERIMENT_DESIGN_OVERVIEW 2026-12-12, chờ ghi tên và ngày; đã chạy 2026-12-13 (mục 7), kết luận: không kết luận
Mã: `src/drr_pipeline/age_gap.py`, `scripts/prep_nih_adults.py`, `scripts/diag/m1_nih_age.py` (`scripts/diagnose.py m1-nih-age`), `eval_nih.py --min-age/--label`.

## 0. Tóm tắt để nhóm duyệt (thêm 2026-12-11; không đổi luật mục 5)
- **Việc làm:** chấm lại các run M1 và null đã có (không huấn luyện) trên NIH người lớn, rồi so với NIH nhi bằng AUROC chỉ PA. Một giả thuyết (tuổi), một đối chiếu chính, một gradient.
- **Chi phí:** chỉ suy luận. Mẫu người lớn ≤ 400 bệnh nhân dương + ≤ 1.200 bệnh nhân âm, ≤ 3 ảnh/bệnh nhân (≤ ~4.800 ảnh) × số run T1 (M1 và null). Một GPU nhỏ, vài chục phút; dữ liệu NIH công khai (CC0), không đụng DUA.
- **Điều không đảo ngược:** mẫu người lớn cố định theo seed 0 trước khi chấm (`prep_nih_adults.py`); sau khi chấm không chọn lại. Ngưỡng mục 5 đã viết trước và không đổi.
- **Cái giá của một kết quả "ủng hộ H1":** chỉ là bằng chứng gián tiếp (nhãn NIH do máy rút; phổ bệnh và kích thước tổn thương khác giữa nhi và người lớn). Không đủ để kết luận "khoảng cách miền do tuổi"; chỉ đủ để đề xuất nguồn CT nhi/đích người lớn. Nguồn CT nhi hiện chưa có trong dự án.
- **Giới hạn thống kê cần biết:** Spearman trên 5 tầng thô: với 5 tầng ngẫu nhiên, ρ ≥ 0,6 xảy ra ~12% nên điều kiện (e) yếu; vì vậy H1 đòi đủ cả (a)–(e), không chỉ (e).
- **Nhóm xác nhận trước khi chấm:** (1) chấp nhận mẫu người lớn có chủ đích (cân theo tầng tuổi); (2) ngưỡng Δ ≥ +0,05 và cận không ủng hộ +0,03; (3) đọc theo mục 5 kể cả khi kết quả là "không kết luận"; (4) người duyệt: ___ ngày: ___.

## 0a. Sửa đổi 1 (2026-12-11, trước khi chấm người lớn; chưa ai thấy số người lớn)
1. **Đối chứng độ khó của bài toán (mới, bắt buộc để "ủng hộ H1").** Người lớn có thể dễ hơn với MỌI mô hình (tổn thương lớn hơn, nhãn khác), nên Δ của M1 tự nó không quy được cho khoảng cách DRR → trẻ em. Thêm **probe tham chiếu**: đặc trưng ResNet-18 ImageNet đóng băng (GAP 512-d, cùng tiền xử lý ảnh như M1) + hồi quy logistic L2 (C = 1, chuẩn hoá đặc trưng), **cross-fit theo bệnh nhân trong từng nhóm** (cột `fold` của manifest NIH nhi và người lớn), chỉ ảnh PA. Δ_probe = AUROC_probe(người lớn) − AUROC_probe(nhi). Probe dùng nhãn NIH của chính nhóm đó, chỉ để đo độ khó; không so trực tiếp với M1. Mã: thêm vào `diag/m1_nih_age.py` (chưa viết).
2. **Thêm điều kiện (f) vào mục 5:** Δ_M1 − Δ_probe > 0 (ước lượng điểm). Nếu Δ_probe ≥ Δ_M1: kết luận **"khác biệt về độ khó của bài toán, không quy cho tuổi"** (kể cả khi (a)–(e) đạt). Nếu probe không có kịp: không được tuyên bố "ủng hộ H1"; chỉ báo mô tả.
3. **Checkpoint dùng để chấm (quyết TRƯỚC khi chấm, ghi vào mục 7):** ưu tiên 12 `best.pt` M1 + 12 `best.pt` null N = tất cả của T1 (seed 0–2; máy người chạy T1). Nếu không còn: chạy lại đúng cấu hình T1 (`configs/suites/p1_t1_consolidation.yaml`, chỉ `nall` và null `nall`, 24 run, ~8 giờ GPU L4) rồi chấm cả nhi lẫn người lớn bằng các run mới. **Không** thay bằng `m1_vis` của M1b (không có null nên không kiểm được (d)).
4. **Hạn chót:** chấm xong trong 2 ngày đầu của đợt chạy cuối; nếu quá hạn, T6 ghi "không chạy" trong báo cáo, không chạy một phần.

## 0b. Sửa đổi 2 (2026-12-12, kỹ thuật, trước khi chấm người lớn; chưa ai thấy số người lớn)
1. **Mẫu người lớn loại mọi bệnh nhân có ảnh lúc < 18 tuổi** (1.600 bệnh nhân; 161 người có ảnh ở cả hai phía 18 tuổi). Lý do: CI mục 4 lấy mẫu lại hai nhóm ĐỘC LẬP theo bệnh nhân, nên hai nhóm không được chung bệnh nhân. Cùng quy tắc với R1. Bệnh nhân dương (có ảnh Consolidation ở bất kỳ lần khám nào) không được lấy làm âm.
2. Mẫu đã tạo và cố định (seed 0): `data/processed/nih_adults/` 2.438 ảnh, 1.596 bệnh nhân; mỗi tầng 18–29/30–44/45–59/≥60 có 100 bệnh nhân dương (50/48/46/46 có ảnh PA) và 300 bệnh nhân âm. Điều kiện (a) (≥ 30 bệnh nhân dương PA mỗi nhóm; nhi có 48) đạt được về số lượng.
3. Mã probe (mục 0a.1) đã viết: `age_gap.probe_delta`, `scripts/extract_nih_feats.py`; Δ_probe chỉ được tính cùng lúc chấm M1 (`diagnose.py m1-nih-age`), không xem trước.
4. Checkpoint (cập nhật 2026-12-13): nhóm chốt dùng 24 `best.pt` GỐC của T1 do Đạt gửi (`outputs/p1_t1`), không chạy lại; bản chạy lại (`configs/suites/p1_t1_ckpt_rerun.yaml`, 24 run) chỉ là phương án dự phòng nếu không nhận đủ. Lệnh: `docs/RUNBOOK_FINAL_RUNS.md` mục 1–2.

## 1. Câu hỏi
H1: khoảng cách miền DRR (CT người lớn) -> X-quang nhũ nhi/trẻ em của M1 là do TUỔI. Trên cùng nguồn NIH ChestX-ray14, M1 (huấn luyện chỉ trên DRR) có AUROC đông đặc cao hơn ở người lớn so với trẻ em, và AUROC tăng theo tuổi.
H0: AUROC của M1 không phụ thuộc tuổi (khoảng cách nằm ở chỗ khác: DRR/nhãn nguồn, hoặc khác biệt chung giữa DRR và X-quang thật).
Bối cảnh (đã có số, ghi để người đọc biết tại sao hỏi): M1 N=tất cả trên VinDr 0,615, dưới B0 0,688; trên NIH nhi PA 0,701 (12 run). Trong VinDr (chủ yếu < 10 tuổi) M1 phẳng theo tuổi (0,632 / 0,613 / 0,631 / 0,614 cho <6, 6–12, 12–24, ≥ 24 tháng; `_diag_m1_strata_20runs.md`), nên giả thuyết chỉ kiểm được bằng dải tuổi rộng hơn của NIH.

## 2. Dữ liệu
- Mô hình: các run M1 thật và null N = tất cả của T1 (`outputs/p1_t1`, chọn theo args: a0, không `max_train_cases`); không huấn luyện lại, không dùng nhãn NIH.
- NIH nhi: manifest sẵn (`data/processed/nih_peds`, tuổi < 18, đông đặc dương/âm = No Finding).
- NIH người lớn: `scripts/prep_nih_adults.py`, tuổi ≥ 18, tối đa 100 bệnh nhân dương mỗi tầng tuổi (18–29, 30–44, 45–59, ≥ 60), 3× bệnh nhân âm, ≤ 3 ảnh/bệnh nhân, seed 0, cố định sau khi chấm. Cùng quy tắc nhãn như nhi.
- Bảng mô tả: tầng <10, 10–13, 14–17, 18–29, 30–44, 45–59, ≥ 60; tầng có < 30 bệnh nhân dương PA chỉ mô tả. NIH nhi chỉ có ~48 bệnh nhân dương PA nên **cho Spearman nhi gộp một tầng "<18"** (tầng gradient: <18, 18–29, 30–44, 45–59, ≥ 60).
- Giấy phép: NIH ChestX-ray14 công khai (CC0); không đưa ảnh lên repo.

## 3. Cấu hình
Không có huấn luyện mới. Chấm best.pt của các run (cần GPU nhỏ): `eval_nih.py --sign consolidation --all --out-root outputs/p1_t1` (nhi, đã có) và bản người lớn (lệnh trong RUNBOOK mục dưới). Đường tắt metadata (tuổi, tuổi², giới, AP) ngoài-fold theo bệnh nhân được báo cạnh M1 trong từng tầng.

## 4. Chỉ số
Chính: AUROC chỉ PA của điểm TB theo run, Δ = người lớn − nhi; CI 95% bootstrap theo bệnh nhân (hai nhóm lấy mẫu lại độc lập). Phụ: AUROC gộp có trọng số tư thế theo tầng, Δ theo từng run (mô tả), Spearman(thứ tự tầng tuổi, AUROC PA).

## 5. Cách đọc kết quả (đăng ký trước, đặt TRƯỚC khi chấm người lớn)
- **Ủng hộ H1** khi đủ tất cả: (a) ≥ 30 bệnh nhân dương PA ở mỗi nhóm (nhi, người lớn); (b) Δ ≥ +0,05; (c) cận dưới CI của Δ > 0; (d) null N = tất cả của người lớn (PA) ≤ 0,60; (e) Spearman ≥ +0,6 qua ≥ 4 tầng gradient đủ ca (≥ 30 bệnh nhân dương PA mỗi tầng); (f) Δ_M1 − Δ_probe > 0 (sửa đổi 1, mục 0a).
- **Khác biệt độ khó** khi Δ_probe ≥ Δ_M1 (sửa đổi 1): không quy cho tuổi.
- **Không ủng hộ** khi cận trên CI của Δ < +0,03 (CI loại trừ khoảng cách đáng kể).
- **Không đọc** khi null người lớn (PA) > 0,60: có đường tắt, không diễn giải Δ.
- **Không kết luận** trong các trường hợp còn lại (không thêm run; không đổi ngưỡng).
- Không dùng kết quả để đổi cổng 0,688 của T1.

## 6. Rủi ro và kiểm soát
- Nhãn NIH do máy rút từ báo cáo, nhiễu; "Consolidation" dễ lẫn với Infiltration/Pneumonia ở người lớn. Δ chỉ là bằng chứng gián tiếp về tuổi.
- Người lớn và nhi khác phổ bệnh, tỉ lệ AP/PA, thiết bị, kích thước tổn thương. Kiểm soát: chỉ PA cho kết luận chính; báo metadata B0 và null cạnh M1; bệnh nhân dương PA phải đủ.
- Mẫu người lớn là mẫu có chủ đích (cân theo tầng tuổi, tỉ lệ âm:dương khác nhi): AUROC không phụ thuộc tỉ lệ lớp, nhưng cấu trúc âm khác nhau; ghi trong báo cáo.
- 12 run dùng chung ảnh nên CI theo bệnh nhân không tính dao động giữa run; Δ theo run được báo như mô tả.
- Số phép so sánh: một đối chiếu chính, một gradient; các tầng khác chỉ mô tả.

## 7. Kết quả (điền sau khi chạy)
Checkpoint dùng: **T1 gốc** (nhóm chốt 2026-12-12, không chạy lại; ghi trước khi chấm người lớn). Không có bản chạy lại.
Chạy ngày 2026-12-13 (CPU, chỉ suy luận). Báo cáo đầy đủ: `outputs/p1_t1/_diag_m1_nih_age.md`.
- Kiểm checkpoint: `metrics.json` của 24 run trùng T1 gốc; chấm lại NIH nhi lệch tối đa 0,0004 so với kết quả đã có (24/24 run), kiểm trước khi chấm người lớn. Điểm nhi chấm lại ở `outputs/nih_t1` (thư mục `outputs/nih/consolidation` không có `_predictions.csv`), người lớn ở `outputs/nih_adults`.
- Đối chiếu chính (PA, điểm TB 12 run): người lớn 0,815, nhi 0,746; Δ = +0,070, CI 95% [−0,013; +0,157]. Bệnh nhân dương PA: 190 và 48.
- Δ theo từng run (mô tả): TB +0,080, SD 0,032, 12/12 dương.
- Gradient: ρ = 0,200 qua 5 tầng (<18: 0,746; 18–29: 0,822; 30–44: 0,868; 45–59: 0,779; ≥ 60: 0,799).
- Null (PA): người lớn 0,571, nhi 0,486.
- Probe: người lớn 0,686, nhi 0,673; Δ_probe = +0,013; Δ_M1 − Δ_probe = +0,057 (ước lượng điểm, không có CI).

| Điều kiện mục 5 | Kết quả |
|---|---|
| (a) ≥ 30 bệnh nhân dương PA mỗi nhóm | đạt |
| (b) Δ ≥ +0,05 | đạt |
| (c) cận dưới CI > 0 | **không đạt** (−0,013) |
| (d) null người lớn PA ≤ 0,60 | đạt |
| (e) Spearman ≥ 0,6 | **không đạt** (0,200) |
| (f) Δ_M1 − Δ_probe > 0 | đạt |

## 8. Kết luận và quyết định
**Không kết luận** (mục 5): H1 thiếu (c) và (e); cận trên CI +0,157 nên cũng không thuộc "không ủng hộ". Không thêm run, không đổi ngưỡng, không đổi cổng 0,688 của T1.

Luật đọc đã đăng ký: Theo mục 5. Nếu H1 được ủng hộ, kết quả âm của T1 giải thích được bằng tuổi và hướng tiếp theo là nguồn CT nhi hoặc đích người lớn; nếu không, nghi ngờ chuyển sang DRR/nhãn nguồn.
