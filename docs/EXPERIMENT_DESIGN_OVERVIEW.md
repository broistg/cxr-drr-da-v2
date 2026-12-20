# Tổng quan thiết kế thí nghiệm của đồ án (bản 2026-12-11)

Mục đích: một trang cho người đọc (nhóm, TS. Sách, hội đồng) thấy toàn bộ thí nghiệm của đồ án: câu hỏi, trạng thái, kết quả đã có, cổng quyết định, và các đề xuất mới (T6, K1, M5). Không thay spec: quy tắc đọc kết quả nằm ở từng spec trong `docs/specs/` và `docs/PROTOCOL.md`. Số trong file này chép từ các spec và `docs/DECISIONS.md`; nếu lệch thì spec đúng.

Quy ước: **[ĐK]** = quy tắc đăng ký trước khi chạy; **[sau]** = phân tích sau khi đã thấy số (mô tả, không đổi kết luận).

## 1. Câu hỏi nghiên cứu và khung thiết kế

Câu hỏi: ảnh DRR dựng từ CT người lớn (có nhãn/mask) có giúp phát hiện (và định vị) một dấu hiệu trên X-quang ngực thật của trẻ em không, và thích nghi miền có cải thiện thêm không?

Khung chung (`PROTOCOL.md`, `PLAN_PHASE1.md`):
- Nhị phân theo dấu hiệu. Đông đặc là dấu hiệu chính; tràn dịch là dấu hiệu thứ hai. Tràn khí và tim to đã hoãn (`BACKLOG.md`).
- Nguồn: CT-RATE + ReXGroundingCT. Dương lấy từ CT có mask; âm là nhánh **Rm** (ghép cặp theo tuổi, spacing, hãng máy). Chia fold theo bệnh nhân CT (4 fold × 3 seed).
- Đích: VinDr-PCXR (đông đặc; 211 ảnh dương, cross-fit 5 fold, D59) và NIH ChestX-ray14 nhi (tuổi < 18; tràn dịch 139 và đông đặc 115 bệnh nhân dương; báo PA/AP riêng).
- Mô hình: ResNet-18 khởi tạo ImageNet, huấn luyện chỉ trên DRR (M1); chọn checkpoint theo `source_val`.
- Đối chứng: **B0** (hồi quy logistic trên yếu tố ngoài tổn thương: tuổi, MONOCHROME1, kích thước, độ sáng...), **null** (nhãn xáo, ≥ 12 run).
- Luật "có hiệu quả": Δ ≥ +0,03 so với M1 ở ≥ 3/4 fold, CI ghép cặp không chứa 0, "thật − null" dương (`PROTOCOL.md` mục 4).
- Cổng nền cho mọi nhánh phía sau: M1 phải vượt cận trên CI của B0 cross-fit (**0,688**) và thắng null, nếu không thì các nhánh thích nghi miền không diễn giải được.

## 2. Bảng các thí nghiệm

| Mã | Câu hỏi | Chi phí | Trạng thái | Kết quả chính |
|---|---|---|---|---|
| **B0** | Yếu tố ngoài tổn thương tự nó cho AUROC bao nhiêu? | CPU | Đã chạy | Đông đặc VinDr cross-fit: B0 đầy đủ 0,647, cận trên CI 0,688 (metadata 0,643) |
| **T1** | M1 đông đặc, đường cong số CT nguồn N = 10…tất cả | 84 run | Xong 12/03; mục 7a bổ sung 12/10 | M1 (N = tất cả) 0,615 [0,588; 0,642] < 0,688. Đường cong không đơn điệu (0,590; 0,601; 0,575; 0,551; 0,615). Null 0,517. Thật − null +0,098. **Cổng 0,688: trượt** |
| **T3** | M1 tràn dịch, đích NIH nhi | 24 run | Xong 12/03 | Trọng số tư thế 0,684 [0,652; 0,715], PA 0,736; thật − null +0,154, 12/12 cặp. Theo luật [ĐK]: "chưa chứng minh" (không vượt cận 0,697 của B0 chưa trọng số). **[sau]** B0 có trọng số tư thế chỉ 0,514, M1 vượt xa |
| **M1b** | Sửa phía nguồn của M1 (lọc tư thế `m1_vis`, một tư thế) | 32 run (Modal) | Xong 12/08–12/09; duyệt, sửa đổi 3 | `m1_vis` Δ +0,035 [+0,017; +0,053] nhưng chỉ 2/4 fold → "không kết luận"; `onepose` "không cải thiện". Hàng C: không chạy null, đóng cổng DA |
| **M1b post hoc** | Ảnh có thêm thông tin ngoài metadata không? | CPU | Xong 12/09 **[sau]** | Ensemble 20 run 0,699; B0 + điểm ảnh 0,739 (Δ so B0 +0,092 [+0,060; +0,125]); null ghép 0,650 ≈ B0. Ensemble một mình chưa vượt B0 có kiểm định (Bonferroni [−0,006; +0,109]). Tài liệu: `P1-M1b-image-vs-B0.md` |
| **T5** | Định vị đông đặc bằng U-Net trên DRR; đơn nhiệm (S) so với đa nhiệm (J) | 48 run | Xong 12/11 | Q1 không đạt: S − Null-S −0,008 [−0,040; +0,024]. Pointing 0,13–0,16 là tiên nghiệm vị trí. J − M1 về phát hiện −0,011 [−0,030; +0,008]. Mask ReX mờ (66% pixel `pi2` < 0,05). Đề xuất đóng nhánh phân vùng |
| **NEG** | Nguồn âm Rm so với N | 48 run/suite | Chưa chạy | Cổng: T1 phải vượt 0,688; không đạt nên không chạy |
| **M2 (FDA)** | FDA β = 0,05 có hơn M1? | 80 run | Spec nháp, chưa chạy | Cổng M1 > 0,688 trượt → không chạy |
| **M4 (AdaBN)** | Cập nhật thống kê BN trên pool đích | 80 run | Spec nháp, chưa chạy | Cổng trượt. Thăm dò **[sau]** trên 20 checkpoint M1 gốc (T1): 0,603 → 0,655, Δ +0,052 [+0,035; +0,069], 17/20 dương, chủ yếu giảm phương sai; chưa có null |
| **M5, M5c (LMMD)** | LMMD có giúp, và phần tăng đến từ LMMD hay từ BN? | 75 run (30 / 45 / 75 theo bước) | Spec duyệt 12/04, thẻ `p1-lmmd-prereg`, hạ tầng Modal xong; **chưa chạy** | Xem mục 4.3 |
| **M5A (LMMD, đích người lớn)** | LMMD có giúp khi nguồn DRR và đích X-quang đều là người lớn (NIH)? | 57 run (12 / 27 / 57 theo bước) | Spec viết 12/13, chờ duyệt; mã xong, **chưa chạy GPU** | Bổ sung sau khi thấy T6; spec `P1-M5A-lmmd-adult.md` |
| **T6** (đề xuất, Đạt) | Khoảng cách miền do tuổi? M1 trên NIH người lớn so với nhi | Chỉ suy luận (+ 24 run chạy lại checkpoint T1) | Duyệt; mã + dữ liệu xong 12/12 (sửa đổi 2) | Chờ checkpoint. `RUNBOOK_FINAL_RUNS.md` |
| **K1** (đề xuất, Đạt) | DRR có giá trị như tiền huấn luyện khi có K nhãn đích? | 15 ô × 12 tinh chỉnh 300 bước + probe | Duyệt; mã xong 12/12, kiểm gần trùng 0/211 | Chờ checkpoint. `RUNBOOK_FINAL_RUNS.md` |
| **R1** (đề xuất mới 12/11) | Nguồn X-quang người lớn thật (NIH) so với nguồn DRR, đích VinDr | 16 run (~3 giờ GPU) | Duyệt; mã + dữ liệu (8.092 ảnh) xong 12/12 | Sẵn sàng chạy. `RUNBOOK_FINAL_RUNS.md` |
| Bảng chuẩn còn thiếu | M7 (BiomedCLIP zero-shot), M8 (Rad-DINO + K nhãn), Trần (giám sát đầy đủ) | | Chưa làm | `BACKLOG.md` ghi "chưa làm" |

## 3. Bức tranh kết quả hiện tại (tóm tắt, để đọc các đề xuất mới)

1. **Đông đặc → VinDr-PCXR: kết quả âm, và đã được kiểm nhiều hướng.** M1 0,615, dưới B0 (cận trên 0,688). Thêm CT không giúp (đường cong không đơn điệu). Sửa phía nguồn (M1b) không qua cổng. Định vị (T5) không hơn tiên nghiệm vị trí.
2. **Nhưng M1 có tín hiệu thật, chỉ không đủ mạnh một mình.** Thật − null +0,098 (T1); M1 + metadata hơn metadata 0,643 → 0,688 (20/20 run dương, hoán vị cột M1 cho Δ ≈ 0) **[sau]**; ensemble + metadata 0,739 **[sau]**. Tín hiệu này không nằm ở vùng tổn thương theo CAM (pointing 0,041; enrichment trung vị 1,06).
3. **Chọn checkpoint là điểm nghẽn.** `source_val` gần như không dự đoán được đích (ρ theo epoch ≈ 0,2); AUROC từng run `m1_vis` dao động 0,58–0,74 (SD 0,043); T1 chọn epoch 2/60 ở N = tất cả. Ensemble và AdaBN đều tăng chủ yếu nhờ giảm phương sai **[sau]**.
4. **Tràn dịch → NIH nhi: kết quả dương duy nhất** (0,684; PA 0,736; hơn null 12/12), nhưng đích là nhãn do máy rút từ báo cáo, trẻ lớn (73% từ 10 tuổi), và theo luật [ĐK] gốc là "chưa chứng minh".
5. **Khoảng cách tuổi là giải thích chưa kiểm:** M1 trên NIH nhi PA 0,701 so với VinDr (trung vị 1 tuổi) 0,615, nhưng NIH nhi và VinDr khác cả nhãn, thiết bị, phổ bệnh.

## 4. Ba đề xuất mới

### 4.1. T6: khoảng cách tuổi (`docs/specs/P1-T6-age-gap.md`)
- **Làm gì:** chấm lại 12 run M1 và 12 run null đã có (không huấn luyện) trên NIH người lớn (mẫu cố định theo seed 0, cân theo tầng tuổi, ≤ 400 bệnh nhân dương) rồi so với NIH nhi bằng AUROC chỉ PA.
- **Luật [ĐK]:** ủng hộ H1 khi đủ (a) ≥ 30 bệnh nhân dương PA mỗi nhóm; (b) Δ ≥ +0,05; (c) cận dưới CI của Δ > 0; (d) null người lớn PA ≤ 0,60; (e) Spearman ≥ +0,6 qua ≥ 4 tầng. Không ủng hộ khi cận trên CI của Δ < +0,03. Còn lại "không kết luận".
- **Chi phí:** chỉ suy luận, vài chục phút trên GPU nhỏ; dữ liệu NIH công khai, không đụng DUA VinDr.
- **Mã:** đã có (`age_gap.py`, `prep_nih_adults.py`, `diag/m1_nih_age.py`, `tests/test_age_gap.py`).
- **Việc còn thiếu trước khi chấm:** nhóm duyệt (người duyệt, ngày), và `best.pt` của run M1/null T1 trên máy chạy.

### 4.2. K1: tiền huấn luyện DRR rồi tinh chỉnh với K nhãn đích (`docs/specs/P1-K1-drr-pretrain-klabels.md`)
- **Làm gì:** khởi tạo từ `best.pt` của M1 (P-K), từ `best.pt` của null (N-K), hoặc từ ImageNet (T-K); tinh chỉnh với K ảnh dương đích + 3K ảnh âm; so cùng K với logistic metadata (B0-K) và logistic [điểm M1 + metadata] (S-K).
- **K:** {10, 20, 40, tất cả}; K = 20 là K chính. Epoch cuối (không chọn theo nhãn đích).
- **Luật [ĐK] ở K = 20:** (a) P-K − T-K ≥ +0,03 ở ≥ 3/4 fold, CI loại 0; (b) P-K − N-K > 0; (c) P-K − B0-K > 0; (d) P-K ≥ S-K (hoặc cận dưới > −0,02). "Vượt đường tắt" đòi thêm P-K > 0,688.
- **Chi phí:** 144 run ngắn (mỗi run ≤ ~630 ảnh, 15 epoch) + CPU. Không cần render DRR mới.
- **Mã:** chưa có (`--init-ckpt`, `--k-pos`, `--neg-ratio`, tổng hợp).
- **Việc còn thiếu:** duyệt của nhóm và TS. Sách; kiểm `patient_id`; xác nhận 12 `best.pt` M1 và null còn trên máy chạy.

### 4.3. M5 / M5c: LMMD (spec `docs/specs/P1-LMMD-m5-v2.md`, khôi phục 12/11 từ thẻ `p1-lmmd-prereg`; sửa đổi 1 ở mục 14: phương án A không chạy, B chỉ bước 1–2)
- **Làm gì:** M5 = M1 + LMMD theo lớp, nhãn giả mềm trên ảnh đích không nhãn (γ = 1, khởi động 10 epoch, 60 epoch không dừng sớm); M5c = γ = 0 (chỉ cho ảnh đích đi qua BN); B1 và B1-M5 là null.
- **Phép so:** A1 = M5 − M1; A2 = M5c − M1; A3 = M5 − M5c (phần LMMD thuần). Luật đọc [ĐK] theo `PROTOCOL.md` mục 4, tính theo fold CT nguồn; ghép fold nguồn × đích kiểu `paired` (5 tổ hợp), 3 seed.
- **Trình tự và cổng dừng [ĐK] (spec mục 3b):** bước 1 M1 + B1 (30 run); cổng: M1 > 0,688 và CI M1 − B1 dương và AUROC B1 ≤ 0,60. Không đạt thì **dừng**, không chạy M5. Bước 2 M5 (15 run); bước 3 M5c + B1-M5 (30 run).
- **Tình trạng cổng:** M1 của T1 là 0,615 < 0,688, nên theo chính spec, cổng bước 1 sẽ không đạt. Chưa quyết dùng M1 của Đạt (hướng B) hay chạy lại M1 (hướng A).
- **Chi phí:** chưa đo (Modal, L4); tối thiểu 30 run nếu dừng ở bước 1, 45 nếu dừng ở bước 2.

## 5. Quan hệ phụ thuộc giữa các nhánh

```
B0 (0,688) ─┬─> cổng M1 > 0,688 ── trượt (T1, M1b) ──> M2, M4, NEG, M5 (theo cổng của chính spec)
T1 ─────────┘
T1 + M1b post hoc ──> M1 + metadata 0,688/0,739 ──> K1 (chế độ "có K nhãn đích")
T1 (best.pt) ───────> T6 (chỉ suy luận), K1 (khởi tạo)
T1 (M1 trên VinDr) ─> R1 (mốc X-quang người lớn thật; cùng T6 giải thích kết quả âm)
T5 ──> đóng nhánh phân vùng (đề xuất)
```

## 6. Kế hoạch đợt chạy cuối (5 ngày, bắt đầu khi nhóm duyệt)

Ưu tiên: T6 > K1 > R1. M5 theo quyết định ở spec mục 14 (đề xuất: không chạy). Đóng, không chạy trong đồ án: M2, M4, NEG (cổng M1 > 0,688 trượt), nhánh phân vùng T5 (theo kết luận T5), M7. Tràn khí, tim to: giữ ở backlog.

| Ngày | Việc | Phụ thuộc |
|---|---|---|
| 1 | Nhóm duyệt T6 (sửa đổi 1), K1 (sửa đổi 1), R1, quyết M5. Xác nhận `best.pt` 12 M1 + 12 null của T1; nếu mất thì chạy lại 24 run ngay (~8 giờ GPU). Tải ảnh NIH người lớn cho T6 và R1. Viết mã K1, probe T6, `train_real_src.py` | Duyệt |
| 2 | T6: chấm người lớn + probe tham chiếu, tổng hợp. K1: kiểm gần trùng (CPU), run thử P-K/T-K, L-K/B0-K/S-K (CPU). R1: chạy 16 run (không cần VinDr khi huấn luyện) | Checkpoint T1 |
| 3 | K1: 180 run ngắn. R1: chấm VinDr và NIH nhi | Mã K1 qua test |
| 4 | Tổng hợp K1, R1; điền mục 7–8 các spec; `DECISIONS.md` | |
| 5 | Dự phòng (chạy lại run lỗi; R-K Rad-DINO nếu còn thời gian). Xoá Volume Modal có VinDr, ghi `ACCESS_REGISTER.md` | |

Quy tắc khi trễ: thí nghiệm nào không xong đủ theo spec thì ghi "không chạy" hoặc "chưa hoàn tất, mô tả", không đọc một phần theo luật quyết định.

Việc cần nhóm quyết không tốn GPU: sửa đổi đã đề xuất của T3 (so M1 với B0 metadata có trọng số tư thế 0,514 thay vì 0,697); nếu duyệt thì phải ghi là sửa đổi sau khi thấy số.

## 7. Ghi nhận trung thực cho báo cáo
- Phân biệt trong báo cáo: kết quả [ĐK] (T1, T3, M1b, T5) và phân tích [sau] (ensemble, M1 + metadata, AdaBN thăm dò, CAM, phân tầng). Các phân tích [sau] là gợi ý, không phải kết luận.
- CI bootstrap theo ảnh không tính dao động giữa run (SD giữa run 0,04–0,06). Mọi kết luận "có hiệu quả" phải đọc kèm Δ theo fold và SD giữa run.
- Manifest VinDr-PCXR chưa có `patient_id` (chia fold theo ảnh): rủi ro rò rỉ giữa fold, ảnh hưởng mọi nhánh dùng nhãn đích hoặc pool đích (B0 cross-fit, K1, M2/M4/M5).
- Nhãn đích do một bác sĩ (VinDr) hoặc do máy rút từ báo cáo (NIH); DRR và mask mới được kiểm mắt bởi thành viên không phải bác sĩ.
- Dữ liệu VinDr-PCXR thuộc PhysioNet restricted; Volume Modal có VinDr phải xoá sau thí nghiệm và ghi ngày vào `ACCESS_REGISTER.md`.
