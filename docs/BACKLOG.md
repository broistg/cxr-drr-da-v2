# Backlog (việc đã hoãn có chủ đích; thêm ngày và lý do)
Bản đồng bộ trong Project: `claude/backlog.md`.

## Nhánh cardiomegaly (hoãn 2026-11-22)
- Lý do hoãn: VinDr-PCXR chỉ có 29 ca dương test (161 huấn luyện); B0 strict 0,652 [0,564, 0,734] (kết quả B0); chưa rõ nguồn mask tim.
- Ý tưởng khi mở lại: nhãn từ CT bằng tỉ lệ tim/lồng ngực (CTR) của DRR (kiểu `label_rule` mới) và baseline CTR trên ảnh thật, ngưỡng theo tuổi (trẻ nhỏ chụp AP, tim to hơn).
- Cần kiểm trước: CT-RATE có nhãn cardiomegaly (chưa kiểm); ReX có mask tim không (chưa kiểm, nhiều khả năng không); TotalSegmentator cho mask tim và lồng ngực; mô hình phân đoạn phổi/tim trên CXR và giấy phép; nhãn VinDr-PCXR là ấn tượng của một bác sĩ, có thể không khớp CTR.

## Nhánh tràn khí (bỏ khỏi Phase 1 ngày 2026-11-22; mở lại nếu có thêm CT nguồn)
- Lý do bỏ: ReX chỉ có 10 CT dương tràn khí có mask; 4 fold chỉ còn 2–3 ca dương mỗi fold (D60).
- Đích đã sẵn nếu có nguồn: NIH nhi 55 bệnh nhân dương (314 ảnh; `docs/data_cards/nih_peds.md`, D62), SIIM-ACR người lớn (2.669 ảnh, lấy từ NIH nên không độc lập); VinDr-PCXR chỉ 4+0 ảnh.
- Nguồn CT ứng viên: EFA-Net (PMC10504271): 60 bệnh nhân, 17.297 lát 512×512 (12.535 lát có tràn khí), mask pixel do 4 bác sĩ vẽ, 1 bác sĩ duyệt; dữ liệu riêng, xin tác giả. **Trạng thái 2026-11-23: chưa có phản hồi.**
- Nếu được cấp, hỏi/kiểm: (1) volume hay lát rời, có spacing XY/Z và thứ tự lát; (2) HU hay giá trị chuẩn hóa; (3) tuổi, giới, tư thế chụp, ống dẫn lưu; (4) giấy phép: dùng nội bộ, công bố số liệu tổng hợp, chia sẻ lại; (5) mask khí trong khoang màng phổi hay cả khí ngoài phổi.
- Cổng đề xuất (chưa duyệt): chỉ mở lại khi tổng CT dương có mask ≥ 60 bệnh nhân (EFA-Net 60 + ReX 10 = 70, khoảng 14 mỗi fold với 5 fold: vẫn dưới ngưỡng 20 của kế hoạch; chỉ là thí nghiệm mô tả).
- Việc cần làm: nhắc tác giả sau 7–10 ngày không phản hồi; song song thử nhãn mức CT từ báo cáo CT-RATE (cần đọc tay; ~109 scan theo lọc từ khoá).

## NIH nhi vào nhánh thích nghi miền a1/a2 (hoãn 2026-11-25)
- Hiện NIH nhi chỉ là tập chấm (M1, null, B0 metadata; D62). Đưa vào a1 (LMMD, pool không nhãn) hoặc a2 (có nhãn đích) bị hoãn.
- **Cổng mở lại:** M1 trên NIH nhi vượt cận trên CI của B0 metadata (tràn dịch 0,697; đông đặc 0,708), thắng null, và tầng PA > 0,5 với ≥ 30 bệnh nhân dương. Nếu không, thích nghi chỉ có nguy cơ học thêm đường tắt tư thế AP.
- Rào cản: (1) pool/huấn luyện và tập chấm phải tách theo bệnh nhân (`nih_peds/folds.yaml`); mỗi fold chỉ 21–29 bệnh nhân dương, dưới ngưỡng 30 của quy tắc đăng ký; (2) cần bộ chuyển NIH sang manifest dạng VinDr (PNG, patient_id, fold) và chia pool/val theo bệnh nhân; (3) báo cáo PA/AP riêng; ảnh NIH có điện cực/dây/ký hiệu bên.
- Hướng nhỏ nhất khi mở lại: a1 chỉ dùng ảnh không nhãn của các fold huấn luyện NIH nhi, chấm ở fold giữ lại. Cần đặc tả đăng ký trước.

## Nhánh phụ của P1-T5 và AnyCXR (hoãn 2026-12-01)
Nguồn: AnyCXR (arXiv 2512.17263v3; phân vùng 54 cấu trúc giải phẫu từ DRR của CT-RATE, nhãn TotalSegmentator; công bố mã, trọng số, tập DRR). Paper không có tổn thương, không có nhi, không có tràn dịch; số đo trên CXR thật dựa trên mask do bác sĩ sửa từ dự đoán của chính mô hình (thiên lệch neo), 40 ảnh. Chưa kiểm giấy phép của mã/trọng số/tập DRR đã công bố.
- **A. Ngẫu nhiên hóa ngoại hình lúc train (không đổi nhãn, không sinh lại cache).** Hiện chỉ có làm mờ và nhiễu (`pixel_adapt.degrade_batch`). Thêm: ánh xạ cửa sổ/mức tuyến tính từng đoạn (paper: p = 0,7, nút x', y' ~ U[-0,2; 0,4]), gamma, tương phản; co giãn độc lập lớp nền và phổi từ R đã lưu theo lớp (giữ nguyên lớp tổn thương; chưa tách được xương và mô mềm vì ReX không có mask xương). Nhãn chỉ phụ thuộc M nên giữ nguyên. **Không dùng lúc đầu:** đảo cực, vật thể ngoại lai, nhiễu HU 3D (paper chưa đo trên tổn thương tương phản thấp). Cổng mở: P1-T5 nhánh chính đã chạy (có S/J cơ sở) hoặc T1 có M1 vượt B0. Thiết kế: bật/tắt, cùng fold và seed, quy tắc Δ ≥ +0,03 như kế hoạch mục 1 điều 4; cần đặc tả riêng.
- **B. Mask phổi từ AnyCXR trên CXR đích** (giới hạn dự đoán/CAM trong phổi; hoặc thêm kênh mask). **Điều kiện bắt buộc trước:** kiểm mắt ~30 ảnh nhi (cả dương; VinDr-PCXR và NIH nhi) vì mô hình chỉ huấn luyện trên CT người lớn và đông đặc/tràn dịch làm mờ viền phổi và vòm hoành. Gợi ý lợi ích (paper, CXR14 người lớn, không CI): AUROC trung bình +2,04 điểm, tràn dịch +2,94, đông đặc +1,41. Cổng: kiểm mắt đạt; sau đó đo pointing game/AUROC có và không giới hạn trong phổi.
- **C. Đầu giải phẫu phụ (TotalSegmentator) cho đa nhiệm.** Cần chạy TotalSegmentator trên ~1.350 CT (đông đặc + tràn dịch); ReX hiện `lung_ids: []` nên chưa có mask phổi. Chỉ cân nhắc khi S/J cơ sở chạy được. Không dùng CAR (lợi ích +0,43 Dice PA, +0,81 LA trên giải phẫu; nhắm nhãn từng phần, còn mask tổn thương của nhóm đầy đủ).
- **D. Định vị tràn dịch (S/J).** VinDr-PCXR chỉ 14+3 hộp: chỉ mô tả (không CI quyết định). Chạy sau T3 và sau khi P1-T5 đông đặc có kết quả; hộp NIH (~880, chưa lọc nhi) là đích mô tả phụ.
- **Không làm:** đổi hình học DRR theo AnyCXR (SDD 1183, 512 px, ≈0,74 mm; nhóm đang SDD 1800, 256 px, delx 1,8, đều là giả định đã ghi ở `configs/drr.yaml`): phải sinh lại toàn bộ cache.

## Việc hoãn sau 2026-12-02 (đề xuất, chưa làm)
- **Tách huấn luyện khỏi chấm VinDr:** `--no-target-eval` cho `train_cls.py` và `eval_vindr.py --all` (như `eval_nih.py --all`), để máy không có ảnh VinDr vẫn huấn luyện được; chỉ có ý nghĩa khi nhóm cho phép chia sẻ cache DRR giữa các máy (D65).
- **Siêu tham số `train_cls.py`:** chưa thử (run N = tất cả chọn epoch 2/60); cần đặc tả riêng trước khi chỉnh.
- **Hỏi tác giả CT-RATE** về chia sẻ DRR phái sinh (`docs/DRR_SHARING.md`); chưa gửi.
- **Đo thời gian một run T5** với `SegDRR` và dung lượng `imgcache` (ước ~2–4 GB).

## Hướng cải thiện M1 sau chẩn đoán 2026-12-04 (đề xuất, chờ nhóm duyệt)
- **Làm được ngay (không GPU hoặc chỉ suy luận):** `diagnose.py m1-history`, `m1-strata`, `scripts/eval_adabn.py` (thăm dò, không phải M4). Mô tả sau khi thấy số, không đổi cổng 0,688.
- **Spec `docs/specs/P1-M1b-source-side-variants.md` (sửa đổi 1, 2026-12-06, trước khi chạy):** 2 biến thể `m1_vis_onepose` (gói chính) và `m1_vis` (ablation), 3 seed ghép với 12 run M1 có sẵn: 24 run + 12 null cho biến thể được chọn (+ tối đa 16 run nếu không kết luận). Luật `m1_vis` đổi 1000 → 500 px sau QC (1000 px chỉ giữ 130/522 CT dương). Bảng quyết định sau M1b chốt trước (mục 5). `m1_w113`, `m1_onepose` riêng: bỏ, có thể làm ablation sau. Việc còn lại: nhóm duyệt; chạy theo mục 6.
- **Chưa mở (cần nhóm/TS. Sách):** cắt vùng phổi + profile `upright` (cần mô hình phân đoạn phổi, dựng lại cache); backbone huấn luyện trên X-quang thật (kiểm dữ liệu huấn luyện không chứa VinDr-PCXR/NIH; đổi câu hỏi nghiên cứu); đổi đích chính sang NIH nhi.
- **M4 (AdaBN):** chờ cổng; các điểm cần sửa spec đã nêu trong review 2026-12-05 (đếm null, M1 mốc ghép cặp, chi phí, tổng hợp, `--no-amp`).
- **P1-M1b sửa đổi 2 (2026-12-06, trước khi chạy; làm rõ, không đổi ngưỡng):** (1) đòi cả Δ chung ≥ +0,03; (2) null ≤ 0 hoặc NIH PA ngược chiều → hàng C, không thêm seed; (3) 8 run M1 seed 3, 4 đã chạy ở T1, lần đọc đầu dùng 12 cặp seed 0–2; (4) `run_suite.py --seeds` để chạy seed 0 trước; (5) `pos_frac` mỗi epoch ghi vào history.

## Việc đề xuất sau M1b (2026-12-09; chưa duyệt)
- **P1-T6 khoảng cách tuổi** (`docs/specs/P1-T6-age-gap.md`): chấm lại M1 N = tất cả trên NIH người lớn và nhi, quy tắc đăng ký sẵn. Cần nhóm duyệt TRƯỚC khi chấm người lớn.
- **M1 + metadata** (`diagnose.py m1-stack`): phân tích sau khi thấy số, M1 có bổ sung thông tin cho B0 không; không đổi cổng 0,688.
- Chưa làm: E15a/M7/M8 cho đông đặc trên VinDr-PCXR; tiền huấn luyện DRR rồi tinh chỉnh K nhãn (cần đặc tả mới).


## Sau khi chốt T5 (2026-12-11; đề xuất, chưa duyệt)
- **Làm ngay, không GPU:** (1) [xong 2026-12-11: J − C = −0,011 [−0,030; +0,008]] (2) [xong 2026-12-11: không đạt điều kiện tiếp tục, đóng pilot mask; còn một thành viên ghi tên xem mắt ≥ 20 cặp]; (3) duyệt P1-T6 (khoảng cách tuổi) rồi chấm NIH người lớn.
- **Cần nhóm/TS. Sách quyết:** có chạy pilot mask `pi2 ≥ 0,05` (8 run GPU) hay đóng nhánh phân vùng; M7/M8 cho đông đặc trên VinDr-PCXR; đặc tả tiền huấn luyện DRR + K nhãn mục tiêu.
- **Không làm:** thêm seed T5, thêm seed M1b, M4/AdaBN, đổi hình học DRR.
- **Spec nháp 2026-12-11, chờ duyệt:** `docs/specs/P1-T6-age-gap.md` (thêm mục 0 tóm tắt để duyệt) và `docs/specs/P1-K1-drr-pretrain-klabels.md` (tiền huấn luyện DRR + K nhãn đích; chưa có mã).
