# Kiểm dữ liệu cho đợt chạy cuối (T6, K1, R1), 2026-12-12

Câu hỏi: dữ liệu đã đủ số lượng, đủ chất lượng và phù hợp để chạy T6, K1, R1 chưa? Trả lời ngắn: **đủ số lượng và chạy được, với bốn giới hạn phải ghi trong báo cáo** (mục 5). Mọi số dưới đây đo trên máy, từ các tệp ghi ở cột "nguồn".

## 1. NIH ChestX-ray14 người lớn (T6 chấm, R1 huấn luyện)

**Số lượng** (`Data_Entry_2017.csv`, 112.120 ảnh; bỏ 16 ảnh tuổi > 100):

| Chỉ số | Số | Cần | Đủ? |
|---|---|---|---|
| Bệnh nhân người lớn có ảnh Consolidation (đã loại 1.600 bn có ảnh < 18 tuổi) | 2.023 (4.345 ảnh) | R1: "mọi bn dương" | đủ, khớp spec |
| Bệnh nhân âm (chỉ No Finding), không tính bn dương | 21.879 | R1: 3 × 2.023 = 6.069 | dư 3,6 lần |
| T6: bn dương mỗi tầng tuổi 18–29 / 30–44 / 45–59 / ≥ 60 (có sẵn) | 255 / 487 / 748 / 574 | 100 / tầng | đủ |
| T6 (mẫu đã lấy): bn dương có ảnh PA mỗi tầng | 50 / 48 / 46 / 46 | ≥ 30 (điều kiện a, e) | đủ |
| NIH nhi: bn dương PA | 48 | ≥ 30 | đủ (sát) |

Mẫu đã tạo và cố định (seed 0): T6 `data/processed/nih_adults/` 2.438 ảnh / 1.596 bn; R1 `data/processed/nih_r1/` 8.092 ảnh (1 ảnh/bn), 4 fold ~506 dương / 1.517 âm. Không chung bệnh nhân với NIH nhi (kiểm: 0); T6 và R1 chung 709 bn (spec R1 cho phép, vì T6 không chấm R1).

**Tải ảnh:** 9.888 ảnh qua `scripts/fetch_nih_hf.py` (bản sao công khai trên Hugging Face, đọc từng ảnh trong zip, không phải tải 42 GB), 0 lỗi, mọi ảnh mở được.

**Chất lượng ảnh** (`qc.md`, `qc_sheet.png` trong mỗi thư mục; đã xem mắt):
- T6: 2.438/2.438 ảnh 1024 × 1024, xám 8 bit (11 ảnh RGBA, đã chuyển xám); không ảnh đồng màu. 35 ảnh bị cờ "nghi đảo màu" theo heuristic, nhưng xem mắt thì **không ảnh nào đảo màu thật**: đó là ảnh AP tại giường, mô mềm dày. Xem mắt phát hiện **1 ảnh chụp nghiêng bị ghi là AP** (`00019709_000.png`, âm) và 1 ảnh xoay lệch. Không loại (mẫu đã cố định); ảnh hưởng không đáng kể.
- R1: 8.092/8.092 ảnh 1024 × 1024 (54 RGBA, đã chuyển xám), 0 thiếu, 0 hỏng, 0 đồng màu. 137 ảnh (1,7 %) bị cờ "nghi đảo màu"; xem mắt các ảnh nặng nhất: **không ảnh nào đảo màu**, phần lớn là bệnh lý thật (một bên phổi trắng toàn bộ: đông đặc/tràn dịch lớn) hoặc AP tại giường; có **1 ảnh chụp nghiêng xoay 90° bị ghi là PA** (`00009584_002.png`, âm). Ảnh nghiêng gán nhầm là lỗi metadata đã biết của NIH; heuristic chỉ bắt một phần, nên trong 8.092 ảnh có thể còn vài ảnh như vậy (chưa đếm được số chính xác). Không loại, ghi như giới hạn.
- 24 ảnh ngẫu nhiên mỗi tập: hiển thị đúng (MONOCHROME2, phổi tối), cùng tiền xử lý với VinDr (cắt phân vị 1–99, đệm vuông, 256 px).

**Chất lượng nhãn và độ phù hợp (quan trọng nhất):**
1. **Nhãn do máy rút từ báo cáo, không phải bác sĩ đọc ảnh.** Trong mẫu R1 chỉ 576/2.023 (28 %) ảnh dương mang riêng nhãn Consolidation; còn lại kèm Effusion, Atelectasis, Infiltration, Mass... Các đánh giá độc lập sau khi NIH công bố đã chỉ ra độ chính xác nhãn của bộ này thấp hơn số tác giả báo. Hệ quả: R1 bị thiệt (giống M1 bị thiệt vì mask ReX); T6 chỉ là bằng chứng gián tiếp. Đã ghi trong spec, không sửa được.
2. **Đường tắt tư thế/bệnh cảnh rất mạnh ở nguồn R1:** ảnh dương AP 52 % so với ảnh âm 16 % (toàn bộ người lớn: 66 % so với 34 %); bn dương có trung vị 8 lần tái khám so với 2 (bệnh nhân nằm viện); xem mắt: ảnh dương thường có chữ "PORTABLE", dây điện tim, ống. Đo 2026-12-12: **logistic chỉ trên [tuổi, tuổi², giới, AP] đã cho AUROC 0,706 trên nguồn R1** (cross-fit 4 fold; chỉ ảnh PA 0,570). Nghĩa là điều kiện đọc "AUROC giữ ra ≥ 0,70" của R1 đạt được mà không cần nhìn tổn thương; một lần chạy thử kỹ thuật (300 ảnh, 1 epoch, CPU) đã cho 0,80 (chỉ PA 0,73). Đã thêm (mô tả, không đổi luật): AUROC giữ ra chỉ PA mỗi epoch và mốc logistic [tuổi, tuổi², giới, AP] trên nguồn trong `summarize_r1.py`.
3. **Bản metadata v2020** của NIH (đối chiếu 2026-12-12): nhãn, tư thế, mã bệnh nhân **giống hệt** bản 2017 đang dùng; chỉ sửa tuổi (27.376 ảnh −1 năm, vài chục ảnh lệch lớn). 13 ảnh trong các mẫu của nhóm (R1 7, T6 3, nhi 3) sẽ đổi phía ngưỡng 18 tuổi theo bản v2020. Không đổi mẫu (đã cố định; NIH nhi đã dùng ở T1/T3); ghi như giới hạn.
4. 27 bn có tuổi chênh > 15 năm giữa các lần chụp (lỗi nhập liệu của NIH); không đáng kể.

**Kết luận NIH người lớn:** đủ số lượng cho cả T6 và R1 (dư), ảnh đạt chuẩn kỹ thuật, nhưng **nhãn nhiễu và có đường tắt tư thế mạnh**. Hai điều này không chặn việc chạy (spec đã tính, và đã có cột mô tả để phát hiện), nhưng hạn chế cách diễn giải: một R1 "tốt" có thể chỉ là R1 học tư thế.

## 2. VinDr-PCXR (đích của K1, R1; T1-rerun)

| Chỉ số | Số |
|---|---|
| Ảnh trong cross-fit | 6.461 (5 fold ~1.292) |
| Đông đặc dương / âm (No finding) | 211 / 6.050 |
| Mỗi fold đích: dương chấm / dương có nhãn ngoài fold | 41–43 / 151–153 |
| K = tất cả trong K1 | ~151–153 dương + 3× âm (spec ghi ~168: 10 % ảnh có nhãn dành cho `val`) |
| MONOCHROME2: dương / tổng | 22 / 74 (30 %), so với MONOCHROME1 189 / 6.187 (3 %) |

- **Kiểm gần trùng (K1 mục 2):** 0/211 ảnh dương có cặp r > 0,98 ở fold khác. **Nhưng** đo độ nhạy: dịch một ảnh 8 px đã làm r còn ~0,87, nên phép kiểm đăng ký chỉ bắt bản sao y hệt. Kiểm bổ sung bằng đặc trưng ImageNet: ảnh dương không giống ảnh fold khác hơn mức nền của ảnh âm; xem mắt 16 cặp giống nhất đều là các trẻ khác nhau. Kết luận: không thấy rò rỉ, nhưng không loại trừ được vì không có `patient_id`.
- ~42 ảnh dương mỗi fold đích: AUROC một ô dao động lớn (SE ~0,045). Luật K1 "≥ 3/5 fold Δ ≥ +0,03" vì vậy khó đạt; đã biết từ trước, không đổi.
- Đường tắt MONOCHROME: đã có B0-K, S-K và bảng tầng MONOCHROME1 trong `summarize_k1.py`.
- PNG đã kiểm hiển thị đúng (MONOCHROME1 đã chuyển; xương trắng).

## 3. NIH nhi (T6, mô tả ở K1/R1)
3.327 ảnh đông đặc dương/âm, 115 bn dương (48 có PA). Cache `x256.npz` (ngày 2026-12-08) khớp đúng danh sách, không bị dựng lại. Chung bệnh viện, máy và cách rút nhãn với nguồn R1, nên số R1 trên NIH nhi chỉ là mô tả (spec R1 mục 6).

## 4. Checkpoint và nguồn DRR
- **Cập nhật 2026-12-13:** nhóm chốt dùng 24 `best.pt` GỐC của T1 (Đạt gửi); không chạy lại. Dòng dưới là tình trạng lúc kiểm (12/12), giữ làm phương án dự phòng.
- **Không còn `best.pt` của T1** trên máy nhóm (chỉ `metrics.json`, `predictions_test.csv`). T6 và K1 cần chúng → chạy lại 24 run đúng cấu hình T1 (`configs/suites/p1_t1_ckpt_rerun.yaml`, ~8 giờ L4) hoặc xin Đạt bản gốc. R1 không cần (so với điểm có sẵn của T1).
- Volume Modal `cxr-drr-data` còn DRR đông đặc + VinDr (đã kiểm `modal volume ls`); thiếu `processed/nih_peds`, `processed/nih_r1` → `volume put` theo runbook.
- Ghi chú về T1 gốc: run `f0_s0` (M1 N = tất cả) chạy 60 epoch không có dừng sớm, 11 run còn lại patience 20. Bản chạy lại dùng patience 20 cho cả 12 (đúng suite T1).

## 5. Việc nhóm cần quyết (trước khi chạy R1; tôi KHÔNG tự đổi luật)
Điều kiện đọc của R1 ("AUROC giữ ra ≥ 0,70") gần như không phân biệt được R1 học tổn thương hay học tư thế, vì metadata một mình đã 0,706. Đề xuất (sửa đổi, phải ghi là trước khi chạy): thêm điều kiện "AUROC giữ ra **chỉ PA** của R1 ≥ 0,70" hoặc "AUROC giữ ra của R1 vượt mốc metadata 0,706". Nếu nhóm không sửa, giữ luật cũ và báo hai số mô tả này cạnh kết luận (`summarize_r1.py` đã in sẵn).

## 6. Bốn giới hạn phải ghi trong báo cáo
1. Nhãn NIH nhiễu (rút từ báo cáo; 72 % ảnh dương kèm nhãn khác) → R1 và T6 là bằng chứng gián tiếp.
2. Đường tắt tư thế/thiết bị ở NIH người lớn (dương AP 52 % so với âm 16 %) → đọc AUROC nguồn của R1 cạnh AUROC chỉ PA và mốc metadata.
3. VinDr không có `patient_id`; kiểm gần trùng đăng ký chỉ bắt bản sao y hệt.
4. K1 dùng checkpoint chạy lại (nếu không có bản gốc), nên M1 của K1/T6 là các run khác với 12 run báo trong T1; báo AUROC VinDr của bản chạy lại để đối chiếu.
