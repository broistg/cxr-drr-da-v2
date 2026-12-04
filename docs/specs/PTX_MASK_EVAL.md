# Mask giả tràn khí 3D: tiêu chí đánh giá (viết trước khi chạy đối chứng)

Ngày: 2026-11-29; kết quả ghi 2026-12-01 (mục "Kết quả"). Trạng thái: đã chạy, người dùng chấp nhận kèm điều kiện xem tay (D66); phương pháp ĐÓNG BĂNG (`configs/masks/pneumothorax.yaml` hiện tại: lồng sườn kéo dài xuống góc sườn hoành, trừ cơ quan TotalSegmentator ở nguồn `hu`). Không chỉnh ngưỡng thuật toán ở giai đoạn này.

## Vì sao không dùng Dice so với ReX 2g làm tiêu chí

- ReX 2g không phải đáp án 3D đầy đủ: ở ít nhất một ca, khí đen quanh phổi xẹp nằm ngoài mask ReX (nhận định qua ảnh, cần người đọc phim xác nhận). Dice/PPV phạt cả phần có thể đúng.
- Kế hoạch tải có 10 ca ReX 2g (xem "Số ca ReX 2g" bên dưới); 3 ca đã dùng để tìm lỗi và sửa thuật toán (danh sách trong `work_dir/dev_cases.txt`, ngoài git). Không đủ để vừa chỉnh vừa kiểm.
- Giới hạn chính là ngưỡng HU: 3–75% voxel ReX có HU < −950 tuỳ ca. Tràn khí nhỏ (< ~12 mL) hoặc dải mỏng sát thành không bắt được bằng phương pháp này.

## Tiêu chí (`configs/masks/pneumothorax_eval.yaml`)

| Đại lượng | Định nghĩa | Ngưỡng |
|---|---|---|
| Phát hiện (ca ReX 2g độc lập) | mask trùng ReX ≥ `detect_min_tp_ml` (1 mL) | tỉ lệ ≥ `min_detect_frac` (50%) |
| Dương giả (ca đối chứng) | mask ≥ `control_fp_ml` (1 mL) | tỉ lệ ≤ `max_control_fp_frac` (20%) |
| Kết luận | "dùng được" khi đạt CẢ HAI | |

Ca dùng để sửa thuật toán được báo riêng, không tính vào kết luận. Còn ca nào chưa xong hoặc lỗi (đối chứng đã chọn, ca ReX 2g trong kế hoạch tải) thì `summarize_ptx_masks.py` ghi "CHƯA ĐỦ DỮ LIỆU" (sửa 2026-12-01, sau khi đã chạy đủ ca; không đổi kết quả).

Lưu ý minh bạch: ngưỡng phát hiện 50% được đặt SAU khi đã thấy kết quả phát hiện trên ca dương (4/7 ca độc lập). Ngưỡng dương giả 20% được đặt TRƯỚC khi chạy đối chứng. Đổi ngưỡng thì ghi lý do và ngày vào đây.

## Ca đối chứng (`scripts/select_ptx_controls.py`)

- CT ReX không có finding 2g, báo cáo có câu phủ định tràn khí rõ ràng (`negatives.NEG_CONFIRMED`); khác bệnh nhân với mọi ca trong kế hoạch tải; mỗi bệnh nhân một CT; xáo trộn có hạt giống (`controls_seed`).
- Hai nhóm: `hard` = báo cáo khẳng định khí thũng/bóng khí/bleb; `plain` = còn lại. Có bệnh khác là CỐ Ý (ca khó), không lọc.
- Chỉ dùng để ĐO dương giả. Không phải nhãn âm huấn luyện (nhãn âm cho huấn luyện theo D60/D61). Dương giả đo trên báo cáo phủ định là cận trên: báo cáo có thể bỏ sót tràn khí nhỏ.
- Số ca có sẵn ít: 32 ca phủ định rõ trong ReX (train/valid CT-RATE), sau khi bỏ bệnh nhân trùng còn khoảng 24 `plain` và 8 `hard`, nên nhóm `hard` có tối đa 8 ca.

## Dùng mask như thế nào khi "dùng được"

- Ca có mask rỗng hoặc < 1 mL: KHÔNG dùng làm mẫu dương cho DRR, KHÔNG gán âm (không suy diễn nhãn âm).
- Ghi rõ giới hạn trong data card: không phủ tràn khí nhỏ hoặc dải mỏng; mask có thể rộng hơn ReX ở vùng khí đen thật.

## Lệnh

Terminal mới cần đặt `DRR_DATA_ROOT` và, nếu token Hugging Face không ở chỗ mặc định, `HF_HOME`.

```powershell
python scripts/select_ptx_controls.py --dry-run
python scripts/select_ptx_controls.py
python scripts/make_ptx_masks.py --extra-plan $env:DRR_DATA_ROOT\ptx_masks\controls\control_plan.json --png
python scripts/summarize_ptx_masks.py
```
Đầu ra có tên volume nằm dưới `work_dir` (ngoài git): `controls/`, `out/`, `diag/`, `summary/ptx_eval.md`.

## Chỗ mã khác công thức đã chọn

- Thêm bước "khí trong lồng ngực": chỉ giữ khối khí nối với phổi, đủ lớn và lên tới phần trên lồng ngực. Bước này loại khí dạ dày/ruột, nhưng cũng làm mất túi khí đáy tách rời (1 ca ReX bị bỏ sót vì vậy).
- Bước mọc lại cuối (`regrow`) KHÔNG trừ phổi: mask có thể lấn tối đa `grow_mm` (3 mm) vào voxel HU < `grow_hu` (-900) đã xếp là phổi. Chưa đo mức ảnh hưởng.
- Còn hai giá trị viết trong mã: số điểm xương tối thiểu mỗi lát (10, `pneumothorax.py`) và từ khoá nhóm `hard` (`controls.py`). Chuyển giá trị đầu vào config sẽ đổi mã cấu hình, để dành cho phiên bản phương pháp sau.

## Số ca ReX 2g

ReX (revision khoá trong `configs/rex_sources.json`) có 15 ca train và 1 ca test mang mã 2g. `plan_rex_masks.py` đưa 10 ca train vào kế hoạch tải; 5 ca còn lại bị giữ để xem tay vì mô tả không khớp từ khoá: 3 mô tả bóng khí/bleb, 1 mô tả "crazy paving", 1 mô tả hydropneumothorax (có tràn khí; từ khoá không khớp từ ghép). Ca test không công bố mask.

## Kết quả (chạy 2026-12-01, cấu hình `1a9c92cc119d`, nguồn `hu`)

28 ca (10 ReX 2g + 18 đối chứng), 0 lỗi.

| Tiêu chí | Kết quả | Ngưỡng | Wilson 95% |
|---|---|---|---|
| Phát hiện, ca ReX độc lập | 4/7 (0,57) | >= 0,50 | 0,25 đến 0,84 |
| Dương giả, đối chứng | 0/18 (plain 0/10, hard 0/8) | <= 0,20 | 0 đến 0,18 |

Kết luận theo tiêu chí: **DÙNG ĐƯỢC**. Ca dùng để sửa thuật toán (không tính): phát hiện 2/3.

Kiểm đối chứng không phải kết quả rỗng: mọi ca đối chứng dựng được lồng sườn (5,9 đến 11,6 L) và khí lồng ngực (1,7 đến 6,8 L), trừ đủ 6 cơ quan; ứng viên lớn nhất 2,6 mL, không thành phần nào qua bộ lọc.

Giới hạn:
- Phát hiện chỉ cần trùng 1 mL. Ở 4 ca phát hiện được, mask phủ khoảng 34 đến 80% thể tích ReX. Bớt một ca phát hiện (3/7) là không đạt; ngưỡng 50% đặt sau khi thấy 4/7.
- 1 ca độc lập có mask lớn hơn 2 lần ReX (PPV 0,36); 1 ca dùng để sửa thuật toán PPV 0,20. Chưa phân định được ReX vẽ thiếu hay mask vẽ thừa.
- 1 ca ReX dương có mask 3,2 mL KHÔNG trùng ReX: ngưỡng 1 mL không chặn được mask sai kiểu này.
- Đối chứng là CT không tràn khí theo báo cáo, không đo được lỗi vẽ thừa trên ca có tràn khí.

## Thiếu kênh tham chiếu ở 1 ca (phát hiện sau khi chạy)

Một ca độc lập có HAI finding 2g (tràn khí phải; tràn khí-dịch trái mới) nhưng kế hoạch tải chỉ nhận kênh phải, vì từ khoá trong `plan_rex_masks.py` không khớp từ ghép "hydropneumothorax". So lại mask đã lưu với cả hai kênh: ReX 94,1 mL (thay vì 62,4), Dice 0,55 (thay vì 0,73), độ nhạy 0,39 (thay vì 0,59), PPV 0,93; kênh trái (31,6 mL) không trùng voxel nào. Tỉ lệ phát hiện 4/7 và dương giả đối chứng không đổi. Bảng kết quả ở trên giữ số theo kế hoạch gốc. Chưa sửa `plan_rex_masks.py`.

## Ca chạy thêm, báo tách (không tính vào kết luận)

2026-12-01: chạy riêng ca ReX train mô tả hydropneumothorax (ngoài kế hoạch tải gốc), cùng cấu hình, `work_dir` riêng `ptx_masks_extra`. Ca này cùng bệnh nhân với một ca trong tập đánh giá nên không phải số đo độc lập, và được chọn sau khi đã thấy kết quả.

- ReX 207,9 mL; mask dự đoán 0 mL.
- 0% voxel ReX có HU < -950, 4,8% nằm trong khí lồng ngực. Báo cáo ghi tràn khí-dịch phải giảm nhẹ kèm xẹp thuỳ giữa và dưới phổi phải còn tồn tại.
- Nguyên nhân: mask 2g của ca này nằm trọn trong mask xẹp phổi (2b) của cùng ca (271.019/271.019 voxel, Dice 0,998), nên nó không biểu diễn khí màng phổi (nhiều khả năng lỗi chú giải). Không dùng làm tham chiếu. Đã kiểm 10 ca trong kế hoạch tải: không mask 2g nào trùng kênh loại khác (>= 1%).
- Chưa biết CT này còn khí màng phổi ở chỗ khác hay không (mask dự đoán rỗng).

## Xem tay (điều kiện sử dụng)

- 2026-12-01: người dùng xem 6 ảnh có viền dự đoán (viền đỏ) và nhận xét: vùng đỏ nằm trên vùng khí đen tuyền, có thể đúng, nhưng phủ chưa đủ. Chưa ghi quyết định giữ/loại theo từng ca; 1 ca có mask >= 1 mL không hiện trên hai lát nên chưa xem. Chưa có xác nhận của người đọc phim chuyên môn.
- Quy tắc từ nay: mask >= 1 mL chỉ được dùng làm mẫu dương cho DRR sau khi xem tay và ghi giữ/loại cho từng ca (danh sách ngoài git). Chưa có mã thực thi quy tắc này.
