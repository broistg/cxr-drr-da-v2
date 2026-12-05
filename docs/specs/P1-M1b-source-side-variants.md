# Đặc tả thí nghiệm: P1-M1b (biến thể phía nguồn của M1, đông đặc)

Ngày viết: 2026-12-05 (sửa 2026-12-05 sau kết quả chẩn đoán mục 0)  Người viết: đề xuất (nháp, dựa trên chẩn đoán của Vinh 2026-12-04, doc Project "Chẩn đoán M1")  Người duyệt: ___ (chưa)  Trạng thái: **nháp**
(Viết và duyệt **trước khi chạy**. Sửa sau khi có số phải ghi riêng, có ngày. Quy tắc chung: `docs/PROTOCOL.md`, `docs/PLAN_PHASE1.md`.)

## 0. Vị trí của spec này và bước chẩn đoán (đã có mã, không cần duyệt)
M1 (T1, N = tất cả) cho AUROC 0,615 trên VinDr-PCXR, dưới cận trên B0 0,688, nên các nhánh DA (M4, ...) đang bị cổng chặn. **Cổng của T1 và T3 KHÔNG đổi.** Spec này chỉ thêm các biến thể M1 mới, đăng ký trước, so ghép cặp với M1 gốc; M1 gốc và kết quả T1 giữ nguyên.

Chẩn đoán mô tả, làm SAU KHI thấy số (nhãn "sau khi thấy số", không dùng để chọn checkpoint hay đổi ngưỡng):
- `python scripts/diagnose.py m1-history --out-root outputs/p1_t1 --out outputs/p1_t1/_diag_m1_history.md`: epoch chọn và `target_val_auroc` theo epoch (target_val nằm trong tập chấm, rất nhiễu).
- `python scripts/diagnose.py m1-strata --out-root outputs/p1_t1 --out outputs/p1_t1/_diag_m1_strata.md` (thêm `--image-stats` để có B0 đầy đủ theo tầng): M1 và B0 metadata theo tầng MONOCHROME1 và tuổi, trên cùng ảnh (cần dữ liệu VinDr, máy đã ký DUA).
- `python scripts/eval_adabn.py --sign consolidation --all --out-root outputs/p1_t1 --out-dir outputs/p1_t1_adabn_diag`: AdaBN thăm dò trên 12 `best.pt`. Không phải kết luận M4 (cổng chưa mở, chưa có null AdaBN).

**Kết quả chẩn đoán (chạy 2026-12-05, mô tả, sau khi thấy số; không đổi quy tắc nào dưới đây):**
- **B0 đầy đủ (7 yếu tố, `--image-stats`):** toàn tập 0,647 (metadata 0,643); MONOCHROME1 0,612; nhóm tuổi biết tuổi 0,589–0,629; tuổi không rõ 0,749 (19 dương). M1 từng run 0,615 dưới điểm B0 0,647 nhưng điểm trung bình 12 run 0,661 cao hơn; cổng 0,688 là cận trên CI của B0, bảo thủ hơn điểm B0.
- **Theo tầng (12 run M1 N = tất cả):** M1 mỗi run 0,615 ± 0,059 (điểm trung bình 12 run: 0,661). Trong từng nhóm tuổi biết tuổi M1 đạt 0,62–0,64 (metadata 0,56–0,62); MONOCHROME1 0,622 (metadata 0,606). Hai tầng nhỏ có metadata cao hơn M1: tuổi không rõ (19 dương: 0,785 so với 0,568) và không MONOCHROME1 (22 dương: 0,690 so với 0,644). M1 tinh chỉnh vì thế **không** chỉ đo "giống người lớn"; probe đóng băng là cận dưới.
- **Lịch sử epoch:** epoch chọn trung bình 2,8; tương quan source~target 0,18; 4/12 run có epoch `target_val` > 0,688 nhưng `target_val` rất nhiễu, chưa đủ để nói lỗi ở chọn checkpoint.
- **AdaBN thăm dò trên 12 `best.pt`:** M1 0,616, AdaBN 0,659, Δ +0,044 (CI theo ảnh [+0,026; +0,063]; mức run +0,044 ± 0,016, 10/12 dương; theo fold nguồn +0,007, +0,047, +0,019, +0,102). Lợi chủ yếu ở các run kém (khoảng giữa run thu hẹp 0,478–0,696 → 0,595–0,714), AdaBN trung bình gần bằng ensemble 12 run (0,661): giống giảm phương sai hơn là sửa miền. Không phải kết luận M4 (cổng chưa mở, chưa có null).
- **Hệ quả cho spec này:** SD giữa run (0,059) lớn gấp đôi ngưỡng Δ (+0,03), nên dùng 5 seed ngay từ đầu (mục 2, 3); báo cáo theo tầng MONOCHROME1/tuổi là bắt buộc (mục 4, 5).

## 1. Câu hỏi
Khoảng cách giữa M1 và B0 đến từ (a) nhãn nguồn yếu (tổn thương gần như không nhìn thấy trong nhiều DRR dương), (b) học thuộc từng CT (20 tư thế gần giống nhau mỗi CT, epoch chọn trung bình 2,8), (c) khoảng cách miền người lớn → nhũ nhi? Các biến thể nhắm vào (a) và (b) có nâng M1 không?
- **H1 (mỗi biến thể):** AUROC của biến thể vượt M1 gốc ít nhất `+0,03` ở `≥ 3/4` fold nguồn, CI ghép cặp không chứa `0` (đã hiệu chỉnh số biến thể, mục 5), và `biến thể − null của chính biến thể > 0`.
- **H0:** không đạt các điều kiện trên.

## 2. Dữ liệu
Như T1 (`docs/specs/P1-T1-consolidation-ncurve.md` mục 2): nguồn CT-RATE + ReX nhánh Rm, 4 fold nguồn theo bệnh nhân, **N = tất cả**, seed `{0, 1, 2, 3, 4}` (**5 seed**, vì SD giữa run 0,059; cùng fold và seed với M1 `nall` của T1 để ghép cặp; T1 mới có seed 0–2, bổ sung seed 3, 4 bằng `configs/suites/p1_t1_nall_seeds34.yaml`, 8 run, trước khi chạy biến thể). Đích quyết định: VinDr-PCXR tập gộp cross-fit (`train_cls.py --target-fold all`; biến thể không dùng ảnh hay nhãn đích). Đích xác nhận: NIH nhi (hướng, PA ≥ 30 bệnh nhân dương, như T1). **NIH nhi chưa được dùng để thiết kế biến thể nào, nên là đích kiểm độc lập duy nhất còn lại**: biến thể chỉ được gọi là "cải thiện thật" khi hướng trên NIH PA cùng chiều (mục 5).

## 3. Biến thể (đăng ký trước, mỗi biến thể 4 fold × 5 seed = 20 run)
| Tên | Thay đổi so với M1 gốc | Nhắm vào | Mã |
|---|---|---|---|
| `m1_w113` | trọng số mask `(1, 1, 3)` (đã đăng ký là ablation ở `configs/signs/consolidation.yaml`, `ablation_weights`; khoá này chỉ là ghi chú, mã không đọc) | nhãn nguồn | `configs/signs/consolidation_w113.yaml` (kind weighted; ảnh âm dùng cùng bộ trọng số); DRR chiếu dùng lại, chỉ dựng lại ảnh |
| `m1_vis` | `configs/signs/consolidation_vis.yaml`: giữ DRR dương chỉ khi tổn thương nhìn thấy: `min_mask_px = 1000` và `T2 = 0,03` (pi2 = phần chiều dài tia qua tổn thương; **xấp xỉ** của "tương phản > 3% tích phân tia" trong chẩn đoán, chưa phải cùng một đại lượng). **Trước khi chạy:** Vinh xác nhận ánh xạ T2 và số tư thế dương còn lại theo fold (`scripts/qc_drr_rex.py check`); chốt số rồi KHÔNG chỉnh sau khi thấy AUROC; phần còn lại như `consolidation` | nhãn nguồn | có (yaml); cache chiếu M/R có sẵn nên chỉ dựng lại ảnh |
| `m1_onepose` | `--poses-per-case 1`: mỗi epoch lấy MỘT tư thế ngẫu nhiên cho MỖI CT (mỗi CT chỉ có một loại: dương hoặc âm) thay vì mọi tư thế; `--aug strong` (`Net.augment_strong`, tham số cố định `STRONG_AUG` trong `cls_net.py`: co giãn khác nhau theo rộng/cao 0,85–1,15 và 0,9–1,1, gamma 0,7–1,5, mờ σ 0,3–1,5 (p 0,5) hoặc làm nét (p 0,25), tương phản ±35%, sáng ±0,15, nhiễu ≤ 0,03); một epoch ≈ 1/20 epoch cũ nên `--epochs 400 --patience 60` (epoch chọn cũ trung bình 2,8 ≈ 56 epoch mới; chọn checkpoint vẫn theo `source_val`) | học thuộc CT, miền | có (`pose_sampling.py`, `cls_train.fit`, `cls_net.augment_strong`) |
| `m1_vis_onepose` | `m1_vis` + `m1_onepose` | cả hai | như trên |

Cắt vùng phổi + profile `upright` (chẩn đoán, việc 2), backbone huấn luyện trên X-quang thật (việc 5) và đổi đích sang NIH (việc 7) **không nằm trong spec này**: việc 5 và 7 đổi câu hỏi nghiên cứu, cần nhóm và TS. Sách quyết định; việc 2 cần mô hình phân đoạn phổi và dựng lại cache, mở spec riêng nếu ba biến thể trên cho thấy hướng.
- **Null:** `--shuffle-labels` cùng khung, ≥ 12 run (4 fold × 3 seed, đủ theo PROTOCOL, dùng seed 0–2) cho **mỗi biến thể đạt Δ ≥ +0,03 ở ≥ 3/4 fold**; null chạy sau khi biết biến thể nào đạt (không cần chạy cho biến thể không đạt).
- **Mốc so sánh:** M1 gốc `nall` của T1: 12 run đã có (seed 0–2) + 8 run bổ sung (seed 3, 4), ghép cặp theo fold và seed.
- Tổng: 8 run M1 bổ sung + 4 biến thể × 20 = 80 run thật + tối đa 48 run null (12 mỗi biến thể đạt Δ). Chi phí ước (thô, 54 s/epoch N = tất cả, dừng sớm `--patience 20`): vài giờ GPU mỗi biến thể; đo lại khi chạy.
- **Số biến thể đã thử phải ghi trong báo cáo** (4), kể cả biến thể không đạt.

## 4. Chỉ số
- **Chính:** AUROC gộp ngoài fold trên VinDr-PCXR (cross-fit, trung bình theo run). **Phụ:** AP, độ nhạy tại độ đặc hiệu 90%, AUROC NIH nhi (gộp có trọng số tư thế, PA, AP), AUROC tầng MONOCHROME1 và nhóm tuổi (mô tả).
- Thống kê: CI bootstrap theo ảnh; Δ ghép cặp theo ảnh, fold và seed với M1 gốc; "thật − null" cùng fold; SD giữa run; thống kê mức run (mô tả).

## 5. Cách đọc kết quả (đăng ký trước)
- **"Cải thiện"** khi thỏa đồng thời: (1) `Δ = AUROC(biến thể) − AUROC(M1) ≥ +0,03` ở `≥ 3/4` fold nguồn; (2) CI ghép cặp theo ảnh của `Δ` không chứa `0`, **dùng mức 98,75% (Bonferroni cho 4 biến thể)**; (3) `biến thể − null > 0` cùng fold; (4) AUROC NIH nhi tầng PA của biến thể cao hơn M1 (cùng chiều, chỉ khi PA ≥ 30 bệnh nhân dương; nếu không ghi "không kết luận trên NIH" và biến thể chỉ được coi là có tín hiệu trên VinDr, chưa xác nhận).
- **Cổng DA (M4 và các nhánh khác)** vẫn là điều kiện cũ của T1: AUROC(M1 hoặc biến thể được chọn) vượt cận trên CI của B0 cross-fit `0,688` và thắng null. Một biến thể "cải thiện" mà AUROC vẫn `≤ 0,688` thì **không** mở cổng; ghi rõ và để nhóm quyết định.
- **Biến thể là ensemble hoặc AdaBN (nếu nhóm muốn thêm):** phải đăng ký trước cách tính (số run gộp, nguồn của pool AdaBN) và so với M1 một run đơn **và** với ensemble cùng số run của M1; không so ensemble với M1 đơn rồi gọi là cải thiện phương pháp. Kết quả thăm dò ở mục 0 không đủ để đưa vào.
- **"Không cải thiện"** khi `Δ < +0,03` và CI chứa 0 (hoặc `Δ ≤ 0`). **"Không kết luận"** khi `Δ ≥ +0,03` nhưng CI chứa 0 hoặc chỉ đạt 2/4 fold: tăng seed 5 → 8 trước khi đọc lại; không đổi ngưỡng sau khi thấy số.
- **Điều kiện dừng:** (a) null của biến thể cho AUROC `> 0,60`; (b) QC mắt DRR thấy lỗi hình học sau khi lọc nhãn (ví dụ `m1_vis` giữ lại phần lớn ca có mask sọc); (c) thiếu cache hoặc đĩa.
- Chuỗi chẩn đoán ở mục 0 **không** đổi quy tắc trên. **Báo cáo theo tầng là bắt buộc cho mọi biến thể** (MONOCHROME1, bốn nhóm tuổi, tuổi không rõ; cùng bảng `m1-strata`, kèm `--image-stats`), chỉ để mô tả.

## 6. Rủi ro và kiểm soát
- **Thiết kế dựa trên số của đích đánh giá:** các biến thể được chọn sau khi thấy M1 trên VinDr; mỗi biến thể là một vòng chỉnh theo đích, nên AUROC VinDr của biến thể tốt nhất có thể lạc quan. Kiểm soát: số biến thể cố định và công bố, hiệu chỉnh Bonferroni, NIH nhi làm đích độc lập (điều kiện 4), không thêm biến thể sau khi thấy số của spec này.
- **Lọc nhãn nguồn (`m1_vis`)** đổi phân bố nguồn (loại ca tổn thương khó thấy) và thu nhỏ số CT dương hiệu dụng; báo cáo số tư thế dương còn lại theo fold. Ngưỡng lọc dựa trên độ nhìn thấy trong DRR (chỉ nguồn), không dùng ảnh hay nhãn đích.
- **Mask sọc (23% tư thế dương theo chẩn đoán):** với phân loại, lọc bỏ không đổi kết quả theo chẩn đoán; vẫn ảnh hưởng T5 (định vị), xử lý riêng ở T5.
- **Khoảng cách tuổi** có thể là giới hạn gốc của nguồn CT-RATE: các biến thể chỉ thu hẹp, không xoá.
- **Đích VinDr:** fold theo ảnh (chưa có `patient_id`), CI có thể hẹp hơn thực tế; MONOCHROME2 (74 ảnh, 22 dương) là đường tắt thiết bị mà M1 không thể dùng.
- **Mã (đã có, chưa chạy thật):** `configs/signs/consolidation_{w113,vis}.yaml`, `--poses-per-case`/`--aug` trong `train_cls.py`, suite `configs/suites/p1_m1b_consolidation.yaml` (80 run; null sinh sau bằng suite riêng), `scripts/summarize_p1_m1b.py` (Δ ghép cặp với `nall` của T1, CI Bonferroni, NIH qua `eval_nih.py --sign <dấu hiệu>`), `diagnose.py m1-history|m1-strata --variant <tên>`. Chưa thử trên dữ liệu thật; `m1_onepose` cần chạy thử 1 run ngắn đo thời gian/epoch trước (epoch ngắn nhưng vẫn chấm `source_val` và `target_val` mỗi epoch).
- **Chi phí `m1_onepose`:** mỗi epoch ≈ vài giây huấn luyện + chấm `source_val` (nhiều ảnh nhất) mỗi epoch: thời gian có thể bị chấm điểm chi phối; chia `--shard` ước theo N tất cả nên có thể lệch.

## 7. Kết quả (điền sau khi chạy)
Suite/REPORT: ___  Số run: ___  Ngày chạy: ___

## 8. Kết luận và quyết định
Theo mục 5; liên kết mục `D-xx` trong `docs/DECISIONS.md`.
