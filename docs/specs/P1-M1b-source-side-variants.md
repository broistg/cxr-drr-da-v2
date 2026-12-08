# Đặc tả thí nghiệm: P1-M1b (biến thể phía nguồn của M1, đông đặc)

Ngày viết: 2026-12-05 (sửa 2026-12-05 sau kết quả chẩn đoán mục 0; **sửa đổi 1 và 2 ngày 2026-12-06, trước khi chạy run nào**)  Người viết: đề xuất (dựa trên chẩn đoán của Vinh 2026-12-04, doc Project "Chẩn đoán M1")  Người duyệt: Công Vinh (2026-12-08)  Trạng thái: **đã duyệt, sửa đổi 3**  Người chạy: Công Vinh (Modal)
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
- **Cập nhật với 20 run M1 `nall` (2026-12-05, seed 3, 4 đã chạy ở T1):** M1 mỗi run 0,602 ± 0,063, ensemble 0,657; B0 đầy đủ như trên; theo tầng M1 vẫn ngang hoặc nhỉnh hơn B0 đầy đủ ở MONOCHROME1 (0,612 so với 0,612) và ở 3/4 nhóm tuổi biết tuổi (nhóm dưới 6 tháng 0,632 so với 0,629), thấp hơn ở tuổi không rõ (0,531 so với 0,749). AdaBN thăm dò 20 run: M1 0,603 → 0,655, Δ +0,052 (CI [+0,035; +0,069]), 17/20 dương, theo fold nguồn +0,003, +0,053, +0,031, +0,122; vẫn ≤ 0,688 và chưa có null. Không đổi quy tắc nào.
- **Hệ quả cho spec này:** SD giữa run (0,059) lớn gấp đôi ngưỡng Δ (+0,03), bản nháp dùng 5 seed (sửa đổi 1: 3 seed ghép với 12 run M1 có sẵn, thêm seed 3, 4 một lần khi không kết luận); báo cáo theo tầng MONOCHROME1/tuổi là bắt buộc (mục 4, 5).

## Sửa đổi 1 (2026-12-06, TRƯỚC khi chạy; lý do: thời gian còn ít, và QC cho thấy luật `m1_vis` bản nháp bỏ 75% CT dương)
Không run nào của spec này đã chạy. **Ngoại lệ, ghi để minh bạch:** một run kiểm mã (smoke) `m1_vis_onepose` fold 0 seed 0, **2 epoch trên CPU**, thư mục tạm (không nằm trong `outputs/p1_m1b`, không tính vào kết quả) đã in AUROC VinDr 0,613. Số này không được dùng cho quyết định nào; sau khi thấy nó chỉ sửa câu chữ mô tả (tỉ lệ epoch, chi phí), không đổi ngưỡng, biến thể hay tham số. Thay đổi so với bản nháp 2026-12-05:
1. **Từ 4 biến thể còn 2:** `m1_vis_onepose` (gói chính, gom mọi thay đổi phía nguồn có bằng chứng từ chẩn đoán) và `m1_vis` (ablation: chỉ lọc nhãn). Bỏ `m1_w113`: hiệu ứng đo được nhỏ (mẫu 60 CT dương, 295 tư thế, cùng tư thế: chênh độ xám vùng tổn thương so với phổi quanh nó, trung vị −2,8 → +1,1 trên 255; tư thế có ≥ 500 px tương phản > 3%: 46% → 57%, vì công thức DRR chia cho trọng số trung bình dọc tia), lại dạy mô hình một kiểu tổn thương đậm hơn thật, không có trên X-quang thật; ưu điểm duy nhất là giữ đủ 522 CT dương. Còn là ablation đã đăng ký, có thể chạy sau nếu còn thời gian và `m1_onepose` riêng (hiệu ứng của onepose chỉ ước gián tiếp = gói − `m1_vis`, mô tả). Bonferroni cho 2 biến thể (CI 97,5%).
2. **3 seed thay vì 5:** ghép cặp với 12 run M1 `nall` đã có (seed 0–2), không cần chạy thêm M1. Seed 3, 4 chỉ thêm **một lần** cho biến thể "không kết luận" (mục 5).
3. **Luật `m1_vis`: `min_mask_px` 1000 → 500** (T2 giữ 0,03). `qc_drr_rex.py check` với 1000 px: chỉ 130/522 CT dương còn tư thế qua luật (29–41 CT mỗi fold). Thống kê trên mẫu 120 CT dương (chỉ dữ liệu nguồn, không dùng ảnh/nhãn đích): pi2 > 0,03 gần trùng "tương phản R2/tổng R > 3%" của chẩn đoán (≥ 1000 px: 22,5% so với 24,8% tư thế; ≥ 500 px: 42,5% so với 43,0%), nên cách xấp xỉ không phải vấn đề, ngưỡng 1000 px mới là; độ nhìn thấy gần như là thuộc tính của CT (trung vị tỉ lệ tư thế qua theo CT là 0 hoặc 1). 500 px (~22 × 22 px trên ảnh 256) giữ 237/522 CT dương (45%; 51–69 mỗi fold). Số theo fold: mục 2.
4. **Null chỉ cho MỘT biến thể** (biến thể được chọn, mục 5), 12 run.
5. **Hành động sau kết quả chốt trước** (mục 5, "Quyết định sau M1b"), kể cả khi biến thể "cải thiện" mà vẫn ≤ 0,688.
6. **Mã:** mảng ảnh source_val ghép một lần rồi giữ lại (trước đây ghép lại mỗi epoch; với `SegDRR` mặc định ảnh đã dựng sẵn nên lợi nhỏ, lợi lớn chỉ khi `--no-img-cache`; kết quả không đổi); `eval_nih.py` nhận `--sign consolidation_vis` (trước đây không nhận, điều kiện 4 không chạy được); `m1b_verdict` sửa ca `0 < Δ < 0,03` với CI > 0 (trước đây đòi thêm seed, nay "không cải thiện"); bảng tổng hợp thêm AUROC ensemble (mô tả).
7. **Tổng chi phí:** 24 run + 12 null (+ 8 run M1 và 8 run cho mỗi biến thể không kết luận, tối đa 24), thay vì 8 + 80 + tối đa 48.


## Sửa đổi 2 (2026-12-06, TRƯỚC khi chạy run nào; làm rõ quy tắc, KHÔNG đổi ngưỡng, biến thể hay tham số)
Sau khi đọc lại sửa đổi 1, làm rõ các chỗ để trống trong quy tắc (mọi điểm dưới đây chỉ định nghĩa cách đọc, không đổi mức nào):
1. **Điều kiện (1) đòi cả Δ chung:** "cải thiện" cần `Δ chung ≥ +0,03` **và** `Δ ≥ +0,03` ở `≥ 3/4` fold. Trước đây code chỉ kiểm số fold nên có thể có Δ chung 0,029 mà vẫn "cải thiện".
2. **Hai ca còn thiếu trong mục 5, đều vào hàng C và KHÔNG thêm seed:** (i) đạt (1) và (2) nhưng `biến thể − null ≤ 0` → "không cải thiện (null)"; (ii) đạt (1)–(3) nhưng NIH PA ngược chiều (khi PA ≥ 30 bệnh nhân dương) → "không xác nhận". Chỉ ca `Δ ≥ +0,03` mà CI chứa 0 hoặc 2/4 fold mới là "không kết luận" và thêm seed.
3. **8 run M1 seed 3, 4 đã chạy (2026-12-05), trước M1b**, ở T1 (không phải để ghép với biến thể; không chứa thông tin về biến thể nào). Với 20 run M1 `nall`, AUROC trung bình theo run là 0,602 (SD 0,063; 12 run đầu 0,615), ensemble 20 run 0,657; theo tầng và AdaBN thăm dò xem mục 0. **Lần đọc đầu tiên của M1b dùng đúng 12 run M1 seed 0–2** (cặp seed 0–2); chỉ khi "không kết luận" mới đọc lại với 20 cặp (seed 3, 4 của biến thể + 8 run M1 đã có). Ngưỡng "Δ ≈ +0,075 để qua cổng" tính với M1 0,615; với baseline 20 run (0,602) là Δ ≈ +0,086.
4. **Cách chạy seed 0 trước:** `run_suite.py` thêm `--seeds`; run đầu của gói chính chạy bằng `--seeds 0` (mục 6), kiểm điều kiện dừng (d), rồi mới `--seeds 1 2`.
5. **Mất cân bằng lớp sau lọc, ghi nhận không sửa:** mỗi fold chỉ 51–69 CT dương còn tư thế so với 130 CT âm, nên tỉ lệ ảnh dương mỗi epoch của `m1_vis_onepose` khoảng 30% so với 50% của M1. Không thêm cân bằng lớp (thêm sẽ lẫn vào `m1_vis_onepose − m1_vis`). `train_cls` nay ghi `pos_frac` (tỉ lệ ảnh dương mỗi epoch) vào history của `metrics.json`; báo cáo kèm giá trị này. "AUROC ít bị lệch lớp ảnh hưởng" là giả định, chưa kiểm.

## Sửa đổi 3 (2026-12-08, TRƯỚC khi chạy run nào của `outputs/p1_m1b`; KHÔNG đổi ngưỡng Δ, biến thể hay tham số huấn luyện)
1. **Nơi chạy:** mọi run biến thể (và null) chạy trên Modal, GPU L4, bằng `cloud/modal_suite.py` (đọc đúng suite YAML, gọi đúng `train_cls.py`). 12 run M1 gốc của T1 chạy trên máy khác: khác phần cứng là giới hạn của phép ghép cặp, ghi khi báo cáo; GPU và commit của mỗi run nằm trong `run_info.json`.
2. **Điều kiện dừng chi phí (d) so trên cùng phần cứng:** mốc là thời gian run `m1_vis_f0` seed 0 trên cùng GPU (tổng `sec` trong history), thay cho run M1 của T1. `m1_vis` có số ảnh mỗi epoch ít hơn M1 nên mốc này không nới hơn mốc cũ. Vẫn giữ hệ số **2 lần**.
3. **Ca chưa định nghĩa ở mục 5:** `Δ chung ≥ +0,03` mà không đạt đủ (1) và (2), kể cả chỉ 0 hoặc 1/4 fold đạt, đều là "không kết luận" (đúng như mã `m1b_verdict`).
4. **Checkpoint:** `train_cls.py` lưu thêm `last.pt` và ghi `resume.pt` mỗi epoch để chạy tiếp khi bị ngắt (xoá sau khi xong). Checkpoint được chọn vẫn là `best.pt` theo `source_val`; việc ghi không rút rng (`tests/test_resume.py`). Trên GPU, run được chạy tiếp có thể lệch nhỏ so với chạy liền mạch.
5. **Đánh giá:** Đạt nhận `outputs/p1_m1b` (metrics, điểm theo ảnh, `best.pt`), chạy tổng hợp, NIH nhi và bảng theo tầng (mục 6, bước 3-4).
6. **Smoke GPU (2026-12-08), ghi để minh bạch:** `m1_vis_onepose` fold 0 seed 0, 2 epoch, ghi ở `outputs/modal_smoke` (không tính vào kết quả), đã in AUROC VinDr 0,628. Số này không dùng cho quyết định nào; sau đó chỉ sửa cách đọc dữ liệu trong `cloud/modal_suite.py` (đọc trước song song), không đổi ngưỡng, biến thể hay tham số.

## 1. Câu hỏi
Khoảng cách giữa M1 và B0 có phần đến từ (a) nhãn nguồn yếu (tổn thương không nhìn thấy trong nhiều DRR dương) và (b) học thuộc từng CT (20 tư thế gần giống nhau mỗi CT, epoch chọn trung bình 2,8) không? Sửa (a) và (b) phía nguồn có nâng M1 không? (c) khoảng cách miền người lớn → nhũ nhi không được sửa ở đây.
- **H1 (mỗi biến thể):** AUROC của biến thể vượt M1 gốc ít nhất `+0,03` ở `≥ 3/4` fold nguồn, CI ghép cặp 97,5% (Bonferroni, 2 biến thể) không chứa `0`, và `biến thể − null > 0` (chỉ biến thể được chọn).
- **H0:** không đạt các điều kiện trên.

## 2. Dữ liệu
Như T1 (`docs/specs/P1-T1-consolidation-ncurve.md` mục 2): nguồn CT-RATE + ReX nhánh Rm, 4 fold nguồn theo bệnh nhân, **N = tất cả**, seed `{0, 1, 2}` (cùng fold và seed với 12 run M1 `nall` của T1 để ghép cặp). Đích quyết định: VinDr-PCXR tập gộp cross-fit (`--target-fold all`; biến thể không dùng ảnh hay nhãn đích). Đích xác nhận: NIH nhi (hướng, PA ≥ 30 bệnh nhân dương, như T1); **NIH nhi chưa được dùng để thiết kế biến thể nào** nên là đích kiểm độc lập duy nhất còn lại.

**Nguồn sau lọc của `m1_vis` (`qc_drr_rex.py check --sign consolidation_vis`, luật ≥ 500 px, T2 0,03):** chạy 2026-12-06, 1044/1044 ca đọc được.

| fold | CT dương | CT dương còn tư thế qua luật | CT âm |
|---|---|---|---|
| 0 | 131 | 56 | 131 |
| 1 | 131 | 61 | 131 |
| 2 | 130 | 51 | 130 |
| 3 | 130 | 69 | 130 |
| tổng | 522 | **237 (45%)** | 522 |

(Bản nháp 1000 px: 29 / 31 / 29 / 41, tổng 130.) QC in "LỖI" vì ngưỡng mặc định `--max-unusable-frac 0,02` đặt cho dấu hiệu chính; với `m1_vis` việc bỏ CT dương là chủ đích, nên **không** coi là lỗi chặn. Vẫn phải xem bảng ảnh (`qc_drr_rex.py check` không có `--no-sheet`) bằng mắt trước khi chạy. Số đã chốt, không chỉnh sau khi thấy AUROC.

**QC mắt, bảng ảnh seed 0 (2026-12-06; 12 CT dương, 12 CT âm, 6 ảnh VinDr thật):** hướng ảnh khớp VinDr (không lật trên/dưới; kiểm tự động không dùng được, VinDr chỉ 53% cùng dấu). 8/12 CT dương có viền đủ lớn để qua luật, nằm trong phổi, liền khối; **0/8 mask sọc**; 1 viền dài mỏng ở đáy phổi (in_13119_c_1), 2 viền lởm chởm nhưng vẫn trong phổi. 4/12 chỉ có viền chấm hoặc mảnh (sẽ bị `m1_vis` bỏ). Không thấy khác biệt hệ thống về khung cắt hay độ sáng giữa dương và âm. **Ghi nhận:** (1) bên trong viền, tổn thương gần như không thấy bằng mắt kể cả ở ca viền lớn (khớp với tương phản thấp của chẩn đoán); (2) 2/12 CT dương có thiết bị kim loại hoặc dây (ain_7395_e_2, in_13718_g_3), 0/12 CT âm có: có thể là đường tắt "bệnh nhân nặng" phía nguồn, báo cáo cùng phân tích theo tầng. Không chạm điều kiện dừng (b).

Tư thế dương không qua luật bị **bỏ** (không đổi thành âm); CT dương không còn tư thế nào không đóng góp. Lọc áp cho cả source_val (`eval_mode`), nên tập chọn checkpoint của biến thể cũng chỉ gồm tổn thương nhìn thấy: ghi rõ khi báo cáo.

## 3. Biến thể (đăng ký trước, mỗi biến thể 4 fold × 3 seed = 12 run)
| Tên | Thay đổi so với M1 gốc | Nhắm vào | Mã |
|---|---|---|---|
| `m1_vis_onepose` (**gói chính**) | `--sign consolidation_vis` + `--poses-per-case 1` (mỗi epoch lấy MỘT tư thế ngẫu nhiên cho MỖI CT) + `--aug strong` (`STRONG_AUG` trong `cls_net.py`: co giãn rộng/cao 0,85–1,15 và 0,9–1,1, gamma 0,7–1,5, mờ σ 0,3–1,5 (p 0,5) hoặc làm nét (p 0,25), tương phản ±35%, sáng ±0,15, nhiễu ≤ 0,03); `--epochs 400 --patience 60` (giữ như bản nháp; chọn checkpoint vẫn theo `source_val`). Đo ở smoke fold 0: một epoch mới = 572 ảnh (một tư thế × 572 CT huấn luyện còn lại sau lọc) so với ~15 600 ảnh/epoch của M1, tức ≈ 1/27 epoch cũ (bản nháp ước 1/20): epoch chọn cũ 2,8 ≈ 76 epoch mới, patience 60 ≈ 2,2 epoch cũ, tối đa 400 ≈ 15 epoch cũ (M1 chọn epoch trung bình 2,8 nên đủ) | nhãn nguồn + học thuộc CT + một phần miền | `configs/signs/consolidation_vis.yaml`, `pose_sampling.py`, `cls_net.augment_strong` |
| `m1_vis` (ablation) | chỉ `--sign consolidation_vis`; còn lại như M1 | nhãn nguồn | `configs/signs/consolidation_vis.yaml` |

Gói chính đổi ba thứ cùng lúc (lọc nhãn, lấy mẫu theo CT, augment mạnh): nếu thắng, kết luận là về **gói**; phần của onepose + augment chỉ ước gián tiếp bằng `m1_vis_onepose − m1_vis` (mô tả, không kiểm định).

Không nằm trong spec này: `m1_w113`, `m1_onepose` riêng (bỏ ở sửa đổi 1); cắt vùng phổi + profile `upright` (cần mô hình phân đoạn phổi, dựng lại cache); backbone huấn luyện trên X-quang thật và đổi đích sang NIH (đổi câu hỏi nghiên cứu, cần nhóm và TS. Sách quyết định).
- **Null:** `--shuffle-labels` cùng khung, 12 run (4 fold × seed 0–2), `configs/suites/p1_m1b_null.yaml`, **chỉ cho biến thể được chọn** (mục 5).
- **Mốc so sánh:** 12 run M1 gốc `nall` của T1 (seed 0–2), ghép cặp theo fold và seed. 8 run M1 seed 3, 4 (`p1_t1_nall_seeds34.yaml`) **đã chạy** ở T1 (sửa đổi 2); chỉ dùng khi một biến thể "không kết luận".
- **Tổng:** 24 run + 12 null; nếu "không kết luận": thêm 8 run cho mỗi biến thể không kết luận (tối đa 16; 8 run M1 seed 3, 4 đã có). Ước thời gian: run `m1_vis` ≈ run M1 của T1 hoặc ít hơn (ít ảnh dương hơn); run `m1_vis_onepose` đo ở run đầu tiên (mục 5, điều kiện dừng chi phí).
- **Số biến thể đã thử phải ghi trong báo cáo:** 2 (và ghi rằng bản nháp có 4, hai biến thể bị bỏ trước khi chạy).

## 4. Chỉ số
- **Chính:** AUROC gộp trên VinDr-PCXR (cross-fit, **trung bình theo run**, cùng cách tính với T1 và với cổng 0,688). **Phụ:** AP, AUROC NIH nhi (PA, AP, gộp trọng số), AUROC theo tầng MONOCHROME1 và nhóm tuổi (mô tả, bắt buộc).
- **Mô tả, không vào kết luận:** AUROC ensemble (trung bình điểm 12 run) của biến thể so với ensemble 12 run M1 (0,661 ở mục 0); thống kê mức run (TB ± SE, số cặp dương).
- Thống kê: CI bootstrap theo ảnh; Δ ghép cặp theo ảnh, fold và seed với M1 gốc; "thật − null" cùng fold; SD giữa run.

## 5. Cách đọc kết quả (đăng ký trước)
- **"Cải thiện"** khi thỏa đồng thời: (1) `Δ = AUROC(biến thể) − AUROC(M1) ≥ +0,03` (chung **và** ở `≥ 3/4` fold nguồn; sửa đổi 2); (2) CI ghép cặp theo ảnh của `Δ`, mức **97,5%** (Bonferroni, 2 biến thể), không chứa `0`; (3) `biến thể − null > 0` cùng fold; (4) AUROC NIH nhi tầng PA của biến thể cao hơn M1 (chỉ khi PA ≥ 30 bệnh nhân dương; nếu không: "cải thiện trên VinDr, chưa xác nhận").
- **"Không cải thiện"** khi `Δ < +0,03` (kể cả khi CI > 0: hiệu ứng dưới ngưỡng thực tế).
- **Hàng C, không thêm seed (sửa đổi 2):** đạt (1) và (2) nhưng `biến thể − null ≤ 0` ("không cải thiện (null)"), hoặc đạt (1)–(3) nhưng NIH PA ngược chiều ("không xác nhận").
- **"Không kết luận"** khi `Δ ≥ +0,03` nhưng CI chứa 0 hoặc chỉ 2/4 fold đạt: thêm seed 3, 4 **một lần** (`p1_m1b_consolidation_seeds34.yaml --only <biến thể>` + `p1_t1_nall_seeds34.yaml`), đọc lại với 20 cặp; vẫn không kết luận thì dừng và ghi "không kết luận". Không đổi ngưỡng sau khi thấy số.
- **Biến thể được chọn (để chạy null):** biến thể đạt (1) và (2). Nếu cả hai đạt: chọn **`m1_vis_onepose`** (ưu tiên đăng ký trước, không chọn theo Δ lớn hơn). Nếu không biến thể nào đạt (1) và (2): **không chạy null**.
- **Cổng DA (M4, M5 và các nhánh khác)** vẫn là điều kiện cũ của T1: AUROC (trung bình theo run) của mô hình nguồn vượt cận trên CI của B0 cross-fit `0,688` và thắng null. Lưu ý: từ M1 0,615, Δ = +0,03 chỉ đưa lên ≈ 0,645; muốn qua cổng cần Δ ≈ +0,075. Ensemble chỉ để mô tả, không dùng cho cổng.

**Quyết định sau M1b (chốt trước, để không phải họp lại sau khi thấy số):**
| Kết quả của biến thể được chọn | Hành động |
|---|---|
| A. "Cải thiện" **và** AUROC > 0,688 **và** thắng null | Biến thể thành mô hình nguồn mới (M1*); mở cổng DA. Các spec DA (M4 AdaBN, M5 LMMD) chỉ cần một sửa đổi ngắn: thay cấu hình nguồn bằng cấu hình M1* (dấu hiệu, `--poses-per-case`, `--aug`), giữ nguyên quy tắc của chúng. |
| B. "Cải thiện" nhưng AUROC ≤ 0,688 | Cổng DA **vẫn đóng**. Không thêm biến thể phía nguồn nào nữa. Báo cáo M1b là kết quả dương phía nguồn (sửa nhãn/học thuộc giúp, nhưng không đủ vượt metadata). DA không chạy như kết quả chính; nếu đồ án cần số DA thì chỉ được chạy trên M1* và ghi "thăm dò, cổng chưa đạt", nhóm chốt việc này **trước** khi xem số DA. |
| C. "Không cải thiện" / "không kết luận" sau khi thêm seed | Dừng hướng phía nguồn. Báo cáo đồ án dùng T1 + chẩn đoán (mục 0) + M1b làm kết quả âm tính có giải thích (nguồn yếu, chuyển miền hỏng, đường tắt MONOCHROME2 của đích). |

- **Điều kiện dừng:** (a) null của biến thể > 0,60; (b) QC mắt DRR thấy lỗi hình học sau khi lọc (ví dụ phần lớn ca giữ lại có mask sọc); (c) thiếu cache hoặc đĩa; (d) **chi phí** (mốc so sánh: xem sửa đổi 3, điểm 2): run đầu tiên `m1_vis_onepose_f0` seed 0 (là run thật, không phải run thử riêng) chạy lâu hơn **2 lần** thời gian trung bình một run M1 `nall` của T1 (tổng `sec` trong `metrics.json`) thì dừng phần onepose, viết sửa đổi (ví dụ chấm source_val mỗi k epoch) trước khi chạy tiếp; `m1_vis` không bị ảnh hưởng.
- Chuỗi chẩn đoán ở mục 0 **không** đổi quy tắc trên. **Báo cáo theo tầng là bắt buộc cho mọi biến thể** (MONOCHROME1, bốn nhóm tuổi, tuổi không rõ; `diagnose.py m1-strata --variant <tên> --out-root outputs/p1_m1b --image-stats`), chỉ để mô tả.

## 6. Thứ tự chạy
```
# 0. Kiểm luật nhãn + bảng ảnh (đã chạy 2026-12-06, số và QC mắt ở mục 2; chỉ chạy lại nếu cache DRR đổi). Ra: outputs/qc/consolidation_vis_consolidation_Rm{.md,_sheet.png}
python scripts/qc_drr_rex.py check --sign consolidation_vis --splits data/processed/source_splits/consolidation_Rm.yaml --drr-out data/processed/drr/consolidation --vindr-dir data/processed/vindr_pcxr
# 1. Run đầu tiên của gói chính (đo thời gian, điều kiện dừng (d)), song song m1_vis trên máy khác.
#    Smoke CPU (2026-12-06): mỗi epoch onepose phải chấm 3 619 ảnh source_val + 626 ảnh target_val so với 572 ảnh huấn luyện, nên thời gian/epoch do chấm điểm chi phối
#    (CPU ~200 s/epoch; GPU nhanh hơn nhiều, đo ở run đầu tiên).
#    `--seeds 0` chỉ chạy seed 0: khi xong, cộng cột `sec` trong history của metrics.json và so với run M1 của T1 TRƯỚC khi chạy tiếp (`--seeds 1 2`).
#    Lần đầu trên MỖI máy, `consolidation_vis` dựng imgcache mới (khoá có T2; ~10 phút, data/processed/drr/consolidation/imgcache): trên cùng một máy chỉ
#    khởi động MỘT tiến trình cho đến khi log in "source train: ...", rồi mới chạy song song (tránh hai tiến trình ghi cùng tệp cache).
python scripts/run_suite.py configs/suites/p1_m1b_consolidation.yaml --only m1_vis_onepose_f0 --seeds 0      # chỉ seed 0; kiểm xong mới chạy --seeds 1 2 cho cùng --only
python scripts/run_suite.py configs/suites/p1_m1b_consolidation.yaml --only m1_vis_f0 m1_vis_f1 m1_vis_f2 m1_vis_f3
# 2. Phần còn lại (chia máy bằng --shard i/n)
python scripts/run_suite.py configs/suites/p1_m1b_consolidation.yaml --only m1_vis_onepose_f0 --seeds 1 2
python scripts/run_suite.py configs/suites/p1_m1b_consolidation.yaml --only m1_vis_onepose_f1 m1_vis_onepose_f2 m1_vis_onepose_f3
# 3. Tổng hợp TẠM (chưa null), chọn biến thể theo mục 5, rồi null cho đúng biến thể đó.
#    Máy tổng hợp cần cả outputs/p1_t1 (12 run M1 `nall` seed 0-2, có predictions_test.csv; best.pt cho bước 4) và outputs/p1_m1b (share_results pack/merge nếu chạy nhiều máy).
python scripts/summarize_p1_m1b.py --out outputs/p1_m1b/_summary_m1b.md
python scripts/run_suite.py configs/suites/p1_m1b_null.yaml --only null_vis_onepose_f0 null_vis_onepose_f1 null_vis_onepose_f2 null_vis_onepose_f3   # hoặc null_vis_f*
# 4. NIH nhi cho biến thể và M1 gốc, rồi tổng hợp cuối + bảng theo tầng
python scripts/eval_nih.py --sign consolidation_vis --all --out-root outputs/p1_m1b
python scripts/eval_nih.py --sign consolidation --all --out-root outputs/p1_t1
python scripts/summarize_p1_m1b.py --nih-root outputs/nih --out outputs/p1_m1b/_summary_m1b.md
python scripts/diagnose.py m1-strata --variant m1_vis_onepose --out-root outputs/p1_m1b --image-stats --out outputs/p1_m1b/_strata_vis_onepose.md
```
`eval_nih.py` ghi vào `outputs/nih/<dấu hiệu>/<run>.json` (khớp `--nih-root outputs/nih`); với `consolidation_vis` nó dùng nhãn NIH của `consolidation` (sửa đổi 1: trước đây `--sign` không nhận dấu hiệu biến thể).

## 7. Rủi ro và kiểm soát
- **Thiết kế dựa trên số của đích đánh giá:** biến thể được chọn sau khi thấy M1 trên VinDr, nên AUROC VinDr của biến thể có thể lạc quan. Kiểm soát: 2 biến thể cố định và công bố, Bonferroni, NIH nhi làm đích độc lập (điều kiện 4), không thêm biến thể sau khi thấy số.
- **Lọc nhãn (`m1_vis`)** đổi phân bố nguồn (chỉ còn tổn thương lớn/rõ, 45% CT dương) và lệch lớp (CT dương ít hơn CT âm khoảng 2 lần); giả định "AUROC ít bị lệch lớp ảnh hưởng" chưa kiểm; ghi `pos_frac` mỗi epoch (sửa đổi 2, điểm 5). Ngưỡng chỉ dựa trên dữ liệu nguồn.
- **Kỳ vọng thấp cho cổng:** chẩn đoán cho thấy probe học trên DRR chấm VinDr ≈ 0,44–0,47 kể cả sau khi lọc và domain classifier = 1,0; biến thể phía nguồn không sửa khoảng cách miền, nên kết quả B (mục 5) là khả năng thực tế nhất. Kết quả này vẫn có giá trị cho báo cáo.
- **Ghép cặp với run cũ:** 12 run M1 chạy ở commit 5714b7e; biến thể chạy ở commit mới. Đường mặc định của `fit` không đổi (cùng rng; source_val giữ lại cho ra đúng ảnh cũ), nên so ghép cặp hợp lệ; ghi commit của mỗi run.
- **Mask sọc (23% tư thế dương theo chẩn đoán):** lọc nhìn thấy có thể giữ lại một phần; QC mắt seed 0 (mục 2) thấy 0/8 ca được giữ có mask sọc, nhưng mẫu nhỏ.
- **Thiết bị kim loại/dây ở CT dương** (QC mắt: 2/12 dương, 0/12 âm): có thể là đường tắt phía nguồn; không sửa trong spec này, ghi khi diễn giải.
- **Đích VinDr:** fold theo ảnh (chưa có `patient_id`), CI có thể hẹp hơn thực tế; MONOCHROME2 (74 ảnh, 22 dương) là đường tắt thiết bị mà M1 không thể dùng.

## 8. Kết quả (điền sau khi chạy)
Suite/REPORT: ___  Số run: ___  Ngày chạy: ___  Commit: ___

## 9. Kết luận và quyết định
Theo mục 5 (bảng "Quyết định sau M1b"); liên kết mục `D-xx` trong `docs/DECISIONS.md`.
