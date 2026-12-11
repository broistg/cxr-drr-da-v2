# P1-T5: Định vị đông đặc bằng U-Net huấn luyện trên DRR, đơn nhiệm so với đa nhiệm (đặc tả đăng ký trước)

Ngày viết: 2026-12-01  Người viết: Claude (đề xuất cho nhóm)  Người duyệt: ___ (chưa; Tiến Đạt đồng ý hướng đề xuất 2026-11-30, nhóm và thầy chưa duyệt)  Trạng thái: **nháp**
(Viết và duyệt trước khi chạy. Sửa sau khi có số phải ghi riêng, có ngày. Quy tắc chung: `docs/PROTOCOL.md`, `docs/PLAN_PHASE1.md` Track 5. Nhánh phụ (ngẫu nhiên hóa ngoại hình, mask phổi AnyCXR, đầu giải phẫu, tràn dịch) nằm ở `docs/BACKLOG.md`, không thuộc đặc tả này.)

## 0. Vì sao có thí nghiệm này
Định vị là yêu cầu của bác sĩ Nhi Đồng 2, không phải việc phụ: mô hình đề xuất vùng tổn thương và bác sĩ chỉnh ranh giới (biên bản họp, `transcript.txt`); nhóm đã xác nhận đề tài có thể chuyển sang phân đoạn/phát hiện (`questions_advisor_clinicians.md`, cập nhật 2026-11-10, D44/D45); mô tả đề tài chính thức nêu chuyển nhãn tổn thương 3D thành nhãn 2D và phát hiện/phân vùng. Phase 1 đến nay chỉ có phân loại (T1, T3). Đặc tả này thêm nhánh định vị và trả lời câu hỏi mở số 4 của kế hoạch (một mô hình đa nhiệm hay hai mô hình riêng).

## 1. Câu hỏi
Chỉ dùng DRR và mask chiếu từ ReX:
- **Q1.** Mô hình phân vùng huấn luyện trên DRR có chỉ đúng vùng tổn thương trên X-quang thật (VinDr-PCXR đông đặc) tốt hơn đường cơ sở không dùng tổn thương, và tốt hơn bản đồ CAM của bộ phân loại M1 không?
- **Q2.** Mô hình đa nhiệm (một encoder, đầu phân loại và đầu phân vùng) có tốt hơn hoặc ít nhất không kém hai mô hình riêng cùng encoder, về cả phát hiện (AUROC) và định vị?
- Giả thuyết: không đăng ký chiều hướng cho Q2 (chưa có bằng chứng đa nhiệm tốt hơn; xem mục 5 để biết mặc định khi không phân biệt được).

## 2. Dữ liệu
- **Nguồn:** y hệt T1 để so được với M1: CT-RATE + ReX nhóm 2b, âm Rm (`data/processed/source_splits/consolidation_Rm.yaml`), 4 fold nguồn theo bệnh nhân, `--val-fold` giữ lại làm `source_val`, 3 seed, N = tất cả. DRR từ cache hiện có, profile `moderate`, view `ap`, 256×256. Không sinh lại cache.
- **Mask huấn luyện:** `SourceDRR.get(k, rng, with_mask=True)`: mask `pi2 > T2` của chính ô (w, T2) đã chọn cho ảnh; ảnh âm có mask rỗng. Không thêm luật nhãn mới. **Đã xác nhận (a) 2026-12-01:** `configs/signs/consolidation.yaml` chỉ có một ô: w = [1,1,1], T2 = 0.0, `min_mask_px` = 25, nên mask train luôn là `pi2 > 0` (mọi tia qua ≥ 1 voxel tổn thương) và một pose được giữ nếu mask ≥ 25 pixel. **[CHECK] (b) còn mở:** chạy `scripts/diag/mask_check.py` (phân bố pi2, độ nhìn thấy, bảng overlay) và xem mắt ≥ 20 cặp ảnh/mask trước khi đọc kết quả; nếu phần lớn mask nằm ở pi2 rất thấp thì ghi lại và cân nhắc biến thể T2 cao hơn (DRR4Covid dùng w2 = 3, T2 = 0,2) như một nhánh phụ, không đổi luật đã đăng ký.
- **Đích chính định vị:** VinDr-PCXR đông đặc, **211 ảnh có hộp** (176 huấn luyện, 35 test theo cross-fit). M1/S/J không dùng nhãn đích khi huấn luyện, nên **chấm cả 211 ảnh**; âm cho phần phát hiện = "No finding". Hộp đổi sang toạ độ 256 bằng `localization.map_box_to_square` (PNG đã đệm vuông, giữa, rồi co lại).
- **Không thuộc đặc tả này:** tràn dịch (14+3 hộp VinDr, quá ít cho chỉ số chính; xem backlog) và hộp NIH (~880 hộp cả người lớn và nhi, chưa lọc nhi).
- Giấy phép/truy cập: như T1.

## 3. Cấu hình
| Nhánh | Mô tả | Số run |
|---|---|---|
| **C** | Phân loại M1 (T1, N = tất cả, cùng fold/seed). **Dùng lại kết quả T1**; nếu T1 chưa chạy thì chạy cùng cấu hình | 0 (hoặc 12) |
| **C-CAM** | Grad-CAM của C (`scripts/diag/gradcam.py`), không huấn luyện thêm | 0 |
| **S** | U-Net, encoder ResNet-18 (cùng khởi tạo với `cls_net`), loss chỉ trên mask | 12 |
| **J** | Cùng U-Net, thêm đầu phân loại sau GAP trên đặc trưng sâu nhất; loss = loss mask + loss phân loại, trọng số 1:1 | 12 |
| **Null-S** | Như S nhưng mask hoán vị ngẫu nhiên giữa các ảnh dương huấn luyện (giữ số lượng và kích thước mask, phá khớp ảnh–mask) | 12 |
| **S-dense** (nhánh phụ, đăng ký 2026-12-01) | Như S nhưng mask chỉ giữ pixel có HU trung bình dọc tia qua tổn thương ≥ **−300** (`--dense-hu -300`); ảnh DRR không đổi; tư thế dương được giữ khi còn ≥ 25 pixel dense. Làm từ cache hiện có (R2/M2), không sinh lại DRR | 12 |
- **Loss mask:** BCE + Dice (mềm). **Loss phân loại:** BCE nhị phân (nhãn ảnh = có mask). Tối ưu, tăng cường (`Net.augment`), chọn checkpoint theo `source_val` như `train_cls.py`; không đổi trong lúc chạy.
- **Chọn checkpoint:** S và J đều chọn theo Dice của `source_val` (một quy tắc duy nhất, để không thêm bậc tự do); J báo kèm AUROC `source_val`.
- **Đường cơ sở định vị (không huấn luyện), tính trên cùng 211 ảnh:** (B-rand) điểm rơi đều trong ảnh, kỳ vọng = tỉ lệ diện tích hộp; (B-center) một vùng tròn cố định đặt giữa vùng ảnh thật (không phụ thuộc dữ liệu, không dùng nhãn nào).
- **Điểm phân loại của S (cho AUROC):** trung bình top-k xác suất, k = 1% số pixel. Phụ: xác suất lớn nhất. Đăng ký k trước khi xem số.
- Tổng số run mới: 48 = 36 chính + 12 S-dense (+12 nếu phải chạy lại C). Thời gian mỗi run T5: **chưa đo** với `SegDRR` (mã S/J đã viết, smoke chạy thông; lệnh đo: `run_suite.py configs/suites/p1_t5_consolidation.yaml --only s_f0 j_f0 null_s_f0 s_dense_f0`). Có dừng sớm (`patience 20`, xem mục 8) và chia máy (`--shard i/n`, `docs/ASSIGNMENTS.md`).

## 4. Chỉ số
- **Chính (Q1):** **pointing game** trên 211 ảnh dương VinDr: điểm cực đại của bản đồ xác suất (S, J) hoặc CAM (C-CAM) có nằm trong ít nhất một hộp (hộp đã đổi sang 256, nửa mở) hay không. Trung bình theo seed; ảnh là đơn vị bootstrap (manifest chưa có `patient_id`, nên CI có thể hẹp hơn thực tế).
- **Phụ (định vị):** IoU của hộp bao ngoài thành phần liên thông lớn nhất của (xác suất > ngưỡng) với hộp thật gần nhất; ngưỡng chọn bằng Dice cực đại trên `source_val`, không chọn trên VinDr. Báo trung bình IoU và tỉ lệ IoU ≥ 0,5. **Không dùng Dice với hộp** (hộp lớn hơn tổn thương nên Dice bị chặn trên).
- **Phụ, mô tả (đăng ký 2026-12-01, trước khi chạy suite; không có ngưỡng kết luận):** **enrichment** = tỉ lệ khối lượng xác suất nằm trong hộp / tỉ lệ diện tích hộp, trong vùng ảnh thật (1 = như phân bố đều). Báo trung vị theo ảnh và tỉ lệ ảnh có enrichment > 1 cho S, J, Null-S và đốm giữa ảnh. Lý do: hộp VinDr rất nhỏ (trung vị 1,6% vùng ảnh, 95% ảnh dưới 5,2%), nên pointing game có mức ngẫu nhiên chỉ 0,021 và khắt khe.
- **Chính (Q2, phát hiện):** AUROC gộp trên VinDr-PCXR (dương = hộp đông đặc, âm = "No finding") và NIH nhi (gộp, PA, AP), như T1. Điểm: J dùng đầu phân loại; S dùng top-k; C như T1.
- **Kiểm tra kỹ thuật (không dùng để kết luận):** Dice của `source_val` (DRR, độ khớp chính xác biết trước).
- Thống kê: CI bootstrap theo ảnh; SD giữa run (3 seed × 4 fold); Δ ghép cặp theo ảnh và cùng fold/seed khi so J với S, C-CAM; "thật − null" với Null-S.

## 5. Cách đọc kết quả (đăng ký trước)
**Lưu ý trung thực:** mọi ngưỡng dưới đây do nhóm đặt trước khi có số nhưng **chưa hiệu chỉnh** bằng dữ liệu nào; chúng là mức "đủ lớn để đáng chú ý" theo ước lượng, không phải ngưỡng có cơ sở thống kê. Không đổi sau khi thấy số.

**Q1, S có định vị tốt hơn không (chỉ nhìn đích chính, VinDr):**
- **"S chỉ vùng tổn thương"** khi: cận dưới CI 95% của pointing game(S) > cận trên CI của max(B-rand, B-center), **và** pointing game(S) − pointing game(Null-S) > 0 (CI ghép cặp không chứa 0, cùng fold).
- **"Phân vùng có ích hơn CAM"** khi thêm: pointing game(S) − pointing game(C-CAM) ≥ +0,10 ở ≥ 3/4 fold nguồn, CI ghép cặp theo ảnh không chứa 0.
- **"Không hơn CAM"** khi: hiệu < +0,10 và CI chứa 0. Kết luận: mask ReX không thêm giá trị so với CAM; dừng hướng phân vùng riêng, giữ CAM cho demo.
- Hiệu nằm giữa hoặc điều kiện không rõ: **"không kết luận"**; thêm seed (3 → 5) trước khi đọc lại.

**S-dense (nhánh phụ, mô tả; không ghi đè quy tắc chính):** ngưỡng −300 HU được chọn từ thống kê mô tả của mask (`mask_density`: HU dọc tia trung vị theo pose −350; 15% pixel ≥ −100; 57% trong −500…−100), trước khi có kết quả mô hình nào. Báo hiệu pointing game ghép cặp S-dense − S và S-dense − Null-S (cùng fold, seed; CI bootstrap theo ảnh), enrichment, tỉ lệ pose/ca bị loại do không đủ pixel dense. Hướng đọc: CI của S-dense − S không chứa 0 thì mật độ mask có ảnh hưởng đến định vị. Dice của `source_val` dùng mask dense của chính nhánh này nên **không so** với S. Không đổi checkpoint chọn, ngưỡng mục 5 hay điều kiện dừng.

**Q2, đa nhiệm so với hai mô hình riêng (chỉ đọc khi Q1 cho "S chỉ vùng tổn thương" và C của T1 đã có):**
- **"Đa nhiệm có ích"** khi một trong hai: AUROC(J) − AUROC(C) ≥ +0,02 ở ≥ 3/4 fold, CI ghép cặp không chứa 0; hoặc pointing game(J) − pointing game(S) ≥ +0,05 ở ≥ 3/4 fold, CI không chứa 0 — **và** chiều còn lại không tụt quá −0,02 (AUROC) hoặc −0,05 (pointing game) (cận dưới CI).
- **"Đa nhiệm không kém"** khi: cận dưới CI của AUROC(J) − AUROC(C) > −0,02 và của pointing game(J) − pointing game(S) > −0,05. Mặc định chọn **một mô hình đa nhiệm** (tiết kiệm suy luận, một điểm hiệu chỉnh), ghi rõ lý do là chi phí chứ không phải độ chính xác.
- **Còn lại:** chọn hai mô hình riêng.
- Câu hỏi này vẫn phải đưa thầy/bác sĩ (kế hoạch mục 4, câu 4); kết quả chỉ là bằng chứng.

**Điều kiện độc lập (DRR học được tổn thương, từ P1-B0 mục 4):** AUROC của C vượt cận trên CI của B0 crossfit (0,688) và thắng null. Nếu C không đạt, mọi kết luận về J chỉ nói "không có tín hiệu phát hiện", không nói về định vị.

**Điều kiện dừng:** (a) Dice `source_val` của S dưới 0,30 ở > 1/2 số run (nghi lỗi nhãn hoặc huấn luyện; ngưỡng kỹ thuật, không phải ngưỡng khoa học); (b) QC mắt ≥ 20 cặp ảnh/mask thấy mask lệch hình học hoặc nằm ngoài phổi; (c) pointing game(Null-S) > pointing game(B-rand) rõ (nghi đường tắt vị trí: mask luôn ở một vùng); (d) thiếu chỗ ổ đĩa/GPU.

## 6. Rủi ro, kiểm soát, việc còn thiếu
- **Mask ReX thô, gộp đông đặc/xẹp**; nhãn 3D→2D mất thông tin (Barbosa et al.: sàn sai số 5,27% POa so với POv). Pointing game đo hướng, không đo biên.
- **Đích là hộp của một bác sĩ** (VinDr-PCXR) và hộp thường rộng hơn tổn thương thật: pointing game dễ đạt hơn khi hộp lớn. Phải báo kèm B-rand (tỉ lệ diện tích) để diễn giải.
- **Trẻ em:** nguồn là người lớn, đích VinDr-PCXR trung vị 1 tuổi; vị trí đông đặc trẻ nhỏ (tuyến ức, tim lớn tương đối) khác. Không suy rộng sang bác sĩ Nhi Đồng 2 trước khi có dữ liệu bệnh viện.
- **Đường tắt:** pointing game có thể đạt nhờ tiên nghiệm vị trí (đông đặc hay ở thùy dưới); B-center và Null-S để kiểm soát.
- **Kiểm tra mask và hộp (2026-12-01, trước khi đọc số T5; mô tả, mẫu nhỏ):**
  - `mask_check` (80 ca, 158 pose): 98,7% pose qua luật. Trung vị pixel mask: 76% có pi2 < 0,05 và 100% có pi2 < 0,1 (tia dài, tổn thương mỏng), nên luật T2 = 0,2 kiểu DRR4Covid không dùng được với w = 1.
  - `mask_density`: HU trung bình dọc tia trong mask có trung vị −350 (80 ca); phản thực tế (thay tổn thương bằng khí, −800 HU) đổi trung vị 5/255 mức xám. Độ nhìn thấy yếu và tăng theo độ đặc (Spearman với độ dày chỉ 0,11).
  - `mask_hu_native` (5 ca, CT gốc): HU trong mask từ −612 đến −64; mask đặc hơn bản lật trái–phải ở 4/5 ca (không thấy lật trái–phải); lõi gần bằng mask (hiệu ứng rìa nhỏ). Lật y/z không dùng được làm đối chứng.
  - So từng ca CT gốc với DRR (5 ca): chênh 4–62 HU (−64/−90, −336/−340, −147/−153, −612/−624, −115/−177). Bộ sinh DRR giữ HU của mask; mức mờ do nội dung mask ReX (từ đặc đến kính mờ, có ca gần như vô hình: ca −612 HU đổi 0,7 mức xám). Chỉ 5 ca.
  - `box_check`: hộp đúng chỗ trên 24 ảnh; mức ngẫu nhiên 0,021 là thật.
  - Hệ quả: một phần nhãn huấn luyện có tín hiệu hình ảnh yếu; S có thể học vị trí hay gặp. Giữ Null-S và đốm giữa ảnh làm kiểm soát. Nhánh phụ "S-dense" (chỉ lấy pixel có HU dọc tia ≥ ngưỡng, từ cache, không sinh lại) **đã được chọn và đăng ký 2026-12-01** (ngưỡng −300 HU, 12 run; mục 3 và 5).
- **Tham khảo kiến trúc (không phải bằng chứng cho đề tài):** DRR4Covid dùng nhánh FCN trên bản đồ 8×8 (gần như 1×1 trên lưới thô) với Dice thật ≈ 0,4 trên 10 ảnh; không sao chép. TD-GAN dùng DI2I; Barbosa dùng U-Net và ensemble để giảm nhiễu nhãn.
- **Trạng thái mã (2026-12-01):** đã viết `seg_net`, `seg_train`, `t5_summary`, `train_seg.py`, `summarize_p1_t5.py`, `diag/mask_check.py`, các hàm bản đồ xác suất trong `localization.py`, suite `p1_t5_consolidation.yaml` và test (189 test qua trên CPU). **Smoke run 2026-12-01 (2 epoch, 20 ca, J/S/Null-S, fold 0): `train_seg.py` chạy hết đường GPU và chấm VinDr không lỗi; số của run này không đọc.** **Thời gian (ngoại suy từ hai smoke, 800 và 3983 ảnh huấn luyện, `source_val` 5199 ảnh): ≈ 20,6 ms/ảnh huấn luyện và ≈ 6,7 ms/ảnh đánh giá với `SourceDRR`, tức khoảng 6 phút/epoch và 6 giờ/run ở N = tất cả (≈ 15,5 nghìn ảnh huấn luyện, ước lượng).** Nút cổ chai là dựng ảnh từ M, R mỗi lần `get`; `seg_data.SegDRR` dựng sẵn ảnh/mask một lần (cache đĩa `imgcache`, test so sánh trực tiếp với `SourceDRR`), chưa đo lại trên máy thật (với `train_cls.py` đã đo: N = 10 6,4 s/epoch, N = tất cả 54,2 s/epoch). **Chưa làm:** đo thời gian một run đầy đủ T5 với `SegDRR`; chạy lại smoke với `SegDRR` và `--dense-hu -300` để so số ảnh/pose bị loại (3983 ảnh huấn luyện, 17 pose dương bị loại ở N = 100 với `SourceDRR`); script CAM theo ảnh cho arm C-CAM đã viết 2026-12-03 (`scripts/cam_pointing.py`, `cam_eval.py`; chỉ test với mô hình ngẫu nhiên, chưa chạy trên dữ liệu thật); siêu tham số chưa thử; kiểm `[CHECK]` (b) mục 2.
- **Cổng chạy:** S và Null-S có thể chạy song song với T1 (không cần kết quả T1). Đọc Q2 cần C từ T1.

## 7. Kết quả (điền 2026-12-11)
Suite `configs/suites/p1_t5_consolidation.yaml`: 48 run (S, J, Null-S, S-dense, mỗi nhánh 4 fold × 3 seed), chạy đủ; tổng hợp bằng `scripts/summarize_p1_t5.py` (CI so sánh pointing: bootstrap theo ảnh, ghép cặp, 211 ảnh dương VinDr-PCXR) và bảng theo run của người chạy (`p1_t5_summary.csv`, `p1_t5_dense_summary.csv`). Các CI ghi "mức run" tính bootstrap theo 12 cặp (fold, seed): mô tả, không phải CI của quy tắc. C-CAM lấy từ `cam_pointing.py` trên M1 N = tất cả (20 run).

| | S | J | Null-S | S-dense | C-CAM | ngẫu nhiên | vùng tròn giữa ảnh |
|---|---|---|---|---|---|---|---|
| Pointing game (VinDr) | 0,131 [0,105; 0,159] | 0,165 | 0,139 | 0,132 | 0,041 | 0,021 | 0,000 |
| Enrichment trung vị (tỉ lệ ảnh > 1) | 2,91 (0,83) | 4,11 (0,83) | 3,48 (0,82) | 3,53 (0,91) | 1,06 | | 1,84 |
| IoU trung bình | 0,049 | 0,067 | 0,050 | 0,034 | | | |
| AUROC VinDr (SD run) | 0,552 (0,038) | 0,605 (0,059) | 0,509 (0,054) | 0,575 (0,042) | | | |
| AUROC NIH nhi, trọng số tư thế / PA | 0,546 / 0,580 | 0,615 / 0,676 | 0,547 / 0,563 | 0,600 / 0,609 | | | |
| Dice `source_val` tốt nhất (TB; tối đa) | 0,175; 0,216 | 0,171; 0,206 | 0,086; 0,098 | 0,122; 0,160 (mask dense, không so với S) | | | |

So sánh pointing ghép cặp theo ảnh (CI 95%): S − Null-S **−0,008 [−0,040; +0,024]**, theo fold −0,017 / −0,035 / +0,063 / −0,043; S − C-CAM +0,091 [+0,066; +0,117]; S-dense − S +0,001 [−0,019; +0,021]; S-dense − Null-S −0,007 [−0,038; +0,023]; J − S +0,034 [+0,017; +0,052], theo fold +0,019 / +0,089 / −0,003 / +0,030. Mức run: J − Null-S +0,026 [−0,013; +0,058].
AUROC (mức run): VinDr J − Null-S +0,096 [+0,055; +0,140]; J − S +0,053 [+0,023; +0,087]; S − Null-S +0,042 [+0,007; +0,079] (fold 0: −0,037); S-dense − Null-S +0,066 [+0,022; +0,104]. NIH nhi trọng số tư thế (PA): J − Null-S +0,067 (+0,113); J − S +0,069 (+0,096); S − Null-S −0,001 (+0,017); S-dense − Null-S +0,052 (+0,046). Tham chiếu M1 (T1, N = tất cả, 12 run): VinDr 0,615, NIH 0,639 (PA 0,701); **AUROC(J) − AUROC(C) ghép cặp (12 cặp fold × seed, CI mức run): −0,011 [−0,030; +0,008]**, theo fold −0,021 / +0,004 / −0,033 / +0,007 (tính 2026-12-11 từ 20 run M1 của T1): J không khác M1 về phát hiện.
Dice `source_val` dưới 0,30 ở 12/12 run của S, J và Null-S (và S-dense). Epoch chọn: S 3,8; J 2,3 (TB). AP của ba run Null-S (0,82; 0,42; 0,49 khi AUROC ≈ 0,5, độ nhạy@spec90 = 0) là hiện tượng điểm trùng nhau: không dùng AP của Null-S.

**7b. Kiểm mask `[CHECK] (b)` (2026-12-11; mô tả, sau khi đã thấy số T5; không đổi luật).** `diag/mask_check.py` trên 40 ca dương (79 pose giữ, 1 pose bị loại theo `min_mask_px` = 25), luật nhãn hiện hành `pi2 > 0`:
- Mask trung vị 803 pixel (1,9% vết chiếu phổi), cùng cỡ với hộp VinDr (1,6%).
- **Độ mờ:** `pi2 < 0,05` ở 66% pixel mask và `pi2 < 0,10` ở 99,7% (trung vị theo pose); chỉ **7/79 pose** có pixel `pi2 ≥ 0,20`. Độ nhìn thấy trung vị 0,16 độ lệch chuẩn nền; 80% pose dưới 0,5. Phần lớn pixel mask là tia chỉ cắt vài voxel tổn thương nên ảnh gần như không đổi.
- **Xem mắt 12 cặp (6 ca, bảng `mask_consolidation_sheet.png`):** mask nằm trong trường phổi, thiên về vùng đáy; không thấy lệch hình học hay nằm ngoài phổi. Chưa đủ 20 cặp theo điều kiện dừng (b): cần xem lại với `--sheet-n 24` và ghi tên người xem. Người xem là thành viên không phải bác sĩ (kiểm hình học, không xác nhận đông đặc thật).
- **Cách đọc:** Dice `source_val` thấp (S 0,175 so với Null-S 0,086) hợp với nhãn mờ, nhưng không loại trừ việc mô hình chỉ học vị trí vùng đáy hoặc khoảng cách miền DRR→VinDr. Không tách được ba nguyên nhân bằng dữ liệu hiện có.

## 8. Kết luận và quyết định
Theo mục 5; liên kết mục `D-xx` trong `docs/DECISIONS.md`.

**Kết luận (2026-12-11; theo mục 5, ngưỡng không đổi).**
- **Q1: không đạt.** "S chỉ vùng tổn thương" đòi pointing(S) − pointing(Null-S) > 0 với CI không chứa 0; thực tế −0,008 [−0,040; +0,024] (S 0,131, Null-S 0,139). Pointing 0,13–0,16 của S, J và S-dense (cao hơn mức ngẫu nhiên 0,021 và C-CAM 0,041) do **tiên nghiệm vị trí** (Null-S, mask hoán vị giữa ảnh, đạt như S), không do nội dung ảnh. Vì "S chỉ vùng tổn thương" không đạt nên "phân vùng có ích hơn CAM" không thể đạt dù S − C-CAM = +0,091.
- **Điều kiện dừng (a) và (c) kích hoạt.** (a) Dice `source_val` < 0,30 ở 12/12 run S; (c) pointing(Null-S) vượt mức ngẫu nhiên rõ (0,139 so với 0,021) nên nghi đường tắt vị trí. (b) chưa có xác nhận QC mắt ≥ 20 cặp ảnh/mask của nhóm. Theo mục 5 không thêm seed (3 → 5): thêm seed không giải quyết đường tắt vị trí.
- **Q2: không đọc.** Chỉ đọc khi Q1 đạt; ngoài ra C của T1 (0,615) chưa vượt cận trên B0 0,688 (điều kiện độc lập), nên các số của J chỉ nói về phát hiện: J có AUROC VinDr và NIH cao nhất trong bốn nhánh (0,605; NIH 0,615, PA 0,676), hơn Null-S rõ, nhưng không khác M1 (0,615; hiệu ghép cặp J − C −0,011 [−0,030; +0,008]; NIH nhi 0,639, PA 0,701 thấp hơn J một chút ở số trung bình, chưa ghép cặp) và không hơn Null-S về định vị. Thêm tác vụ phân đoạn không cải thiện phát hiện.
- **S-dense: không khác S về định vị** (S-dense − S +0,001 [−0,019; +0,021]), nên mật độ mask không giải thích được việc định vị yếu; AUROC phát hiện của S-dense hơn S nhẹ (VinDr +0,024, CI chứa 0; NIH trọng số +0,054) là mô tả.
- **Giới hạn:** 211 ảnh dương, hộp rất nhỏ (trung vị 1,6% diện tích), CI theo ảnh không tính dao động giữa run; Dice thấp có thể do mask ReX nhạt/mỏng (D64) chứ không phải lỗi huấn luyện, chưa phân biệt được. Chưa có đường cơ sở "vị trí cố định tốt nhất" (không dùng nội dung ảnh): Null-S đóng vai trò đó.
- **Quyết định đề xuất cho nhóm:** dừng nhánh phân vùng riêng (không hơn đường cơ sở vị trí), giữ CAM cho trình diễn, không đánh giá thêm J về định vị. Nếu muốn tiếp, đặc tả riêng cho (i) đường cơ sở vị trí cố định, (ii) mask rõ hơn hoặc nguồn có mask tổn thương chính xác hơn. Quyết định: nhóm; ghi nhận ở `docs/DECISIONS.md`.

**Sửa đổi 2026-12-01 (trước khi chạy):** B-center đổi thành vùng tròn cố định giữa ảnh (không học từ dữ liệu); [CHECK] (a) đã xác nhận; mục 6 cập nhật trạng thái mã.
**Bổ sung 2026-12-01 (trước khi chạy suite):** thêm chỉ số phụ enrichment (mục 4) và ghi kết quả kiểm mask/hộp vào mục 6; luật chính, ngưỡng mục 5 và các điều kiện dừng không đổi.
**Bổ sung 2026-12-01 (lần 2, trước khi chạy suite):** thêm nhánh phụ S-dense (mục 3 và 5, 12 run, tổng 48) theo quyết định của nhóm; `train_seg.py` dùng `SegDRR` thay `SourceDRR` (cùng ảnh và mask, nhanh hơn); luật chính, ngưỡng mục 5 và điều kiện dừng không đổi.

**Bổ sung 2026-12-02 (trước khi chạy suite): dừng sớm.** Mỗi run dừng khi chỉ tiêu chọn checkpoint (Dice@0,5 của `source_val`) không cải thiện **20 epoch liên tiếp** (`--patience 20`, mặc định trong suite); tối đa vẫn 60 epoch. Lý do: run `nall_f0` (seed 0) chọn epoch 2/60 và run N = 10 chọn epoch 16/60 theo `source_val`; thời gian đo được 54,2 s/epoch (N = tất cả) và 6,4 s/epoch (N = 10). Quỹ đạo đến lúc dừng giống hệt run 60 epoch (lịch cosine tính theo 60 epoch), nên checkpoint chọn chỉ khác khi có đỉnh muộn sau 20 epoch không cải thiện (ví dụ khi tốc độ học giảm cuối lịch). Quy tắc chọn, ngưỡng và điều kiện dừng của đặc tả không đổi. Các run đã chạy trước bổ sung (đủ 60 epoch, không dừng sớm) được giữ; `metrics.json` ghi `args.patience` (null nếu không dừng sớm) và `epochs_run`.


**Chốt T5 (2026-12-11).** Kết quả âm theo luật đăng ký: Q1 không đạt; nhánh phân vùng riêng không hơn đường cơ sở vị trí (Null-S). Không thêm seed. Nhánh J không cải thiện phát hiện (AUROC 0,605; J − C = −0,011 [−0,030; +0,008]), nên không có lý do giữ thêm đa nhiệm.

## 9. Nhánh phụ đề xuất: pilot mask `pi2 ≥ 0,05` (CHƯA CHẠY; chờ nhóm duyệt; viết 2026-12-11 sau khi thấy số)
Đây là phân tích phụ sau khi thấy số, không phải xác nhận. **Không** dùng T2 = 0,20 như DRR4Covid vì chỉ 7/79 pose còn pixel đạt (luật giữ pose sẽ loại ~91%).
- **Việc 0 (không GPU, vài phút):** `python scripts/diag/mask_check.py --sign consolidation --splits data/processed/source_splits/consolidation_Rm.yaml --drr-out data/processed/drr/consolidation --n-cases 40 --sheet-n 24 --t2 0.05 --tag _t2_005`. Ghi số pose còn lại, kích thước mask và độ nhìn thấy; xem mắt ≥ 20 cặp (đồng thời đóng dòng (b) ở trên). **Điều kiện tiếp tục:** ≥ 50% pose còn lại và độ nhìn thấy trung vị tăng rõ so với 0,16; nếu không thì đóng nhánh.
- **Việc 1 (GPU, chỉ khi qua việc 0):** `train_seg.py --arm s` và `--arm null_s` với `--mask-t2 0.05`, 4 fold × 1 seed (8 run), cùng cấu hình khác. Đổi T2 cũng đổi tập pose giữ, nên Null-S phải dùng cùng T2.
- **Tiêu chí viết trước:** pointing(S) − pointing(Null-S) > 0 với CI 95% (theo ảnh, ghép cặp) loại 0 **và** Dice `source_val` của S ≥ 0,30. Nếu không đạt: đóng hẳn nhánh phân vùng, không thử T2 khác.
- **Giới hạn:** 1 seed; kết quả đạt chỉ là gợi ý, muốn kết luận phải chạy 3 seed theo mục 5 với quy tắc mới đăng ký lại.

**Kết quả việc 0 (2026-12-11, `mask_consolidation_t2_005.json`, 40 ca, T2 = 0,05).** Giữ **62/80 pose** (77%; 18 pose bị loại vì dưới 25 pixel), mask trung vị 504 pixel (1,2% vết chiếu phổi); `pi2 < 0,10` vẫn ở 85% pixel mask (trung vị theo pose). **Độ nhìn thấy trung vị 0,163 (T2 = 0: 0,161); tỉ lệ pose dưới 0,5: 76% (T2 = 0: 80%).** Điều kiện tiếp tục "≥ 50% pose còn lại **và** độ nhìn thấy tăng rõ": phần thứ nhất đạt, phần thứ hai **không đạt**. **Theo luật viết trước: không chạy pilot, đóng nhánh phân vùng.** Lưu ý: chỉ số độ nhìn thấy so mask với toàn bộ nền thân sáng (kể cả trung thất, bụng), nên có thể thấp giả tạo với tổn thương nằm trong phổi (nhiều giá trị âm); kết luận trên dựa chủ yếu vào việc mask không dày lên khi nâng T2, không dựa riêng vào chỉ số này. Xem mắt 24 cặp của bảng T2 = 0,05 (ảnh thu nhỏ, do trợ lý Claude xem, **chưa thay cho người xem được nhóm chỉ định**): mask nằm trong trường phổi, không thấy lệch hay nằm ngoài lồng ngực; vì mask T2 = 0,05 là tập con của mask T2 = 0 nên không mâu thuẫn với 12 cặp đã xem ở 7b. Dòng (b) vẫn cần một thành viên ghi tên và số cặp đã xem (≥ 20).
