# Đặc tả thí nghiệm: P1-X1 ba phép kiểm bổ sung (đối chứng NIH nhi, đặc hiệu dấu hiệu, che hộp)

Ngày viết: 2026-12-14  Người viết: đề xuất cho nhóm  Người duyệt: ___ (điền tên và ngày; TS. Sách duyệt: ___)  Trạng thái: **nháp**, chờ nhóm duyệt TRƯỚC khi chạy; mã đã viết (mục 5), chưa có số X1.
**Cả ba phép kiểm chọn SAU KHI thấy số T1, T3, R1, K1; không có run huấn luyện mới và không đổi kết luận đã đăng ký của T1/T3.** Luật đọc ở mục 2–4 viết trước khi chạy và không đổi sau khi thấy số.
Mục đích chung: làm chặt mạch "DRR → M1 cho tín hiệu gì, từ đâu" bằng ba câu hỏi rẻ, trả lời bằng checkpoint và điểm đã có.

## 1. Dữ liệu và điều kiện chung
- NIH nhi (tuổi < 18; `data/processed/nih_peds/manifest.csv`, fold chia theo bệnh nhân, seed 0): nhãn máy, một ảnh = một dòng; dương / âm ("No Finding" duy nhất) / other theo từng dấu hiệu.
- AUROC NIH nhi luôn **trọng số tư thế** (như T1/T3, `nih_eval.view_weights`); CI 95% bootstrap theo bệnh nhân (1.000 lần), lấy lại trọng số trong từng lần. Nhóm dương có < 30 bệnh nhân thì "không kết luận".
- Model M1 = 12 run N = tất cả (fold nguồn 0–3 × seed 0–2), checkpoint T1 gốc (đông đặc) và run T3 (tràn dịch); điểm là trung bình logit qua 12 run.
- Không dùng nhãn VinDr ở X1a, X1b. X1c dùng VinDr-PCXR (DUA: máy đã ký hoặc Volume Modal đã ghi ở `ACCESS_REGISTER.md`).

## 2. X1a: đối chứng cho M1 trên NIH nhi (T3 tràn dịch; T1 đông đặc)
**Câu hỏi.** (i) M1 có tách được ca dương khỏi âm ngoài những gì metadata (tuổi, giới, tư thế) đã cho không (lặp lại phân tích `m1-stack` của VinDr trên NIH nhi)? (ii) Một probe tuyến tính trên đặc trưng ImageNet đóng băng, CÓ nhãn NIH ngoài-fold, đạt bao nhiêu (mốc độ khó, không phải đối thủ cùng điều kiện: M1 không dùng nhãn NIH nào)?
**Cột (cross-fit theo `fold` của manifest, logistic L2 C = 1, chuẩn hoá):** M1 (TB logit 12 run), META = [tuổi, tuổi², nữ, AP], STACK = META + M1, STACK_perm = META + M1 hoán vị (đối chứng), PROBE (ImageNet GAP 512-d), PROBE+META. Đặc trưng: `outputs/nih_feats/resnet18_in_peds.npz` (`extract_nih_feats.py`, đã có từ T6).
**Luật đọc (đăng ký trước), cho từng dấu hiệu:**
- **M1 bổ sung cho metadata** khi Δ(STACK − META) có cận dưới CI > 0 và |Δ(STACK_perm − META)| < 0,02.
- **M1 không bổ sung cho metadata** khi cận trên CI của Δ(STACK − META) < +0,02 (và đối chứng hoán vị |Δ| < 0,02).
- **Không đọc** khi |Δ(STACK_perm − META)| ≥ 0,02 (đối chứng lệch: kiểm lỗi). **Không kết luận** các trường hợp còn lại hoặc < 30 bệnh nhân dương.
- Probe (mô tả, không ngưỡng): báo Δ(M1 − PROBE) và nói "M1 hơn / probe hơn / không tách được" theo CI. Nếu probe ≥ M1 thì M1 chưa vượt mức đặc trưng ImageNet chung với nhãn đích; vẫn không đổi kết luận T1/T3.
**Lưu ý đọc:** AUROC trọng số tư thế của META ≈ 0,5 theo cấu tạo; STACK có thể dùng tư thế để hiệu chỉnh điểm M1.

## 3. X1b: đặc hiệu giữa tràn dịch và đông đặc (NIH nhi)
**Câu hỏi.** Mô hình M1 của một dấu hiệu có tách ca dương dấu hiệu đó khỏi ca dương dấu hiệu kia (cùng bộ ảnh, cùng tư thế) không, hay chỉ phân biệt "có bệnh" với "không có bệnh"?
**Thiết kế.** Hai bộ 12 run (T3 tràn dịch; T1 đông đặc N = tất cả) cùng chấm mọi ảnh NIH nhi thuộc ba nhóm: A-only (dương tràn dịch, không dương đông đặc), B-only (dương đông đặc, không dương tràn dịch), normal ("No Finding" cho cả hai). Số đo chính: AUROC trọng số tư thế (A-only so với B-only) của từng mô hình; mô tả: A-only so với normal, B-only so với normal.
**Luật đọc:** **đặc hiệu (cả hai hướng)** khi mô hình tràn dịch có cận dưới CI > 0,5 và mô hình đông đặc có cận trên CI < 0,5 (điểm của nó cao ở B-only); **đặc hiệu một chiều** khi chỉ một điều kiện đạt; **không đặc hiệu** khi cả hai không đạt; **không kết luận** khi A-only hoặc B-only < 30 bệnh nhân.
Ghi chú: chỉ nói về hai dấu hiệu này trong NIH nhi; ca dương cả hai dấu hiệu bị loại khỏi A-only/B-only.

## 4. X1c: che hộp tổn thương trên VinDr-PCXR (đông đặc)
**Câu hỏi.** Điểm của M1 có giảm khi che đúng vùng tổn thương nhiều hơn khi che vùng cùng kích cỡ lấy từ ảnh khác? Dùng `scripts/diag/occlusion.py` (đã có; tập test VinDr, ảnh dương có hộp "airspace"; vùng che = xám trung vị) cho 12 run M1 và 12 run null.
**Số đo mỗi run:** chênh trung bình (tụt logit khi che hộp thật − tụt logit khi che hộp hoán đổi), CI 95% theo ảnh. Run "thoả" khi chênh > 0 và cận dưới CI > 0. Mô tả: chênh so với hộp ngẫu nhiên; AUROC khi che 35% dưới / trên.
**Luật đọc (đăng ký trước):** **điểm dựa vào vùng tổn thương** khi ≥ 9/12 run M1 thoả và ≤ 3/12 run null thoả; **không dựa** khi ≤ 3/12 run M1 thoả; **không kết luận** các trường hợp còn lại (gồm null cũng thoả: đường tắt nằm ở chỗ khác); **chưa đủ run** khi < 12 run M1. Ít ảnh có hộp (< 30): không kết luận.
Giới hạn: che hộp tạo hình lạ; chỉ tập test có hộp; nhãn một bác sĩ.

## 5. Mã và lệnh
`src/drr_pipeline/xcheck.py` (numpy), `scripts/diag/x1a_controls.py`, `x1b_cross_sign.py`, `x1c_occlusion_agg.py` (gọi qua `scripts/diagnose.py x1a|x1b|x1c`), `tests/test_xcheck.py`. Đầu ra ở `outputs/x1/`.
```powershell
# X1a (CPU, vài phút; cần điểm NIH đã chấm bằng eval_nih.py và đặc trưng ImageNet)
& $PY scripts/extract_nih_feats.py --manifest data/processed/nih_peds/manifest.csv --cache data/processed/nih_peds/x256.npz --out outputs/nih_feats/resnet18_in_peds.npz   # nếu chưa có
& $PY scripts/diagnose.py x1a --sign pleural_effusion --out-root outputs/p1_t3 --nih-dir outputs/nih/pleural_effusion
& $PY scripts/diagnose.py x1a --sign consolidation --out-root outputs/p1_t1 --nih-dir outputs/nih/consolidation
# X1b (GPU nên dùng; chấm 24 run x khoảng 4.000 ảnh, vài phút; rồi phân tích)
& $PY scripts/diagnose.py x1b --a-root outputs/p1_t3 --b-root outputs/p1_t1
# X1c (GPU; VinDr, DUA): che hộp từng run rồi gộp
$runs = & $PY scripts/diagnose.py x1c --out-root outputs/p1_t1 --runs-list
& $PY scripts/diagnose.py occlusion --out-root outputs/p1_t1 --runs $runs.Split(' ')
& $PY scripts/diagnose.py x1c --out-root outputs/p1_t1
```
Cần trước X1a/X1b: điểm NIH của run đã có (`outputs/nih/...`) và checkpoint `best.pt` của T3 và T1 gốc; X1b dùng cache `data/processed/nih_peds/x256.npz`.

## 6. Việc trước khi chạy
1. Nhóm và TS. Sách duyệt luật mục 2–4; ghi tên và ngày ở dòng đầu.
2. Kiểm có đủ 12 run M1 (T1) và 12 run T3 với `best.pt` và điểm NIH.
3. Chạy theo mục 5; điền mục 7–8 và `docs/DECISIONS.md`.

## 7. Kết quả (chạy 2026-12-14, chỉ dùng 12 run M1 đã đăng ký, seed 0–2; `outputs/x1/`)
Lần chạy đầu dùng nhầm 20 run (T1 còn seed 3–4 chạy thêm), nên kết quả X1a đông đặc, X1b và X1c đã chạy lại với đúng 12 run (cờ `--seeds`); số dưới đây là của lần chạy lại.

**X1a (NIH nhi, AUROC trọng số tư thế, 12 run, CI theo bệnh nhân).**

| cột | tràn dịch (453 ảnh dương, 139 bn) | đông đặc (278 ảnh dương, 115 bn) |
|---|---|---|
| M1 (TB logit 12 run) | 0,742 [0,701; 0,779] | 0,668 [0,618; 0,712] |
| META | 0,514 [0,480; 0,547] | 0,468 [0,428; 0,509] |
| STACK | 0,719 [0,680; 0,761] | 0,609 [0,564; 0,650] |
| STACK_perm | 0,514 [0,480; 0,547] | 0,471 [0,432; 0,510] |
| PROBE (ImageNet đóng băng, có nhãn NIH) | 0,711 [0,675; 0,745] | 0,636 [0,600; 0,672] |
| PROBE+META | 0,710 [0,673; 0,745] | 0,633 [0,597; 0,671] |

Δ(STACK − META): +0,204 [+0,163; +0,245] và +0,141 [+0,092; +0,192]; Δ(STACK_perm − META): −0,000 [−0,002; +0,002] và +0,003 [−0,008; +0,014]; Δ(M1 − PROBE): +0,031 [−0,011; +0,074] và +0,032 [−0,009; +0,072]. AUROC TB từng run M1 (không gộp): 0,684 và 0,639.

**X1b (NIH nhi, 12 run mỗi mô hình).** A-only (dương tràn dịch, không dương đông đặc) 392 ảnh / 135 bn; B-only 217 / 108; normal 3.049 / 1.345.

| mô hình | A-only so với B-only [CI] | A-only so với normal | B-only so với normal |
|---|---|---|---|
| tràn dịch | 0,637 [0,574; 0,700] | 0,745 [0,707; 0,779] | 0,606 [0,553; 0,656] |
| đông đặc | 0,638 [0,571; 0,702] | 0,784 [0,748; 0,818] | 0,663 [0,616; 0,707] |

**X1c (VinDr-PCXR test; 72 ảnh dương có hộp; 12 run M1 và 12 run null).** Run thoả: M1 9/12, null 1/12; chênh (hộp thật − hộp hoán đổi) TB +0,275 logit (SD giữa run 0,210) cho M1 và +0,003 (0,010) cho null; hộp thật − hộp ngẫu nhiên +0,179 và −0,006; AUROC gốc − AUROC khi che 35% dưới / trên: −0,045 / +0,047 (M1), −0,004 / +0,007 (null).

## 8. Kết luận và quyết định
Theo mục 2–4; mọi con số ghi là "sau khi thấy số T1/T3/R1/K1". Không đổi kết luận đã đăng ký của T1, T3.
- **X1a: M1 bổ sung cho metadata** (cả hai dấu hiệu; đối chứng hoán vị ≈ 0). Cần đọc đúng: với trọng số tư thế, META ≈ 0,5 theo cấu tạo, nên phép kiểm này gần như chỉ nói M1 > 0,5 (T3 đã cho thấy qua null); STACK còn thấp hơn M1 một mình. Mốc có ích hơn là probe: M1 gộp 12 run không tách được khỏi probe ImageNet có nhãn NIH (Δ ≈ +0,03, CI chứa 0), còn M1 từng run (0,684; 0,639) không hơn probe (0,711; 0,636). Kết luận: M1, không dùng nhãn NIH nào, đạt mức tương đương một probe ImageNet có nhãn NIH; không hơn. Không đổi "chưa chứng minh" của T3 và "không đạt cổng" của T1.
- **X1b: theo luật, "đặc hiệu một chiều"** (mô hình tràn dịch tách A-only khỏi B-only với cận dưới 0,574 > 0,5; mô hình đông đặc không đạt hướng ngược lại). Mô tả (sau khi thấy số, không phải luật): hai mô hình cho cùng một kiểu xếp hạng (0,637 và 0,638), cả hai đều xếp ca tràn dịch cao hơn ca đông đặc và cho ca tràn dịch điểm cao hơn so với normal (0,745 và 0,784) hơn ca đông đặc (0,606 và 0,663). Nghĩa là không có bằng chứng điểm theo dấu hiệu: cả hai gần như một bộ phát hiện "bất thường ngực" nghiêng về tràn dịch; không nên phát biểu M1 phân biệt được hai dấu hiệu.
- **X1c: theo luật, "điểm dựa vào vùng tổn thương"** (M1 9/12 = đúng ngưỡng tối thiểu, null 1/12). Đọc thận trọng: ngưỡng đạt sát biên; chỉ 72 ảnh dương có hộp; chênh M1 +0,275 logit so với null +0,003 là khác biệt rõ nhưng dao động giữa run lớn (SD 0,21); che 35% phía dưới còn làm AUROC TĂNG 0,045 và che phía trên làm giảm 0,047 (mô tả: điểm phụ thuộc vùng trên/giữa phổi hơn vùng đáy). Chỉ nói "một phần điểm dựa vào vùng tổn thương trên VinDr", không nói đã định vị đúng.
- **Tổng hợp.** M1 mang tín hiệu thật (thắng null, bổ sung cho metadata, một phần dựa vào vùng tổn thương) nhưng không đặc hiệu theo dấu hiệu và không hơn một probe ImageNet có nhãn đích; khớp với T1 (không đạt cổng B0) và K2 (giá trị khởi tạo không riêng DRR). Ghi vào `docs/DECISIONS.md` (D70).
