# Đặc tả thí nghiệm: P1-M5A thích nghi miền LMMD, DRR người lớn → X-quang thật người lớn (NIH), đông đặc

Ngày viết: 2026-12-13  Người viết: Vinh  Người duyệt: ___  Ngày duyệt: ___  Người chạy: ___
Trạng thái: **nháp, chờ duyệt TRƯỚC khi chạy bước 1**
Mã: `configs/suites/p1_m5_adult.yaml`, `scripts/train_cls.py --nih-target`, `src/drr_pipeline/{nih_target,m5_adult}.py`, `scripts/summarize_m5_adult.py`, `tests/test_m5_adult.py`.
Quan hệ với `P1-LMMD-m5-v2.md` (đích VinDr-PCXR): spec đó giữ nguyên và chưa chạy. Spec này là thí nghiệm riêng, đích khác, luật đọc riêng.

## 1. Câu hỏi
Khi nguồn (DRR từ CT) và đích (X-quang thật) **đều là người lớn**, thêm LMMD có tăng AUROC trên X-quang thật so với M1 chỉ học DRR không, và phần tăng đến từ LMMD hay từ việc ảnh đích đi qua BatchNorm?

**Vì sao đích là người lớn.** Nhóm không có DRR trẻ em. Với đích VinDr-PCXR, khác biệt DRR/X-quang thật lẫn với khác biệt người lớn/trẻ em, và M1 chỉ đạt 0,615, dưới B0 0,688. Cặp người lớn → người lớn giảm yếu tố tuổi, nên phù hợp hơn để kiểm thích nghi miền.

**Công bố trước (bắt buộc ghi trong báo cáo).** Thí nghiệm này được đặt ra **sau khi đã thấy** kết quả T6 (2026-12-13) trên chính tập NIH người lớn này. Đây là thí nghiệm bổ sung. Chưa có kết quả M5/M5c nào trên đích này khi viết luật đọc ở mục 5. Kết quả chỉ nói về người lớn, không suy ra cho trẻ em.

**Số đã biết trước khi viết luật** (12 run M1 gốc của T1, checkpoint `source_val`, TB AUROC theo run):

| | M1 | B0 metadata | Null | M1 − B0 [CI 95%] |
|---|---|---|---|---|
| Chỉ PA | 0,780 | 0,500 | 0,529 | +0,281 [0,222; 0,337] |
| Gộp, không trọng số | 0,795 | 0,710 | 0,572 | +0,085 [0,052; 0,118] |

Ở bảng gộp, metadata đã đạt 0,710 (ảnh dương có tỉ lệ AP cao hơn ảnh âm: 65 % so với 23 %). Vì vậy chỉ số chính là **chỉ PA**.

## 2. Dữ liệu
- **Nguồn:** DRR đông đặc như M1 của T1: `source_splits/consolidation_Rm.yaml` (4 fold CT theo bệnh nhân), profile `moderate`, view `ap`, mọi CT.
- **Đích:** `data/processed/nih_adults/`, mẫu của T6 (seed 0, cố định): 2.438 ảnh, 1.596 bệnh nhân ≥ 18 tuổi, 652 ảnh dương (229 PA) và 1.786 ảnh âm (1.375 PA). NIH ChestX-ray14, CC0.
- **Cross-fit đích:** 5 fold theo bệnh nhân (cột `fold` của manifest). Với fold đích t, mô hình thích nghi trên ảnh **không nhãn** của 4 fold kia và chấm fold t. Nhãn của pool không được nạp vào chương trình.
- **Ghép fold:** fold đích t dùng fold CT giữ ra t mod 4. M1 không dùng ảnh đích nên mỗi run M1 chấm mọi ảnh, khi so chỉ lấy fold đích tương ứng.
- **KHÔNG cần VinDr-PCXR**, nên người chạy không cần DUA của PhysioNet.

Kiểm tệp trước khi chạy (sha256):

| Tệp | sha256 |
|---|---|
| `nih_adults/manifest.csv` | `18c3e02a956d46cc97abadc6983beb6b47e673865c5325e671be4fc0b9a7fb20` |
| `nih_adults/x256.npz` | `6b46715e5e73fb19bd679b06930c1aff0b41055ecb1ef609628c51b491f1f257` |
| `source_splits/consolidation_Rm.yaml` | `scripts/verify_splits.py` phải in "khớp" ở dòng tệp này (các tệp khác báo THIẾU là bình thường) |
| `drr/consolidation/imgcache/moderate/ap/505884cbe5dd/` | 1.044 tệp `.npz`, khoảng 2 GB |

## 3. Cấu hình (57 run, cố định, không dò siêu tham số)
| Nhánh | Biến thể trong suite | Run | Vai trò |
|---|---|---|---|
| M1 | `m1_f0..3` | 12 | chỉ học DRR; chạy lại để cùng số epoch với M5 |
| M5 | `m5_t0..4` | 15 | LMMD, γ = 1 |
| M5c | `m5c_t0..4` | 15 | γ = 0: ảnh đích đi qua BatchNorm, không có LMMD |
| Null M5 | `null_m5_t0..4` | 15 | M5 với nhãn DRR bị xáo |

Chung: ResNet-18 ImageNet, batch 32, AdamW lr 1e-4, wd 1e-4, cosine, 3 seed (0, 1, 2), **đúng 30 epoch, không dừng sớm**. LMMD trên đặc trưng 512-d theo lớp, nhãn giả mềm do mô hình tự sinh; λ = 0 ở epoch 0–10 rồi tăng theo γ·(2/(1+e^(−10p)) − 1).

**Lệch PROTOCOL mục 4 (có chủ đích, đăng ký trước):** kết quả chính đọc ở **epoch cuối**, không theo `source_val`. Lý do: `source_val` không thấy ảnh đích, và 20 run M1 của T1 phần lớn chọn epoch 0–2, trước khi LMMD bật; chọn theo `source_val` thì M5 có thể là mô hình chưa được thích nghi. Bảng theo `source_val` được báo kèm. Không dùng nhãn đích để chọn checkpoint ở cả hai cách.

## 4. Trình tự và cổng dừng
| Bước | Chạy | Run | Điều kiện sang bước sau |
|---|---|---|---|
| 0 | smoke M5 | 1 | Chạy hết, `lmmd` > 0 và hữu hạn ở epoch cuối. Số AUROC của smoke không dùng. |
| 1 | M1 | 12 | AUROC PA ≥ **0,65** và cận dưới CI của (M1 − B0) > 0. Không đạt: **dừng**, không chạy M5. |
| 2 | M5 | 15 | "Không có hiệu quả" hoặc "có hại" (mục 5): **dừng**, đó là kết luận cuối. Còn lại: sang bước 3. |
| 3 | M5c và null M5 | 30 | Đọc kết luận đầy đủ. |

Chạy xong mỗi bước thì chạy `summarize_m5_adult.py`. Không dừng vì lý do "số chưa đẹp". Không đọc một nhánh khi chưa đủ run. Giữ cùng một commit qua các bước; đổi mã giữa chừng thì ghi lại và chạy lại run bị ảnh hưởng.

## 5. Chỉ số và cách đọc (đăng ký trước; cài trong `m5_adult.verdict`, không chỉnh tay)
**Chỉ số chính:** AUROC chỉ PA, tính **trong từng fold đích** rồi lấy trung bình 15 ô (5 fold × 3 seed). Không gộp điểm của các mô hình khác nhau vào một AUROC, vì thang điểm mỗi mô hình khác nhau. Do đó số M1 ở đây có thể lệch nhẹ so với bảng mục 1.
**CI 95%:** bootstrap 1.000 lần theo bệnh nhân trong từng fold đích, cùng mẫu cho mọi nhánh. Báo thêm SD giữa các ô.
**Phụ (mô tả):** gộp có trọng số tư thế; checkpoint `source_val`; tỉ lệ nhãn giả dương ở epoch cuối.

Δ = M5 − M1. Áp dụng theo thứ tự:
1. **Không có hiệu quả:** CI của Δ nằm trong (−0,03; +0,03).
2. **Có hại:** Δ ≤ −0,03 và cận trên CI < 0.
3. **Không đọc:** AUROC PA của null M5 > 0,60.
4. **Có hiệu quả** khi đủ cả bốn: Δ ≥ +0,03; cận dưới CI của Δ > 0; Δ ≥ +0,03 ở ≥ 3/4 fold CT nguồn; cận dưới CI của (M5 − null M5) > 0.
   - **LMMD là nguyên nhân** nếu thêm cận dưới CI của (M5 − M5c) > 0.
   - Nếu không: "có hiệu quả, chưa tách được LMMD khỏi BatchNorm".
5. **Không kết luận:** còn lại. Không thêm seed, không đổi ngưỡng.

Thiếu bước 3 thì không được tuyên bố "có hiệu quả".

## 6. Rủi ro và giới hạn phải ghi trong báo cáo
- Nhãn NIH do máy rút từ báo cáo; "Consolidation" dễ lẫn với Infiltration/Pneumonia.
- Pool đích là mẫu có chủ đích (27 % dương, chỉ gồm ảnh đông đặc và No Finding). Ảnh đích ngoài thực tế có tỉ lệ dương thấp hơn và có bệnh khác, nên kết quả có thể lạc quan.
- "Cùng người lớn" chỉ giảm khác biệt tuổi. CT-RATE và NIH vẫn khác bệnh viện, quần thể, thiết bị và cách gán nhãn, nên Δ không đo riêng khoảng cách DRR/X-quang.
- Pool gồm cả AP và PA; LMMD có thể căn theo tư thế. Vì vậy đọc chính ở PA.
- Nhãn giả sụp (< 0,02 hoặc > 0,98) ở đa số run M5: báo kèm kết luận.
- Chưa mô phỏng độ mạnh thống kê; hiệu ứng nhỏ có thể ra "không kết luận".
- CI theo bệnh nhân không gồm dao động giữa các lần huấn luyện; xem thêm SD giữa ô.

## 7. Hướng dẫn chạy cho người tiếp nhận
**Chi phí ước tính:** ≥ 26 giờ GPU L4 nếu chạy đủ 57 run (ngoại suy từ 54 s/epoch của M1). M5 chưa đo trên GPU và có thể chậm hơn; đo bằng smoke rồi ghi vào mục 8.

### 7.1. Chuẩn bị
1. Lấy mã: `git fetch` rồi `git switch final-runs-adult` và `git pull`.
2. Nhận từ Vinh gói dữ liệu `m5_adult_data.zip` (~2,1 GB), giải nén tại gốc repo để có đúng các đường dẫn ở mục 2. Ảnh DRR dẫn xuất từ CT-RATE: **chỉ chuyển trực tiếp trong nhóm, không đăng công khai** (`docs/DRR_SHARING.md`).
3. Kiểm sha256 theo mục 2, chạy `python -m pytest -q tests/test_m5_adult.py`.
4. Dùng tài khoản Modal của người chạy. Không dùng chung Volume của Vinh nếu chưa ký DUA, vì Volume đó có ảnh VinDr-PCXR.

PowerShell, tại gốc repo, trong môi trường Python của dự án đã cài `modal` và đăng nhập (`modal setup`):
```powershell
$env:PYTHONUTF8 = "1"
modal volume create cxr-drr-data        # bỏ qua nếu đã có
modal volume create cxr-drr-outputs     # bỏ qua nếu đã có
modal volume put cxr-drr-data data/processed/source_splits/consolidation_Rm.yaml processed/source_splits/consolidation_Rm.yaml
modal volume put cxr-drr-data data/processed/nih_adults/manifest.csv processed/nih_adults/manifest.csv
modal volume put cxr-drr-data data/processed/nih_adults/x256.npz processed/nih_adults/x256.npz
modal volume put cxr-drr-data data/processed/drr/consolidation/imgcache/moderate/ap/505884cbe5dd processed/drr/consolidation/imgcache/moderate/ap/505884cbe5dd
```

### 7.2. Chạy theo bước
```powershell
$S = "configs/suites/p1_m5_adult.yaml"
modal run cloud/modal_suite.py::suite --suite-file $S --dry-run          # phải in 57 run
modal run cloud/modal_suite.py::smoke --suite-file $S --only m5_t0       # bước 0

# bước 1
modal run --detach cloud/modal_suite.py::suite --suite-file $S --only "m1_f0,m1_f1,m1_f2,m1_f3"
modal volume get cxr-drr-outputs p1_m5_adult outputs/ --force
python scripts/summarize_m5_adult.py

# bước 2: chỉ khi cổng bước 1 ĐẠT
modal run --detach cloud/modal_suite.py::suite --suite-file $S --only "m5_t0,m5_t1,m5_t2,m5_t3,m5_t4"
modal volume get cxr-drr-outputs p1_m5_adult outputs/ --force
python scripts/summarize_m5_adult.py

# bước 3: chỉ khi bảng tổng hợp báo "chưa hoàn tất: cần bước 3"
modal run --detach cloud/modal_suite.py::suite --suite-file $S --only "m5c_t0,m5c_t1,m5c_t2,m5c_t3,m5c_t4,null_m5_t0,null_m5_t1,null_m5_t2,null_m5_t3,null_m5_t4"
modal volume get cxr-drr-outputs p1_m5_adult outputs/ --force
python scripts/summarize_m5_adult.py
```
- Đợi app trên Modal chạy xong rồi mới `volume get`.
- Bị ngắt thì gọi lại đúng lệnh: run đã xong được bỏ qua, run dở chạy tiếp từ `resume.pt`.
- Có GPU riêng thì thay lệnh `modal run` bằng `python scripts/run_suite.py configs/suites/p1_m5_adult.yaml --only m1_f0 m1_f1 m1_f2 m1_f3 --out-root outputs/p1_m5_adult` (tương tự cho các bước sau).

### 7.3. Bàn giao lại
Gửi cho nhóm `outputs/p1_m5_adult` (trừ `resume.pt`), gồm `_summary.md`, `_summary.json`, `metrics.json`, hai tệp dự đoán và `run_info.json` của từng run. Giữ `best.pt` và `last.pt` cho tới khi nộp báo cáo. Điền mục 8 và 9 rồi commit.

### 7.4. Tình trạng kiểm mã (2026-12-13)
- Test của phần mới đạt: chia fold không rò bệnh nhân, pool không có nhãn, ghép fold của suite, luật đọc, tổng hợp đủ và thiếu nhánh.
- `--dry-run` trên Modal in đúng 57 run.
- Chạy thử M5 trên CPU với dữ liệu thật rút gọn (24 CT, 3 epoch) đi hết quy trình, LMMD bật và hữu hạn, không cần thư mục VinDr.
- **Chưa chạy trên GPU**: smoke ở bước 0 là bắt buộc.

## 8. Kết quả (điền sau khi chạy)
Commit: `d60bbc3` (chạy trên Kaggle)  GPU: `Kaggle T4 x2` (song song 2 shard)  Giây/epoch M1 / M5: `37,6` / `58,5` (M5c `48,1`, nullM5 `60,6`)  Bước đã chạy: `0–3, đủ 57 run`

Chạy đủ 57 run (2026-12-13 đến 2026-12-14), đúng 30 epoch mỗi run, không sửa mã hay ngưỡng sau khi thấy số. Báo cáo máy sinh tại `outputs/p1_m5_adult/_summary.md` và `_summary.json`. Lưu ý: chạy bằng `scripts/run_suite.py` trên Kaggle nên mỗi run có `metrics.json`, `predictions_test.csv`, `predictions_test_last.csv`, `best.pt`, `last.pt` (không có `run_info.json` như `modal_suite.py`). Số ô đã có: M1 15 (từ 12 run), M5 15, M5c 15, nullM5 15.

**Chính: chỉ PA, epoch cuối**

| nhánh | AUROC [CI 95%] | SD giữa ô |
|---|---|---|
| M1 | 0,741 [0,700; 0,773] | 0,057 |
| M5c | 0,773 [0,737; 0,806] | 0,050 |
| M5 | 0,744 [0,706; 0,778] | 0,046 |
| nullM5 | 0,503 [0,482; 0,525] | 0,049 |
| B0 | 0,502 [0,455; 0,548] | - |

- M1 − B0: +0,239 [+0,180; +0,293] (cổng bước 1 ĐẠT: M1 = 0,741 ≥ 0,65 và cận dưới CI = +0,180 > 0)
- M5 − M1: +0,003 [−0,024; +0,031]
- M5c − M1: +0,032 [+0,016; +0,049]
- M5 − M5c: −0,029 [−0,050; −0,006]
- M5 − nullM5: +0,241 [+0,195; +0,280]
- Δ(M5 − M1) theo fold CT nguồn: 0: +0,004, 1: −0,010, 2: −0,032, 3: +0,051 (1/4 fold ≥ +0,03)

**Phụ: gộp, trọng số tư thế, epoch cuối**

| nhánh | AUROC [CI 95%] | SD giữa ô |
|---|---|---|
| M1 | 0,690 [0,663; 0,718] | 0,042 |
| M5c | 0,719 [0,692; 0,748] | 0,037 |
| M5 | 0,667 [0,643; 0,692] | 0,046 |
| nullM5 | 0,495 [0,479; 0,511] | 0,030 |
| B0 | 0,506 [0,482; 0,531] | - |

- M1 − B0: +0,184 [+0,147; +0,220]
- M5 − M1: −0,023 [−0,049; +0,003]
- M5c − M1: +0,029 [+0,013; +0,043]
- M5 − M5c: −0,052 [−0,074; −0,028]
- M5 − nullM5: +0,171 [+0,143; +0,201]
- Δ(M5 − M1) theo fold CT nguồn: 0: −0,031, 1: −0,007, 2: −0,031, 3: −0,016

**Phụ: chỉ PA, checkpoint `source_val`**

| nhánh | AUROC [CI 95%] | SD giữa ô |
|---|---|---|
| M1 | 0,780 [0,744; 0,811] | 0,052 |
| M5c | 0,780 [0,741; 0,810] | 0,047 |
| M5 | 0,787 [0,751; 0,817] | 0,054 |
| nullM5 | 0,563 [0,539; 0,586] | 0,081 |
| B0 | 0,502 [0,455; 0,548] | - |

- M1 − B0: +0,278 [+0,220; +0,333]
- M5 − M1: +0,007 [−0,012; +0,026]
- M5c − M1: −0,000 [−0,018; +0,018]
- M5 − M5c: +0,007 [−0,005; +0,020]
- M5 − nullM5: +0,224 [+0,183; +0,260]
- Δ(M5 − M1) theo fold CT nguồn: 0: −0,007, 1: +0,014, 2: −0,040, 3: +0,075

Nhãn giả dương ở epoch cuối (không nhánh nào bị sụp < 0,02 hoặc > 0,98):
- M5: TB `0,501`, từ `0,490` đến `0,506`; `0/15` run bị sụp.
- nullM5: TB `0,496`, từ `0,494` đến `0,498`; `0/15` run bị sụp.

## 9. Kết luận và quyết định
Theo luật mục 5 (`m5_adult.verdict`, chỉ PA, epoch cuối): **không kết luận**.
- Cổng bước 1 đạt (`M1 = 0,741 ≥ 0,65`, `M1 − B0 = +0,239 [+0,180; +0,293]`), `nullM5 = 0,503 ≤ 0,60` nên kết quả hợp lệ để đọc.
- `Δ(M5 − M1) = +0,003 [−0,024; +0,031]`: cận trên CI (+0,03065) vượt nhẹ ngưỡng `+0,03` nên không rơi vào mục 1 ("không có hiệu quả", cần CI nằm trọn trong `(−0,03; +0,03)`), nhưng điểm ước lượng gần `0`, cận dưới `< 0`, và chỉ `1/4` fold CT nguồn có `Δ ≥ +0,03` nên không đạt mục 4 ("có hiệu quả"). Do đó kết luận chính thức theo quy tắc đăng ký là **không kết luận**.
- Mô tả (từ các nhánh đối chứng đã chạy): nhánh chỉ cho ảnh đích qua BatchNorm không có LMMD (**M5c**, `γ = 0`) đạt `0,773` (`M5c − M1 = +0,032 [+0,016; +0,049]`), trong khi bật LMMD lại thấp hơn M5c (`M5 − M5c = −0,029 [−0,050; −0,006]`; ở bảng phụ trọng số tư thế `M5 − M5c = −0,052 [−0,074; −0,028]`). Ở epoch cuối của M5 không ghi nhận sụp nhãn giả (`0/15`). Trên cặp dữ liệu người lớn → người lớn này, chưa có bằng chứng LMMD giúp cải thiện vượt M1, và phần tăng ở epoch cuối xuất hiện khi cập nhật BatchNorm (`M5c`) chứ không đến từ thành phần LMMD.

Giới hạn phải ghi trong báo cáo (theo mục 6):
1. Kết quả chỉ nói về **người lớn** (thí nghiệm bổ sung đặt ra sau khi thấy kết quả T6), không suy ra cho đích trẻ em (VinDr-PCXR).
2. Nhãn NIH do máy rút từ báo cáo (nhiễu, dễ lẫn với Infiltration/Pneumonia); pool đích là mẫu có chủ đích (27 % dương, chỉ gồm đông đặc và No Finding), nên hiệu năng tuyệt đối có thể lạc quan hơn thực tế.
3. CT-RATE và NIH vẫn khác bệnh viện, quần thể, thiết bị và cách gán nhãn, nên Δ không đo riêng khoảng cách DRR/X-quang.
4. CI 95% bootstrap theo bệnh nhân trong từng fold đích, chưa gồm dao động giữa các lần huấn luyện (SD giữa ô của các nhánh là `0,046`–`0,057`).
5. Thực thi trên **Kaggle T4 x2** (2 shard song song, commit `d60bbc3`).
Ghi vào `docs/DECISIONS.md` (D71).
