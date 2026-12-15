# Đặc tả thí nghiệm: P1-K3 (a) ensemble P-K + A-K (a gốc và a2 công bằng), (b) khởi tạo Null-R1 (đông đặc, VinDr-PCXR)

Ngày viết: 2026-12-14  Người viết: đề xuất cho nhóm  Người duyệt: ___ (điền tên và ngày; TS. Sách duyệt: ___)  Trạng thái: K3a gốc, K3b và K3a2 đã chạy 2026-12-15 (mục 7). K3a2 (mục 2b) là bản thiết kế lại của K3a và thay thế K3a gốc làm kết quả về ensemble.
**Bối cảnh trung thực:** hướng này chọn SAU khi thấy số K1 (D68), K2 (D69) và X1 (D70); mọi luật ở mục 4 viết trước khi chạy K3b và trước khi tính K3a. Ghi "[đăng ký trước K3]" chứ không phải "đăng ký trước toàn đồ án".

## 1. Câu hỏi
K2 cho kết quả "DRR không kém thật": A-K (R1 thật) 0,743 và P-K (DRR) 0,755 ở K = 20, Δ = −0,012. Hai câu hỏi còn lại cho lập luận báo cáo:
- **K3a (bổ sung):** hai nguồn khác bản chất (DRR từ CT, X-quang người lớn thật) có sai số khác nhau không? Nếu trung bình hai mô hình hơn trung bình hai mô hình cùng nguồn thì DRR mang thông tin mà nguồn thật không có (và ngược lại): đây là cách khẳng định "DRR có giá trị riêng" mạnh hơn "không kém".
- **K3b (khởi tạo không nhãn):** lợi ích khởi tạo của A-K so với ImageNet (T-K) đến từ nhãn thật của R1 hay từ việc đã tiền huấn luyện trên ảnh X-quang? Cùng logic P-K so với N-K của K1, áp cho nguồn thật. Trả lời "phần nào của lợi ích là dấu hiệu, phần nào là thống kê ảnh".

## 2. Thiết kế
**K3a** (không GPU, không chạy thêm): dùng `predictions.csv` có sẵn của K1 (`outputs/p1_k1`) và K2 (`outputs/p1_k2`), 15 ô. Trộn = trung bình hạng trong từng ô (không cần hiệu chuẩn):
- E_PA = (P-K + A-K)/2, cùng ô (k, s): hai nguồn, cùng bộ K nhãn đích.
- E_PP = (P-K seed s + P-K seed s+1 mod 3)/2 và E_AA tương tự: ensemble cùng nguồn, số mạng bằng nhau. Hai seed khác nhau thì khác cả checkpoint khởi tạo và bộ K nhãn nên E_PP/E_AA có phần đa dạng hơn E_PA: phép so này **thận trọng** (bất lợi cho E_PA).
- Mô tả thêm: tương quan hạng P-K và A-K, E_PA so với từng mô hình đơn, theo K.

**K3b** (GPU, ~1–2 giờ): nhánh `AN` trong `scripts/train_k1.py` (`--arms AN`), khởi tạo từ Null-R1 `outputs/p1_r1/r1_consolidation_f{k mod 4}_s0_shuffled/best.pt` (4 run có sẵn: chỉ seed 0, fold giữ ra 0–3). **Quy tắc cố định trước:** ô (k, s) dùng Null-R1 của fold k mod 4, seed 0, cho mọi s; seed s chỉ đổi chuỗi batch tinh chỉnh và bộ K nhãn (như K1/K2). Cùng 15 ô, bộ K nhãn, 300 bước, cấu hình K1; ghép cặp với A/P/T/N có sẵn. Không chạy lại nhánh khác.
Mã: `src/drr_pipeline/k3.py`, `scripts/summarize_k3.py`, `r1_run_name(..., null=True)` và `check_r1_run(..., null=True)` trong `k1.py`, suite `configs/suites/p1_k3b.yaml`.

### 2b. K3a2: đối chứng ensemble công bằng (viết 2026-12-15, SAU khi thấy kết quả K3a gốc)
Lỗi của K3a gốc: E_PP/E_AA gộp hai seed nên mỗi mô hình trong cặp được tinh chỉnh trên một bộ K nhãn KHÁC; ensemble cùng nguồn vì thế thấy tới ~2K nhãn đích (E_PP 0,785 hơn P-K đơn 0,755 tới +0,030, ngang P-K ở K = 40), còn E_PA chỉ thấy K nhãn. Phép so không công bằng ngay từ thiết kế, và độ lệch lớn hơn dự tính lúc viết spec.
Sửa: nhánh mới **P2** và **A2** (`--arms P2 A2`, suite `configs/suites/p1_k3a2.yaml`): cùng ô (k, s), cùng bộ K nhãn, cùng chuỗi batch với P/A, chỉ đổi checkpoint khởi tạo = M1 / R1 seed (s + 1) mod 3, cùng fold nguồn k mod 4 (quy tắc cố định trước). Ensemble: E_PA = (P + A)/2, E_PP2 = (P + P2)/2, E_AA2 = (A + A2)/2. Đa dạng của ensemble cùng nguồn chỉ đến từ khởi tạo, nên phép so đo đúng câu hỏi "đa dạng nguồn có hơn đa dạng khởi tạo không". 30 lượt tinh chỉnh ô (15 ô × 2 nhánh × 4 K), dùng K1/K2 sẵn có cho P, A. Không chạy lại gì khác.

## 3. Chỉ số
Chính: Δ AUROC ghép cặp theo ô ở K = 20, CI 95% bootstrap theo ảnh chấm (1.000 lần; cùng `paired_delta` của K1). Báo SD giữa ô, Δ theo fold đích, số ô Δ > 0.

## 4. Cách đọc kết quả [đăng ký trước K3], K = 20
**K3a (gốc) và K3a2 dùng cùng một luật** (ngưỡng không đổi; K3a2 thay E_PP/E_AA bằng E_PP2/E_AA2). K3a gốc đã chạy và nhãn của nó giữ nguyên (mục 7); K3a2 là bản sửa đăng ký TRƯỚC khi chạy nhưng SAU khi thấy K3a gốc, ghi rõ trong báo cáo. ENS_DELTA = 0,01.
- **Bổ sung:** E_PA − E_PP và E_PA − E_AA đều có cận dưới CI > 0, Δ TB ≥ +0,01 và Δ ≥ +0,01 ở ≥ 3/5 fold đích.
- **Không bổ sung:** cận trên CI của E_PA − E_PP hoặc E_PA − E_AA < 0.
- **Không kết luận:** còn lại (đa dạng nguồn chưa chứng minh). Không thêm seed hay đổi ngưỡng.
- **Không đọc:** loss tinh chỉnh P/A không giảm. Ô thiếu: chỉ mô tả.
**K3b.** Hai phép so đăng ký: A-K − AN-K (nhãn R1 có ích?) và AN-K − T-K (ảnh thật không nhãn có ích?).
- A − AN: CI loại 0, Δ ≥ +0,03, ≥ 3/5 fold → "nhãn thật của R1 là phần đóng góp" (nếu AN − T cận dưới CI ≤ 0) hoặc "cả nhãn thật lẫn ảnh thật không nhãn đều góp" (nếu AN − T cận dưới CI > 0).
- A − AN không đạt và AN − T cận dưới CI > 0 → "lợi ích khởi tạo không đến từ nhãn R1: thống kê ảnh/tiền tinh chỉnh, không phải dấu hiệu".
- Còn lại: "không kết luận". Không đọc nếu loss AN không giảm hoặc T-K ở K = tất cả < 0,60.
Mô tả (không luật): AN − N-K, AN − P-K, AUROC Null-R1 trước tinh chỉnh (kỳ vọng ≈ 0,5; nếu > 0,60 thì khởi tạo null rò tín hiệu, ghi chú).

## 5. Rủi ro và giới hạn
- K3b chỉ có MỘT checkpoint Null-R1 mỗi fold (seed 0) dùng cho cả 3 seed: 3 seed không độc lập về khởi tạo, SD giữa ô thấp hơn thực tế; CI bootstrap theo ảnh chấm không bao phần phương sai khởi tạo. Đọc kết quả nhẹ tay.
- Null-R1 xáo nhãn huấn luyện nhưng vẫn học thuộc nhiễu 30 epoch (chọn checkpoint bằng nhãn NIH giữ ra thật nên gần tiền huấn luyện ngẫu nhiên): "không nhãn" nghĩa là nhãn vô nghĩa, không phải tiền huấn luyện tự giám sát.
- K3a2: ba seed của một fold đích dùng cùng K nhãn nên không độc lập; P2/A2 chỉ đổi khởi tạo (M1/R1 seed khác), nên khác nhau về khởi tạo nhưng cùng bộ nhãn: đó là điều kiện công bằng, không phải khuyết điểm.
- K3a trộn hạng, không huấn luyện lại; không chứng minh ensemble có ích lâm sàng. Cả hai: chỉ đông đặc, VinDr-PCXR, ~42 ảnh dương mỗi fold đích, nhãn một bác sĩ, không có patient_id.

## 6. Việc trước khi chạy
1. Duyệt spec (điền người duyệt, ngày). 2. Kiểm `outputs/p1_r1/r1_consolidation_f{0..3}_s0_shuffled/best.pt` có đủ 4 file.
3. K3a gốc: `python scripts/summarize_k3.py --part a` (không cần GPU; ghi `outputs/p1_k2/_summary_k3a.md`).
3b. K3a2: `python scripts/run_suite.py configs/suites/p1_k3a2.yaml --dry-run`, chạy thật, rồi `python scripts/summarize_k3.py --part a2` (ghi `outputs/p1_k3a2/_summary_k3a2.md`).
4. K3b: `python scripts/run_suite.py configs/suites/p1_k3b.yaml --dry-run`, rồi chạy thật (local hoặc Modal; VinDr theo quy định DUA); tổng hợp: `python scripts/summarize_k3.py --part b`.

## 7. Kết quả đã chạy (2026-12-15; luật mục 4, K = 20)
**K3a gốc** (`outputs/p1_k2/_summary_k3a.md`; **đã được K3a2 thay thế**, giữ để minh bạch): nhãn đăng ký **"không bổ sung (E_PA kém hơn ensemble cùng nguồn)"**. E_PA − E_PP = −0,022 [−0,033; −0,010]; E_PA − E_AA = −0,011 [−0,022; −0,000]. AUROC: P-K 0,755; A-K 0,743; E_PA 0,764; E_PP 0,785; E_AA 0,775. Mô tả (sau khi thấy số): E_PA − A-K = +0,021 [+0,011; +0,030] (14/15 ô); E_PA − P-K = +0,008 [−0,001; +0,018]; tương quan hạng P-K/A-K = 0,645. **Kết quả này không khẳng định "không bổ sung"**: E_PP/E_AA thấy ~2K nhãn (xem 2b), nên phép so lệch bất lợi cho E_PA. Không đổi ngưỡng. Kết luận cho báo cáo: không có bằng chứng bổ sung; phép kiểm gốc không công bằng; K3a2 thay thế để trả lời.
**K3a2** (`outputs/p1_k3a2/_summary_k3a2.md`; 15 ô, P2/A2 cùng bộ K nhãn, khởi tạo seed (s + 1) mod 3): nhãn đăng ký **"không kết luận (E_PA không vượt rõ ensemble cùng nguồn: đa dạng nguồn chưa chứng minh)"**. K = 20: E_PA − E_PP2 = **+0,004 [−0,007; +0,014]** (8/15 ô > 0, fold Δ ≥ +0,01: 0/5: chưa đạt); E_PA − E_AA2 = **+0,012 [+0,002; +0,022]** (12/15 ô > 0, 3/5 fold Δ ≥ +0,01: đạt). Nhãn "bổ sung" cần cả hai phép nên không đạt. AUROC K = 20: P 0,755; P2 0,743; A 0,743; A2 0,742; E_PA 0,764; E_PP2 0,760; E_AA2 0,752. Mô tả (sau khi thấy số): E_PA − A-K = +0,021 [+0,011; +0,030]; E_PA − P-K = +0,008 [−0,001; +0,018]; P2 − P = −0,012 [−0,025; −0,000]; A2 − A = −0,001 [−0,013; +0,012]; E_PP2 − P = +0,005 [−0,001; +0,011]; E_AA2 − A = +0,009 [+0,002; +0,015]. Theo K, E_PA − E_PP2: +0,005, +0,004, +0,003, −0,006 (K = 10, 20, 40, tất cả), mọi CI chứa 0.
**K3b** (`outputs/p1_k3b/_summary_k3b.md`): nhãn đăng ký **"nhãn thật của R1 là phần đóng góp (Null-R1 không hơn ImageNet)"**. A-K − AN-K = **+0,086 [+0,067; +0,108]**, 15/15 ô > 0, cả 5 fold đích Δ ≥ +0,03 (+0,077 … +0,101). AN-K − T-K = −0,031 [−0,052; −0,012] (3/15 ô > 0). AUROC K = 20: AN 0,657; A 0,743; P 0,755; N 0,670; T 0,687; Null-R1 chưa tinh chỉnh 0,500. Mô tả: AN − N = −0,014 [−0,038; +0,008]; AN − P = −0,099 [−0,123; −0,075]; A − AN theo K: +0,091, +0,086, +0,067, +0,025 (K = 10, 20, 40, tất cả). So với K1 (P − N = +0,085): lợi ích của khởi tạo từ nguồn có nhãn thật (DRR hay X-quang thật) cùng cỡ ~+0,085 so với cùng kiến trúc nhưng nhãn xáo. Hạn chế đã nêu ở mục 5 (một checkpoint Null-R1 mỗi fold).

## 8. Cách đọc (sau khi thấy số)
Lợi ích khi tinh chỉnh với K nhãn đích của khởi tạo DRR (K1) và X-quang thật (K2) không phải do thống kê ảnh X-quang nói chung: khởi tạo từ ảnh thật nhưng nhãn xáo (Null-R1) không hơn mà còn kém ImageNet một chút. Đây là kết quả dương rõ nhất của K3. K3a gốc không kết luận được vì đối chứng lệch.
**K3a2 (sau khi thấy số).** Khi giữ nguyên bộ nhãn, độ chênh E_PA − E_PP giảm từ −0,022 xuống +0,004: toàn bộ chênh âm của K3a gốc đến từ việc ensemble cùng nguồn thấy gấp đôi nhãn, không phải từ việc hai nguồn thiếu bổ sung. Phép đạt (E_PA − E_AA2 = +0,012) phản ánh chủ yếu việc P-K mạnh hơn A-K (P − A = +0,012), không phải đa dạng nguồn. Lợi ích ensemble nói chung nhỏ (E_PA − P-K = +0,008 [−0,001; +0,018]; ensemble cùng nguồn hai khởi tạo hơn mô hình đơn +0,005 đến +0,009). Cách nói cho báo cáo: không có bằng chứng DRR bổ sung cho dữ liệu người lớn thật, và cũng không loại được một lợi ích nhỏ (cận trên CI +0,014); dùng một mô hình P-K là đủ. Không đổi ngưỡng. Hạn chế: chỉ đông đặc, ~42 ảnh dương mỗi fold đích; ba seed của một fold đích dùng chung bộ K nhãn nên không độc lập.
