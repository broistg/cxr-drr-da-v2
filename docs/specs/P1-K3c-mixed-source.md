# Đặc tả thí nghiệm: P1-K3c nguồn trộn (X-quang người lớn thật + DRR) cho đông đặc, VinDr-PCXR

Ngày viết: 2026-12-14  Người viết: đề xuất cho nhóm  Người duyệt: ___  Trạng thái: **nháp, chờ duyệt TRƯỚC khi chạy**. Nhóm (Tiến Đạt) đã đồng ý hai lựa chọn đóng băng ở mục 2 (2026-12-14, trước khi chạy). Mã viết 2026-12-14 nhưng **chưa chạy trên GPU** (môi trường viết mã không có torch): chạy thử một run ngắn (mục 6) trước khi chạy cả bộ. Chưa có số K3c. Hướng này chọn SAU khi thấy số K1/K2/X1.

## 1. Câu hỏi
K2 cho thấy DRR và nguồn thật cho kết quả ngang nhau khi có K nhãn đích; R1 (thật) hơn M1 (DRR) zero-shot, nhưng không vượt B0 (0,688). Nếu huấn luyện trên **cả hai nguồn** thì zero-shot (không nhãn VinDr) có vượt R1 một mình và M1 một mình, và có vượt B0 không? Đây là câu hỏi đóng góp trực tiếp cho luận điểm "DRR bổ sung dữ liệu khi dữ liệu thật hạn chế", và là phép đối chứng zero-shot của K3a (bổ sung ở mức dự đoán).

## 2. Thiết kế (hai lựa chọn đóng băng đã được nhóm đồng ý)
- **Nhánh MX** (`scripts/train_cls.py --arm a0 --mix-nih ... --select mix_mean`; `src/drr_pipeline/mixsrc.py`, nhánh `d.mix` trong `cls_train.fit`): ResNet-18 ImageNet; mỗi bước batch 32 = **16 ảnh NIH người lớn thật + 16 DRR** (1:1, **đóng băng**). Epoch = một lượt qua NIH huấn luyện (nên số bước gấp đôi R1); DRR lấy mới mỗi bước (tư thế/trọng số ngẫu nhiên như M1). Loss: BCE, ảnh NIH dương nhân 3 (như R1), DRR không trọng số (như M1 a0). Tăng cường, lr 1e-4, wd 1e-4 như R1/M1; 30 epoch cosine, patience 5 (như R1).
- **Chọn checkpoint (đóng băng, một tiêu chí):** TB(AUROC DRR `source_val` fold CT f, AUROC NIH người lớn giữ ra fold f, mọi tư thế). Chỉ dữ liệu nguồn, không nhãn VinDr. AUROC NIH giữ ra chỉ PA ghi thêm để làm điều kiện đọc.
- **Fold giữ ra:** fold CT `f` và fold NIH `f` cùng chỉ số, f ∈ {0..3}, 3 seed = 12 run; ghép theo fold với M1 (`outputs/p1_t1`) và R1 (`outputs/p1_r1`).
- **Đối chứng MX-null:** xáo nhãn huấn luyện của CẢ HAI nguồn (nhãn NIH giữ ra không đổi), 4 run seed 0.
- Suite: `configs/suites/p1_k3c.yaml` (12 MX + 4 null = 16 run, ~15 phút GPU mỗi run). DRR cache: không đẩy lên nền tảng ngoài khi chưa có trả lời của tác giả CT-RATE; VinDr theo quy định DUA.

## 3. Chỉ số
Chính: AUROC VinDr-PCXR (mọi ảnh, `split_all`, như M1/R1) trung bình 12 run; Δ ghép cặp MX − R1 và MX − M1, CI 95% bootstrap theo ảnh. Phụ: so với B0 crossfit (cận trên CI 0,688), NIH nhi (pose-weighted, mô tả).

## 4. Cách đọc kết quả [đăng ký trước, khi duyệt spec]
- **Trộn hơn nguồn đơn:** cận dưới CI của MX − R1 > 0 và Δ ≥ +0,03 ở ≥ 3/4 fold nguồn; hơn M1 tương tự.
- **Vượt B0:** cận dưới CI 95% của MX (12 run) > 0,688 (đây là cổng T1 gốc; nếu đạt, ghi nhận nhưng nêu rõ đây là thí nghiệm bổ sung chọn sau khi thấy số).
- **Trộn không giúp:** cận trên CI của MX − R1 < +0,03.
- Điều kiện đọc: MX-null trên VinDr ≤ 0,60; AUROC giữ ra NIH PA của MX ≥ 0,70 (cùng điều kiện R1).
- Không đổi ngưỡng sau khi thấy số.

## 5. Rủi ro
Tư thế: NIH dương lệch AP (R1) có thể chi phối; DRR là AP/PA đều. Nhãn khác loại (máy và nhãn chuyên gia). Chỉ đông đặc; nếu trộn hơn là do tăng số ảnh chứ không do DRR thì cần đối chứng "NIH + NIH gấp đôi" (không thêm nếu chưa cần).

## 6. Việc trước khi chạy
1. Duyệt spec (điền người duyệt, ngày). 2. Thử một run ngắn: `& $PY scripts/train_cls.py --arm a0 --sign consolidation --profile moderate --views ap --select mix_mean --mix-nih data/processed/nih_r1/manifest.csv --splits data/processed/source_splits/consolidation_Rm.yaml --drr-out data/processed/drr/consolidation --crossfit data/processed/vindr_pcxr/crossfit.csv --target-fold all --val-fold 0 --seed 0 --epochs 1 --patience 5 --out-dir outputs/_k3c_smoke` (xoá `outputs/_k3c_smoke` sau khi xong); kiểm có dòng "nguồn trộn: NIH huấn luyện ..." và `metrics.json` có `mix_heldout_auroc_PA`.
3. Chạy bộ: `& $PY scripts/run_suite.py configs/suites/p1_k3c.yaml`; tổng hợp: `& $PY scripts/summarize_k3c.py`. 4. `pytest -q tests/test_mixsrc.py` (có một thử nhỏ vòng huấn luyện trộn khi có torch).
