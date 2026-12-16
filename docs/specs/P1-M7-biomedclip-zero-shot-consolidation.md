# Đặc tả thí nghiệm: P1-M7 BiomedCLIP zero-shot, đông đặc, VinDr-PCXR

Ngày viết: 2026-12-13. Người soạn: Thảo Ly. Người duyệt: Thảo Ly, 2026-12-14. Trạng thái: **đã chạy M7 độc lập; còn thiếu so sánh M1/B0/B1**.

Cập nhật kết quả và rút gọn trình bày 2026-12-16; giữ thiết kế đã đăng ký. Mã: `scripts/run_m7.py`, cấu hình: [m7.yaml](../../configs/m7.yaml).

## 1. Câu hỏi

BiomedCLIP đóng băng, không học nhãn đích, phân biệt đông đặc với No finding trên VinDr-PCXR tốt đến đâu?
- **H1:** AUROC M7 cao hơn AUROC trung bình 12 run M1 T1 gốc trên cùng ảnh.
- **H0:** M7 không cao hơn M1. Đây là mốc zero-shot, không đánh giá định vị tổn thương.

## 2. Dữ liệu

- VinDr-PCXR tập gộp **D59**: `train_target + target_val + test`, đúng `crossfit.csv` 5 fold của nhóm; kiểm checksum theo [split_checksums.json](../../configs/split_checksums.json), không chia lại.
- **6.261 ảnh = 211 dương + 6.050 âm**, lọc từ 6.461 ảnh crossfit. Dương = có Consolidation, kể cả đồng mắc; âm = chỉ No finding; loại các vai trò khác. Nhãn lấy lại từ annotation theo [consolidation.yaml](../../configs/signs/consolidation.yaml).
- Chấm toàn bộ tập gộp một lần, báo thêm từng fold. Không dùng nhãn đích chọn prompt, checkpoint hoặc ngưỡng. Dữ liệu và dự đoán mức ảnh giữ local theo [DATA_ACCESS](../DATA_ACCESS.md).

## 3. Cấu hình

- Model: `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, đóng băng; revision khóa trong YAML. Ảnh theo preprocessing của checkpoint, 224 px, context length 256; FP32, batch 1, tắt autocast/TF32.
- Prompt dương: `this is a photo of a chest X-ray with lung consolidation`.
- Prompt âm: `this is a photo of a normal chest X-ray`.
- Điểm = cosine(ảnh, prompt dương) − cosine(ảnh, prompt âm); không dùng logit scale, không chọn prompt sau khi xem số.
- Đối chứng: 12 run M1 T1 gốc, B0 cross-fit và null T1/B1 khi có dự đoán khớp ID/nhãn/dữ liệu. B0 dùng ngân sách nhãn khác, phải ghi rõ.
- M7 không học nhãn nên xáo nhãn huấn luyện không tạo được null riêng. Không coi lặp suy luận là các run độc lập hoặc dùng null M8 thay cho M7.

## 4. Chỉ số

- **Chính:** AUROC trên toàn bộ 6.261 ảnh. Phụ: AP mức ảnh và AUROC/AP từng fold. Không báo SD giữa seed huấn luyện, accuracy/F1 hoặc chỉ số chọn ngưỡng.
- CI 95%: bootstrap theo ảnh **1.000 lần, seed 0**, bỏ mẫu thiếu một lớp, ghi số mẫu hợp lệ.
- So M1: Δ = AUROC(M7) − mean(AUROC của 12 run M1); bootstrap cùng ID cho M7 và mọi run M1. Báo Δ theo 4 fold nguồn, SD M1 và số fold Δ ≥ +0,03. Không thay bằng AUROC của điểm M1 trung bình.
- So B0 bằng CI ghép cặp; báo M1 − null T1 riêng, không gán đó là phép kiểm null của M7.

## 5. Cách đọc kết quả (đăng ký trước)

- Δ M7−M1 có CI hoàn toàn trên 0: M7 cao hơn; hoàn toàn dưới 0: thấp hơn; chứa 0: chưa phân biệt được, không kết luận tương đương.
- Thiếu dự đoán đối chứng: chỉ báo M7 độc lập. Không tuyên bố đạt toàn bộ luật hiệu quả của [PROTOCOL](../PROTOCOL.md) vì chưa có null riêng phù hợp.
- Giữ prompt/cấu hình dù số cao hay thấp. Thiếu ảnh, sai ID/nhãn/fold, điểm không hữu hạn hoặc checkpoint chưa xác định: dừng đánh giá, không chấm tập con.

## 6. Rủi ro và kiểm soát

- Nhãn một bác sĩ, âm chỉ No finding; không suy ra khả năng định vị hoặc phân biệt giữa các bệnh.
- Run lưu cấu hình, revision/hash trọng số, hash dữ liệu/mã và môi trường trong `config.json`, `provenance.json`, `env.json`. Cache chỉ dùng khi khớp model, preprocessing và ảnh; luôn có thể tính mới từ ảnh/checkpoint.

## 7. Kết quả (ghi nhận 2026-12-16)

Run: `outputs/p1_m7_biomedclip_consolidation/20261215T163817_879086Z/`; [báo cáo](../../outputs/p1_m7_biomedclip_consolidation/20261215T163817_879086Z/REPORT.md), [metrics](../../outputs/p1_m7_biomedclip_consolidation/20261215T163817_879086Z/metrics.json). **Đủ 6.261 dự đoán; bootstrap 1.000/1.000 hợp lệ.** Đã đối chiếu ID/nhãn/fold và tính lại AUROC/AP từ dự đoán.

| Chỉ số gộp | Giá trị | CI 95% |
|---|---:|---|
| **AUROC** | **0,729** | **[0,691; 0,766]** |
| AP | 0,168 | [0,122; 0,218] |

| Fold | Dương / âm | AUROC | AP |
|---|---:|---:|---:|
| 0 | 43 / 1.210 | 0,767 | 0,167 |
| 1 | 41 / 1.210 | 0,680 | 0,192 |
| 2 | 41 / 1.210 | 0,747 | 0,171 |
| 3 | 43 / 1.210 | 0,718 | 0,178 |
| 4 | 43 / 1.210 | 0,735 | 0,177 |

- Chạy RTX 3050 4 GB, FP32; suy luận **198,37 giây**, không gồm nạp model/kiểm dữ liệu/bootstrap.
- Cohort/hash PNG khớp M8. Kiểm gần trùng trên 6.461 ảnh crossfit: **0/211 ảnh dương** có cặp r > 0,98 ở fold khác; vẫn chưa xác minh độc lập bệnh nhân.
- **Còn thiếu:** Δ/CI với M1 và B0, báo cáo null T1/B1 tương ứng.

## 8. Kết luận và quyết định

- **M7 đạt AUROC 0,729; AP 0,168** trên D59 với prompt cố định, không học nhãn đích.
- Giữ nguyên cấu hình; bổ sung phép so khi có artifact phù hợp. Ghi nhận [D75](../DECISIONS.md#d75). M7 zero-shot và M8 có K nhãn khác ngân sách nhãn/cách tổng hợp, không trừ trực tiếp hai AUROC để kết luận thắng/thua.
