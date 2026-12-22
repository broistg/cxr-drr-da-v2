# ĐỒ ÁN CHUYÊN NGÀNH: PHÁT HIỆN BỆNH TRÊN ẢNH X-QUANG NGỰC SỬ DỤNG DỮ LIỆU TỔNG HỢP TỪ ẢNH CT VÀ KỸ THUẬT THÍCH NGHI MIỀN

Phát hiện dấu hiệu bệnh trên ảnh X-quang ngực trẻ em bằng dữ liệu tổng hợp từ CT (DRR) và thích nghi miền.  
Paediatric chest X-ray finding detection using CT-derived digitally reconstructed radiographs (DRRs) and domain adaptation.

[Tiếng Việt](#tiếng-việt) | [English](#english)

# Tiếng Việt

## Tổng quan và ý nghĩa đề tài

Huấn luyện mô hình đọc X-quang ngực cho trẻ em gặp rào cản lớn về dữ liệu: số phim nhi có gán nhãn bệnh lý ít, đặc biệt với các dấu hiệu ít gặp, trong khi tổn thương trên phim thẳng 2D dễ bị chồng lấp bởi xương sườn, tim và cơ hoành. Ngược lại, ảnh CT ngực lưu trữ cấu trúc 3D và ngày càng có nhiều bộ dữ liệu công khai kèm mặt nạ khoanh vùng tổn thương.

Đề tài khai thác ảnh CT người lớn có sẵn mặt nạ để chiếu thành ảnh X-quang tái tạo số (DRR) kèm nhãn vị trí 2D tương ứng, nhằm kiểm chứng liệu nguồn dữ liệu tổng hợp này có giúp phát hiện dấu hiệu hô hấp trên X-quang ngực trẻ em hay không. Đây là kho mã nguồn, cấu hình và báo cáo của Đồ án chuyên ngành Khoa học Máy tính (HK261, Giai đoạn 1) tại Trường Đại học Bách Khoa, ĐHQG-TP.HCM.

Giai đoạn 1 đã hoàn thành trên dữ liệu công khai và dữ liệu truy cập hạn chế (do chưa tiếp cận được phim tại Bệnh viện Nhi đồng 2), với báo cáo đầy đủ tại [report/DACN_report.pdf](report/DACN_report.pdf). Giai đoạn 0 (kiểm chứng quy trình trên dữ liệu COVID-19) được đóng băng tại repo `cxr-drr-da` (thẻ `phase0-final`), mã tham khảo cũ lưu ở `archive/phase0/`.

## Câu hỏi nghiên cứu

Đề tài khảo sát hai dấu hiệu chính là đông đặc phổi và tràn dịch màng phổi qua ba câu hỏi:

1. **RQ1** (chuyển giao trực tiếp): Mô hình chỉ học từ DRR có phát hiện được dấu hiệu bệnh trên X-quang trẻ em tốt hơn cả ngưỡng tham chiếu đường tắt ngoài tổn thương (B0) lẫn đối chứng xáo nhãn (null) không?
2. **RQ2** (yếu tố ảnh hưởng): Hiệu năng thay đổi ra sao theo nguồn ảnh huấn luyện (DRR so với X-quang người lớn thật), bộ lọc phía nguồn và khoảng cách tuổi? Các phép kiểm trên ảnh có cho thấy mô hình thực sự dựa vào vùng tổn thương không?
3. **RQ3** (tiền huấn luyện ít nhãn): Khi chỉ có 80 phim nhi được gán nhãn (20 dương, 60 âm trên VinDr-PCXR), khởi tạo từ DRR có vượt khởi tạo ImageNet và không kém hơn khởi tạo từ X-quang người lớn thật (biên một chiều 0,03) không?

## Quy trình chính thức

Sơ đồ dưới đây theo thiết kế hai làn ở Chương 6 của báo cáo ([report/DACN_report.pdf](report/DACN_report.pdf)). Bước (1) đến (6) là thứ tự thực hiện (bước (4) chạy song song với (1) đến (3)); nhánh nét đứt dành cho Giai đoạn 2. Định nghĩa nhãn của từng dấu hiệu chỉ nằm tại một tệp duy nhất trong `configs/signs/`.

```mermaid
flowchart LR
    subgraph A["A. Nguồn: CT sang DRR (dữ liệu tổng hợp)"]
        A1["CT-RATE & ReX: CT, báo cáo, mặt nạ 3D"]
        A2["(1) Chuẩn hoá CT: HU, spacing, LPS"]
        A3["(2) Nhãn & ca âm: tách dấu hiệu, ghép cặp metadata"]
        A4["(3) Sinh DRR: kèm nhãn chiếu 2D"]
        A5["(5) Huấn luyện M1: ResNet-18, chọn source_val"]
        A1 --> A2 --> A3 --> A4 --> A5
    end

    subgraph B["B. Đích: X-quang thật (chấm và so sánh)"]
        B1["VinDr-PCXR & NIH dưới 18 tuổi"]
        B2["(4) Tiền xử lý: đảo ảnh, cắt phân vị, 256x256"]
        B3["Chia fold: VinDr theo ảnh, NIH theo BN"]
        B4["Mức tham chiếu B0 & đối chứng xáo nhãn"]
        B5["(6) Đánh giá: AUROC đích, tầng PA/AP"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    G2["Giai đoạn 2 (Đồ án tốt nghiệp): thích nghi miền, giảm xương"]
    G2 -.-> A5
    A5 -->|"Mô hình đã huấn luyện"| B5
```

Trong chuyển giao trực tiếp (Chặng 1), mô hình M1 không thấy bất kỳ nhãn đích nào trước bước đánh giá (6). Ở nhánh tiền huấn luyện ít nhãn (Chặng 3, K1-K3), trọng số M1 được tinh chỉnh thêm trên K ảnh dương và 3K ảnh âm của tập đích trước khi chấm.

## Phạm vi dữ liệu và kết quả chính Giai đoạn 1

Nguồn tổng hợp được dựng từ 1.216 CT người lớn của CT-RATE và ReXGroundingCT (522 CT dương đông đặc và 154 CT dương tràn dịch, mỗi dấu hiệu ghép cặp 1:1 với số ca âm tương ứng theo tuổi, khoảng cách điểm ảnh và hãng máy). Mô hình được đánh giá trên VinDr-PCXR (6.261 ảnh nhi cho đông đặc, 211 ảnh dương) và tập con dưới 18 tuổi của NIH ChestX-ray14 (3.502 ảnh của 1.375 bệnh nhân cho tràn dịch; 115 bệnh nhân dương cho đông đặc), cùng các mẫu NIH người lớn để đối chiếu. Tràn khí màng phổi và tim to được chuyển sang Giai đoạn 2 do chưa đủ mặt nạ CT.

Những hạng mục đã triển khai trong Giai đoạn 1 gồm quy trình chuẩn hoá CT và sinh DRR theo lô bằng DiffDRR, khung đánh giá có đối chứng (đường tắt B0, xáo nhãn, đặc tả đăng ký trước và 287 kiểm thử tự động không cần GPU), các thí nghiệm chuyển giao trực tiếp, chẩn đoán, tiền huấn luyện ít nhãn và hai mốc mô hình nền y khoa (BiomedCLIP, Rad-DINO).

Kết quả cốt lõi:

- Chuyển giao trực tiếp từ DRR chưa vượt ngưỡng đường tắt B0 đặt trước: AUROC đông đặc trên VinDr-PCXR đạt 0,615 (ngưỡng B0 0,688), tràn dịch trên NIH nhi đạt 0,684 sau cân bằng tư thế (ngưỡng đặt trước 0,697; hậu nghiệm vượt B0 cùng trọng số là 0,547). Nhánh định vị bằng U-Net cũng không hơn đối chứng hoán đổi mặt nạ. Do chưa qua cổng 0,688, các nhánh thích nghi miền không giám sát (FDA, khớp histogram, AdaBN, LMMD; đã viết mã sẵn) được giữ lại cho Giai đoạn 2 theo đúng giao thức.
- Tiền huấn luyện trên DRR phát huy rõ lợi ích khi có ít nhãn đích: tinh chỉnh với 20 ảnh dương và 60 ảnh âm trên VinDr-PCXR, khởi tạo DRR đạt AUROC 0,755, cao hơn khởi tạo ImageNet là 0,687 (chênh lệch +0,068, KTC 95% từ 0,048 đến 0,088; đạt trọn 5/5 tiêu chí và dương trên 15/15 lượt). Kết quả này đồng thời đạt tiêu chí không kém hơn khởi tạo từ 8.092 ảnh X-quang người lớn thật (0,743, biên 0,03).

| Nhóm / Chặng | Mã | Nội dung thí nghiệm | Kết quả chính (AUROC / chỉ số) | Kết luận |
| :--- | :--- | :--- | :--- | :--- |
| Baseline | B0 | Hồi quy logistic chỉ dùng yếu tố ngoài tổn thương | VinDr đông đặc `0,647` (cận trên `0,688`); NIH tràn dịch `0,659` (cận trên `0,697`, cân bằng tư thế `0,547`) | Mốc ngưỡng đường tắt |
| Chặng 1 (chuyển giao trực tiếp) | T1 | M1 đông đặc -> VinDr-PCXR (theo quy mô CT nguồn) | `0,615` `[0,588; 0,642]` (Null `0,517`) | Không kết luận; dưới `0,688` |
| Chặng 1 | T3 | M1 tràn dịch -> NIH nhi (cân bằng tư thế) | `0,684` `[0,652; 0,715]` (PA `0,736`; Null `0,530`) | Chưa chứng minh (`< 0,697`; vượt `0,547` hậu nghiệm) |
| Chặng 1 | T5 | U-Net định vị vùng đông đặc -> VinDr-PCXR | Pointing game `0,131` so với `Null-S` `0,139` | Âm tính; dừng nhánh phân vùng |
| Chặng 2 (chẩn đoán và đối chứng) | M1b | Lọc tổn thương rõ phía nguồn (`m1_vis`, `onepose`) | `0,637` / `0,621` | Không kết luận / không cải thiện (`< 0,688`) |
| Chặng 2 | R1 | Huấn luyện từ X-quang người lớn thật (NIH) -> VinDr | `0,684` (Null `0,509`) | Hơn M1 (`0,615`), vẫn dưới `0,688` |
| Chặng 2 | K3c | Trộn nguồn NIH thật + DRR (`MX`) -> VinDr | `0,695` `[0,663; 0,723]` (`MX - R1 = +0,011`) | KTC còn chứa `0,688`; chưa hơn R1 rõ |
| Chặng 2 | T6 | Khoảng cách tuổi trên NIH tầng PA (M1 ensemble) | Người lớn `0,815` so với nhi `0,746` (`+0,070` `[-0,013; +0,157]`) | Không kết luận (đạt 4/6 tiêu chí) |
| Chặng 2 | X1 | Ghép metadata, kiểm chéo dấu hiệu, che hộp tổn thương | Ghép metadata tăng rõ; che hộp giảm mạnh hơn ở `9/12` lượt (null `1/12`) | Có tín hiệu ảnh bổ sung; chưa rõ đặc hiệu dấu hiệu |
| Chặng 2 (baseline nền) | M7 | BiomedCLIP zero-shot -> VinDr-PCXR | `0,729` `[0,691; 0,766]` (AP `0,168`) | Mốc tham chiếu độc lập |
| Chặng 3 (tiền huấn luyện ít nhãn, K = 20) | K1 | Khởi tạo DRR (`P`) so với ImageNet (`T`), `L`, `N`, `B0`, `S` | `P = 0,755` so với `T = 0,687` (`+0,068` `[+0,048; +0,088]`) | Có giá trị: đạt `5/5` tiêu chí, `15/15` lượt dương |
| Chặng 3 | K2 | Khởi tạo DRR (`P`) so với X-quang thật (`A = 0,743`) | `A - P = -0,012` `[-0,030; +0,007]` | Không kém hơn một chiều (biên `0,03`) |
| Chặng 3 | K3b | Vai trò nhãn nguồn thật (`A` so với xáo nhãn `AN = 0,657`) | `+0,086` `[+0,067; +0,108]` (`15/15` lượt) | Nhãn bệnh nguồn đóng góp vào lợi ích khởi tạo |
| Chặng 3 | K3a2 | Ghép hai nguồn cùng ngân sách nhãn (`E_PA` vs `E_PP2`) | `0,764` so với `0,760` (`+0,004` `[-0,007; +0,014]`) | Không kết luận |
| Chặng 3 (baseline nền) | M8 | Rad-DINO đóng băng + 20 ca dương -> VinDr-PCXR | `0,835` (so với xáo nhãn `0,471`, `+0,364`) | Mốc tham chiếu độc lập |
| Chuyển Giai đoạn 2 | DA, NEG | FDA (M2), AdaBN (M4), LMMD (M5), nhánh âm N (NEG) | Chưa chạy chính thức trên đích nhi | Tạm dừng do cổng `M1 > 0,688` chưa đạt |

Chi tiết toàn bộ bảng số liệu và quy tắc đọc từng thí nghiệm xem tại [report/DACN_report.pdf](report/DACN_report.pdf) và [docs/specs/](docs/specs/).

## Bắt đầu nhanh và tài liệu

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate     Windows: .venv\Scripts\Activate.ps1
# Cài PyTorch bản CUDA khớp máy (pytorch.org), sau đó:
pip install -e ".[dev,rex,cxr]"
pip install diffdrr torchio kaggle   # khi cần sinh DRR và tải ảnh NIH
pytest -q                            # chạy kiểm thử lõi, không cần GPU hay dữ liệu
python scripts/probe_env.py          # in thông số GPU/thư viện của máy
```

Thứ tự đọc tài liệu khi làm việc trên repo:

1. [docs/ONBOARDING.md](docs/ONBOARDING.md): làm quen dự án trong ngày đầu.
2. [docs/PROTOCOL.md](docs/PROTOCOL.md): giao thức thí nghiệm chung (đọc trước khi chạy).
3. [docs/SETUP_FROM_SCRATCH.md](docs/SETUP_FROM_SCRATCH.md): hướng dẫn tải dữ liệu, kiểm tra mã băm fold (`verify_splits.py`) và chạy suite từ máy trắng.
4. [docs/DATA_ACCESS.md](docs/DATA_ACCESS.md), [docs/DATA_ACCESS_GUIDE.md](docs/DATA_ACCESS_GUIDE.md), [docs/ACCESS_VINDR_PCXR.md](docs/ACCESS_VINDR_PCXR.md): hướng dẫn xin quyền và điều khoản từng bộ dữ liệu.
5. [docs/CODE_MAP.md](docs/CODE_MAP.md), [docs/EXPERIMENT_DESIGN_OVERVIEW.md](docs/EXPERIMENT_DESIGN_OVERVIEW.md), [docs/DECISIONS.md](docs/DECISIONS.md), [CONTRIBUTING.md](CONTRIBUTING.md): bản đồ mã, tổng quan thí nghiệm, nhật ký quyết định và quy trình đóng góp.

## Quy tắc dự án

- **Không commit dữ liệu, ảnh y khoa, báo cáo lâm sàng, tệp chia fold hay khoá truy cập.** Kho mã chỉ lưu mã nguồn, cấu hình và số liệu tổng hợp; tệp chia fold được xác minh bằng mã băm SHA-256 trong [configs/split_checksums.json](configs/split_checksums.json).
- Chọn checkpoint nguồn bằng `source_val`, không dùng nhãn đích; mọi đánh giá chính đều có đối chứng B0 và nhãn xáo.
- Đăng ký trước đặc tả trong `docs/specs/`, báo cáo trung thực cả kết quả âm tính hoặc không kết luận và tách rõ phân tích hậu nghiệm.

## Giấy phép dữ liệu, điều khoản sử dụng và ghi nhận nguồn

Kho mã này không phân phối bất kỳ dữ liệu y khoa nào. Người dùng muốn tái lập phải tự đăng ký quyền truy cập và tuân thủ điều khoản tại nguồn phát hành. Bảng dưới đây chỉ mang tính tóm tắt, không thay thế văn bản pháp lý gốc.

| Bộ dữ liệu | Nguồn công bố | Giấy phép / Truy cập | Điều khoản chính |
| :--- | :--- | :--- | :--- |
| CT-RATE | Hugging Face (`ibrahimhamamci/CT-RATE`) | CC BY-NC-SA 4.0, gated | Chỉ dùng cho nghiên cứu, học thuật, giáo dục; phi thương mại; không nhận diện lại bệnh nhân; tuân thủ GDPR/HIPAA; cấm phân phối lại dữ liệu hoặc một phần dữ liệu; bắt buộc trích dẫn. |
| ReXGroundingCT | Hugging Face (`rajpurkarlab/ReXGroundingCT`) | CC BY-NC-SA 4.0, gated | Chỉ gồm mặt nạ 3D và mô tả (CT tải riêng từ CT-RATE); phi thương mại, chia sẻ tương tự theo CC BY-NC-SA 4.0; bắt buộc trích dẫn. |
| VinDr-PCXR (v1.0.0) | PhysioNet (`10.13026/k8qc-na36`) | PhysioNet Restricted Health Data License 1.5.0 + DUA 1.5.0 | Mỗi cá nhân tự đăng ký và tự ký DUA. Chỉ dùng cho nghiên cứu khoa học hợp pháp; không nhận diện cá nhân/cơ sở y tế; cấm chia sẻ quyền truy cập; bảo mật dữ liệu; không đưa ảnh bệnh nhân vào báo cáo, slide hay git; báo `PHI-report@physionet.org` nếu thấy thông tin định danh; công khai mã nguồn đi kèm công bố (không kèm dữ liệu). |
| NIH ChestX-ray14 | NIH Clinical Center (bản gốc NIH / Kaggle) | Công khai nghiên cứu | Trích dẫn bài báo gốc và ghi nhận NIH Clinical Center; kiểm tra điều khoản trang tải nếu dùng bản trên Kaggle. |

Trên hạ tầng đám mây, VinDr-PCXR chỉ được đặt trên máy cá nhân hoặc Volume Modal riêng tư của thành viên đã tự ký DUA, xoá sạch sau khi xong thí nghiệm và ghi nhật ký tại `docs/ACCESS_REGISTER.md`. Các bộ dữ liệu Giai đoạn 0 (COVID-19-CT-Seg, COVID-19 Radiography, QaTa-COV19) không dùng trong Giai đoạn 1 và chỉ còn mã tham chiếu tại `archive/phase0/`.

Trích dẫn dữ liệu và công cụ tham khảo:

- CT-RATE: Hamamci IE et al., *Developing Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography*, arXiv:2403.17834, 2024.
- ReXGroundingCT: Baharoon M et al., *ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports*, arXiv:2507.22030, 2025.
- VinDr-PCXR: Pham HH, Tran TT, Nguyen HQ, *VinDr-PCXR (v1.0.0)*, PhysioNet, 2022 (`doi:10.13026/k8qc-na36`); Pham HH et al., *PediCXR*, Scientific Data 10, 2023 (`doi:10.1038/s41597-023-02102-5`).
- NIH ChestX-ray14: Wang X et al., *ChestX-ray8*, CVPR, 2017.
- Thư viện và mốc đối chiếu: DiffDRR (Gopalakrishnan & Golland, 2022), DRR4Covid (Zhang et al., 2020), BiomedCLIP (Zhang et al., 2023) và Rad-DINO (Pérez-García et al., 2025).

## Định hướng Giai đoạn 2 và lời cảm ơn

Giai đoạn 1 còn một số giới hạn: VinDr-PCXR thiếu mã bệnh nhân (`patient_id`), nhãn nguồn và đích còn sai số, kết luận tích cực của tiền huấn luyện DRR mới áp dụng cho đông đặc ở mức 20 ca dương và chưa có kiểm định ngoài. Giai đoạn 2 (Đồ án tốt nghiệp) sẽ ưu tiên kiểm định ngoài trên dữ liệu Bệnh viện Nhi đồng 2 (hoặc tập nhi độc lập có mã bệnh nhân), đánh giá chính thức các phương pháp thích nghi miền không giám sát, mở rộng sang dấu hiệu hô hấp khác và thử nghiệm giảm xương từ cặp DRR.

Nhóm thực hiện (Khoa Khoa học và Kỹ thuật Máy tính, Trường Đại học Bách Khoa, ĐHQG-TP.HCM): Nguyễn Lê Thảo Ly, Đoàn Công Vinh, Nguyễn Nhật Thiên Hữu, Lê Tiến Đạt.

Nhóm cảm ơn TS. Lê Thành Sách (giảng viên hướng dẫn), các bác sĩ Bệnh viện Nhi đồng 2, TP. Hồ Chí Minh (đồng hướng dẫn chuyên môn), cùng các tác giả và đơn vị công bố CT-RATE, ReXGroundingCT, VinDr-PCXR, NIH ChestX-ray14 và các thư viện nguồn mở được sử dụng trong đồ án.

---

# English

## Overview and motivation

Training deep models on paediatric chest X-rays is difficult because labelled paediatric images are scarce, especially for less common findings, and 2D radiographs superimpose ribs, heart, and diaphragm over lung lesions. Adult chest CT scans, by contrast, capture 3D anatomy and increasingly come with 3D lesion masks.

This project projects lesion-annotated adult CT scans into digitally reconstructed radiographs (DRRs) with aligned 2D masks to test whether CT-derived synthetic data helps detect thoracic findings on real paediatric chest X-rays. This repository contains the code, configs, tests, and report for Phase 1 (Specialized Project, HK261) at Ho Chi Minh City University of Technology (HCMUT, VNU-HCM).

Phase 1 is complete on public and restricted-access datasets because radiographs from Children's Hospital 2 (Ho Chi Minh City) were not yet available; the full write-up is in [report/DACN_report.pdf](report/DACN_report.pdf). Phase 0 (pipeline verification on COVID-19 data) is frozen in `cxr-drr-da` (tag `phase0-final`), with legacy code archived in `archive/phase0/`.

## Research questions

Phase 1 focuses on pulmonary consolidation and pleural effusion through three questions:

1. **RQ1** (direct transfer): Does a model trained solely on DRRs detect these findings on paediatric X-rays better than both non-lesion shortcut baselines (B0) and label-shuffled null controls?
2. **RQ2** (factors behind transfer): How does performance vary with training source (DRR vs. real adult X-rays), source-side filtering, and patient age? Do image-level checks show evidence that predictions rely on lesion regions?
3. **RQ3** (few-shot pretraining): When fine-tuned on 80 labelled paediatric radiographs (20 positive, 60 negative on VinDr-PCXR), does DRR pretraining beat ImageNet initialization and meet one-sided non-inferiority (margin 0.03) relative to real adult X-ray pretraining?

## Official pipeline

The diagram follows the two-lane design in Chapter 6 of the report ([report/DACN_report.pdf](report/DACN_report.pdf)). Numbers (1) through (6) give the execution order (step (4) runs in parallel with (1) through (3)), and the dashed link marks Phase 2 work. Each finding's label rules sit in a single file under `configs/signs/`.

```mermaid
flowchart LR
    subgraph A["A. Source: CT to DRR (synthetic data)"]
        A1["CT-RATE & ReX: CT, reports, 3D masks"]
        A2["(1) CT normalization: HU, spacing, LPS"]
        A3["(2) Labels & negatives: sign split, metadata match"]
        A4["(3) DRR rendering: with 2D projected masks"]
        A5["(5) M1 training: ResNet-18, source_val selection"]
        A1 --> A2 --> A3 --> A4 --> A5
    end

    subgraph B["B. Target: Real CXR (evaluation and comparison)"]
        B1["VinDr-PCXR & NIH under 18"]
        B2["(4) Preprocessing: invert, percentile clip, 256x256"]
        B3["Fold split: VinDr by image, NIH by patient"]
        B4["B0 baseline & shuffled-label null"]
        B5["(6) Evaluation: target AUROC, PA/AP strata"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    G2["Phase 2 (Graduation Thesis): domain adaptation, bone suppression"]
    G2 -.-> A5
    A5 -->|"Trained model"| B5
```

In direct transfer (Stage 1), M1 sees no target labels before evaluation step (6). In few-shot pretraining (Stage 3, K1-K3), M1 weights are fine-tuned on K positive and 3K negative target radiographs prior to evaluation.

## Data scope and main Phase 1 results

The synthetic source uses 1,216 unique adult CTs from CT-RATE and ReXGroundingCT (522 consolidation positives and 154 pleural effusion positives, each 1:1 matched with negatives on age, voxel spacing, and scanner manufacturer). Evaluation targets are VinDr-PCXR (6,261 paediatric images for consolidation, 211 positive) and the under-18 subset of NIH ChestX-ray14 (3,502 images / 1,375 patients for pleural effusion; 115 positive patients for consolidation), alongside adult NIH cohorts for comparison. Pneumothorax and cardiomegaly are deferred to Phase 2 due to limited CT masks.

Phase 1 delivers CT normalization and batched DiffDRR rendering, a controlled evaluation framework (B0 shortcut baselines, null runs, preregistered specs, and 287 CPU unit tests), direct-transfer, diagnostic, and few-shot fine-tuning experiments, plus frozen medical foundation benchmarks (BiomedCLIP and Rad-DINO).

Main findings:

- Direct transfer from DRRs did not clear the prespecified B0 shortcut thresholds: consolidation AUROC on VinDr-PCXR was 0.615 (B0 threshold 0.688), and view-weighted pleural effusion AUROC on paediatric NIH was 0.684 (prespecified unweighted B0 threshold 0.697; post-hoc view-weighted B0 was 0.547). U-Net localization also did not beat mask-shuffled nulls. Because M1 stayed below 0.688, unsupervised domain adaptation methods (FDA, histogram matching, AdaBN, LMMD; already implemented in code) were held back for Phase 2 per protocol.
- DRR pretraining helped when limited target labels were available: fine-tuned on 20 positive and 60 negative VinDr-PCXR images, DRR initialization reached 0.755 AUROC compared with 0.687 for ImageNet (+0.068, 95% CI 0.048 to 0.088; passed all 5/5 criteria, positive in 15/15 cells). It also met one-sided non-inferiority relative to pretraining on 8,092 real adult X-rays (0.743, margin 0.03).

| Group / Stage | ID | Experiment | Main result (AUROC / metric) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| Baseline | B0 | Logistic regression using non-lesion features only | VinDr consolidation `0.647` (upper `0.688`); NIH effusion `0.659` (upper `0.697`, view-weighted `0.547`) | Shortcut reference thresholds |
| Stage 1 (direct transfer) | T1 | M1 consolidation -> VinDr-PCXR (source-size curve) | `0.615` `[0.588; 0.642]` (Null `0.517`) | Inconclusive; below `0.688` |
| Stage 1 | T3 | M1 effusion -> paediatric NIH (view-weighted) | `0.684` `[0.652; 0.715]` (PA `0.736`; Null `0.530`) | Not proven (`< 0.697`; above post-hoc `0.547`) |
| Stage 1 | T5 | U-Net consolidation localization -> VinDr-PCXR | Pointing game `0.131` vs `Null-S` `0.139` | Negative; segmentation branch closed |
| Stage 2 (diagnostics and controls) | M1b | Source visibility filtering (`m1_vis`, `onepose`) | `0.637` / `0.621` | Inconclusive / no improvement (`< 0.688`) |
| Stage 2 | R1 | Real adult CXR source (NIH) -> VinDr-PCXR | `0.684` (Null `0.509`) | Beats M1 (`0.615`), still below `0.688` |
| Stage 2 | K3c | Mixed NIH + DRR source (`MX`) -> VinDr-PCXR | `0.695` `[0.663; 0.723]` (`MX - R1 = +0.011`) | CI includes `0.688`; no proven gain over R1 |
| Stage 2 | T6 | Age gap on NIH PA (M1 ensemble) | Adult `0.815` vs paediatric `0.746` (`+0.070` `[-0.013; +0.157]`) | Inconclusive (4/6 criteria met) |
| Stage 2 | X1 | Metadata stacking, cross-sign check, box occlusion | Improves over metadata; lesion occlusion drops scores more in `9/12` runs (null `1/12`) | Visual signal beyond metadata; sign specificity unproven |
| Stage 2 (foundation baseline) | M7 | BiomedCLIP zero-shot -> VinDr-PCXR | `0.729` `[0.691; 0.766]` (AP `0.168`) | Independent reference benchmark |
| Stage 3 (few-shot pretraining, K = 20) | K1 | DRR init (`P`) vs ImageNet (`T`), `L`, `N`, `B0`, `S` | `P = 0.755` vs `T = 0.687` (`+0.068` `[+0.048; +0.088]`) | Supported: `5/5` criteria met, `15/15` cells positive |
| Stage 3 | K2 | DRR init (`P`) vs real adult CXR init (`A = 0.743`) | `A - P = -0.012` `[-0.030; +0.007]` | One-sided non-inferior (margin `0.03`) |
| Stage 3 | K3b | Role of real-source labels (`A` vs shuffled `AN = 0.657`) | `+0.086` `[+0.067; +0.108]` (`15/15` cells) | Source pathology labels contribute to pretraining gain |
| Stage 3 | K3a2 | Fair two-source ensemble (`E_PA` vs `E_PP2`) | `0.764` vs `0.760` (`+0.004` `[-0.007; +0.014]`) | Inconclusive |
| Stage 3 (foundation baseline) | M8 | Frozen Rad-DINO + 20 positives -> VinDr-PCXR | `0.835` (vs shuffled `0.471`, `+0.364`) | Independent reference benchmark |
| Deferred to Phase 2 | DA, NEG | FDA (M2), AdaBN (M4), LMMD (M5), normal arm N (NEG) | Not run formally on paediatric targets | Held back because M1 stayed below `0.688` |

Full breakdowns and prespecified decision rules are in [report/DACN_report.pdf](report/DACN_report.pdf) and [docs/specs/](docs/specs/).

## Quick start and documentation

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate     Windows: .venv\Scripts\Activate.ps1
# Install CUDA-matching PyTorch (pytorch.org), then:
pip install -e ".[dev,rex,cxr]"
pip install diffdrr torchio kaggle   # needed for DRR rendering and NIH downloads
pytest -q                            # offline unit tests, no GPU or data needed
python scripts/probe_env.py          # print local GPU and library info
```

Recommended reading order:

1. [docs/ONBOARDING.md](docs/ONBOARDING.md): first-day orientation.
2. [docs/PROTOCOL.md](docs/PROTOCOL.md): shared experiment protocol (read before running experiments).
3. [docs/SETUP_FROM_SCRATCH.md](docs/SETUP_FROM_SCRATCH.md): step-by-step data setup, split checksum check (`verify_splits.py`), and suite execution.
4. [docs/DATA_ACCESS.md](docs/DATA_ACCESS.md), [docs/DATA_ACCESS_GUIDE.md](docs/DATA_ACCESS_GUIDE.md), [docs/ACCESS_VINDR_PCXR.md](docs/ACCESS_VINDR_PCXR.md): access instructions and dataset terms.
5. [docs/CODE_MAP.md](docs/CODE_MAP.md), [docs/EXPERIMENT_DESIGN_OVERVIEW.md](docs/EXPERIMENT_DESIGN_OVERVIEW.md), [docs/DECISIONS.md](docs/DECISIONS.md), [CONTRIBUTING.md](CONTRIBUTING.md): code map, experiment overview, decision log, and contribution rules.

## Project rules

- **Do not commit raw data, medical images, radiology reports, split files, or access tokens.** This repository stores code, configs, and aggregate metrics only; split integrity is verified via SHA-256 hashes in [configs/split_checksums.json](configs/split_checksums.json).
- Select source checkpoints using `source_val` only (never target labels); include B0 and shuffled-label null controls in every primary comparison.
- Register specs in `docs/specs/` before running, report negative and inconclusive results plainly, and separate post-hoc checks from prespecified conclusions.

## Data licenses, terms of use, and acknowledgements

This repository does not distribute any medical datasets. Users reproducing experiments must independently apply for access and follow each dataset's official terms. The table below is a brief reference and does not replace the original legal agreements.

| Dataset | Source | License / Access | Main terms |
| :--- | :--- | :--- | :--- |
| CT-RATE | Hugging Face (`ibrahimhamamci/CT-RATE`) | CC BY-NC-SA 4.0, gated | Research, academic, and educational use only; non-commercial; no patient re-identification; comply with GDPR/HIPAA; no redistribution of the dataset or any subset; citation required. |
| ReXGroundingCT | Hugging Face (`rajpurkarlab/ReXGroundingCT`) | CC BY-NC-SA 4.0, gated | 3D masks and finding text only (CT volumes come from CT-RATE); non-commercial, share-alike under CC BY-NC-SA 4.0; citation required. |
| VinDr-PCXR (v1.0.0) | PhysioNet (`10.13026/k8qc-na36`) | PhysioNet Restricted Health Data License 1.5.0 + DUA 1.5.0 | Individual registration and signed DUA required. Lawful scientific research only; no identification of individuals or institutions; do not share access; safeguard data; no patient images in reports, slides, or git; report identifying info to `PHI-report@physionet.org`; release publication-related code openly without data. |
| NIH ChestX-ray14 | NIH Clinical Center (NIH release / Kaggle) | Public research release | Cite the original paper and acknowledge the NIH Clinical Center; check Kaggle page terms if downloaded via Kaggle. |

For cloud runs, VinDr-PCXR was kept exclusively on local machines or private Modal volumes belonging to DUA-signed members, deleted after runs finished, and logged in `docs/ACCESS_REGISTER.md`. Legacy Phase 0 datasets (COVID-19-CT-Seg, COVID-19 Radiography, QaTa-COV19) are not used in Phase 1 and remain archived in `archive/phase0/`.

Dataset and tool citations:

- CT-RATE: Hamamci IE et al., *Developing Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography*, arXiv:2403.17834, 2024.
- ReXGroundingCT: Baharoon M et al., *ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports*, arXiv:2507.22030, 2025.
- VinDr-PCXR: Pham HH, Tran TT, Nguyen HQ, *VinDr-PCXR (v1.0.0)*, PhysioNet, 2022 (`doi:10.13026/k8qc-na36`); Pham HH et al., *PediCXR*, Scientific Data 10, 2023 (`doi:10.1038/s41597-023-02102-5`).
- NIH ChestX-ray14: Wang X et al., *ChestX-ray8*, CVPR, 2017.
- Tools and benchmarks: DiffDRR (Gopalakrishnan & Golland, 2022), DRR4Covid (Zhang et al., 2020), BiomedCLIP (Zhang et al., 2023), and Rad-DINO (Pérez-García et al., 2025).

## Phase 2 plan and acknowledgements

Phase 1 has four main limits: VinDr-PCXR has no `patient_id`, source and target labels contain noise, the positive DRR pretraining finding is currently scoped to consolidation at 20 positive images, and external validation has not yet run. Phase 2 (Graduation Thesis) focuses on external validation using Children's Hospital 2 radiographs (or an independent public paediatric dataset with `patient_id`), formal unsupervised domain adaptation, extending to more respiratory findings, and testing bone suppression from paired DRRs.

Team (Faculty of Computer Science and Engineering, HCMUT, VNU-HCM): Nguyễn Lê Thảo Ly, Đoàn Công Vinh, Nguyễn Nhật Thiên Hữu, Lê Tiến Đạt.

We thank Dr. Lê Thành Sách (academic advisor), the physicians at Children's Hospital 2, Ho Chi Minh City (clinical co-advisors), and the authors and institutions behind CT-RATE, ReXGroundingCT, VinDr-PCXR, NIH ChestX-ray14, and the open-source tools used in this work.
