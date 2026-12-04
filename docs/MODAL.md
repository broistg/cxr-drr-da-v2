# Chạy P1-LMMD (M1 / M5 / M5c) trên Modal (2026-12-01)

Mã: `cloud/modal_lmmd.py`. Mỗi run gọi đúng `scripts/train_cls.py` với cờ do `scripts/make_lmmd_suite.py` sinh, nên tên run, đầu ra và bảng
`scripts/summarize_lmmd.py` giống hệt khi chạy trên máy lab. Spec: `docs/specs/P1-LMMD-m5-v2.md`. Chưa chạy trên Modal thật (chỉ kiểm cú pháp
app với modal 1.7.0 và chạy thử `train_cls.py` trên CPU với dữ liệu giả, gồm kiểm tiếp tục sau khi ngắt).

## 0. Điều kiện dữ liệu (đọc trước)
- **VinDr-PCXR** (PhysioNet restricted, DUA cá nhân): M5/M5c dùng ảnh đích không nhãn lúc huấn luyện (LMMD), nên chạy trên Modal nghĩa là
  chép ảnh VinDr-PCXR lên Modal Volume. `docs/ACCESS_VINDR_PCXR.md` mục 4 của nhóm chưa cho phép chép lên dịch vụ đám mây. Chỉ chạy bước
  `upload --confirm-dua` khi nhóm (và nếu cần, PhysioNet) đã đồng ý; ghi quyết định vào `docs/ACCESS_REGISTER.md`. Nếu không, chạy suite trên
  máy lab bằng `scripts/run_suite.py` (cùng mã, cùng resume).
- **Cache DRR** (CT-RATE/ReX, CC BY-NC-SA): kéo thẳng từ repo HF private vào Volume private của tài khoản Modal; không công khai Volume.

## 1. Cài đặt một lần (máy cá nhân, không cần GPU)
```
pip install -e ".[cloud]"          # cài modal
modal setup                        # đăng nhập trình duyệt; token lưu ở ~/.modal.toml (không gửi cho ai)
modal secret create huggingface HF_TOKEN=<token HF đọc được repo private cxr-drr-capstone/drr-cache>
```
Token HF: tạo ở https://huggingface.co/settings/tokens, loại "Read" (hoặc fine-grained có quyền đọc repo của tổ chức `cxr-drr-capstone`).
Token đăng nhập kiểu OAuth của `hf auth login` có thể không thấy repo private của tổ chức (trả 404).

## 2. Dữ liệu lên Volume
```
modal run cloud/modal_lmmd.py::pull_drr --signs consolidation                      # HF -> Volume cxr-drr-data (kiểm mã băm cấu hình + sha256)
python scripts/verify_splits.py --only consolidation_Rm.yaml crossfit.csv          # cục bộ: fold suite cần phải khớp mã băm
modal run cloud/modal_lmmd.py::upload --sign consolidation --arm-tag Rm --confirm-dua   # fold nguồn, crossfit, manifest + PNG VinDr, nhãn hộp
modal run cloud/modal_lmmd.py::check --sign consolidation --arm-tag Rm             # phải in "OK: đủ dữ liệu cho suite"
```
Cần có cục bộ trước khi `upload`: `data/processed/source_splits/<dấu hiệu>_Rm.yaml` (`SETUP_FROM_SCRATCH.md` mục 2, 4), `data/processed/vindr_pcxr/`
(mục 6), `data/raw/vindr-pcxr/annotations_{train,test}.csv`.

## 3. Chạy
```
modal run cloud/modal_lmmd.py::smoke --sign consolidation --arm-tag Rm             # 1 run M5 ngắn trên dữ liệu thật: đo thời gian/epoch, không dùng số
modal run cloud/modal_lmmd.py::suite --sign consolidation --arm-tag Rm --dry-run   # in 60 run (paired: 4 biến thể × 5 fold đích × 3 seed)
modal run --detach cloud/modal_lmmd.py::suite --sign consolidation --arm-tag Rm    # --detach: tắt máy cá nhân vẫn chạy tiếp
modal run cloud/modal_lmmd.py::summary --sign consolidation                        # -> outputs/p1_lmmd/_summary_consolidation.md
modal volume get cxr-drr-outputs p1_lmmd outputs/                                  # tải metrics + checkpoint về máy
```
- Mặc định `--only M1,M5,M5c,B1`: M1 và B1 cần để tính Δ(M5 − M1) và "thật − null" (spec mục 5); M1/B1 rẻ hơn M5. **Spec P0 (`docs/specs/P1-LMMD-m5-v2.md`) cần `--null-m5`** (null của M5, nếu thiếu thì kết luận "CHƯA ĐỌC ĐƯỢC"): `modal run --detach cloud/modal_lmmd.py::suite --sign consolidation --arm-tag Rm --null-m5` = 75 run.
- **Chạy từng bước theo spec P1-LMMD-m5-v2 mục 3b** (dừng khi cổng không đạt; sau mỗi bước chạy `summary` và đọc mục "Cổng dừng"):
  ```
  modal run --detach cloud/modal_lmmd.py::suite --sign consolidation --arm-tag Rm --only M1,B1                 # bước 1: 30 run
  modal run cloud/modal_lmmd.py::summary --sign consolidation
  modal run --detach cloud/modal_lmmd.py::suite --sign consolidation --arm-tag Rm --only M5                    # bước 2: 15 run
  modal run --detach cloud/modal_lmmd.py::suite --sign consolidation --arm-tag Rm --only M5c,B1_M5 --null-m5  # bước 3: 30 run
  ```
  `--only` chỉ chọn run, cấu hình giống hệt suite đầy đủ (`make_lmmd_suite.py --null-m5`); bản của từng lần phát lệnh ghi vào `configs/experiments/_modal_*.yaml`, không đè suite đầy đủ.
- Ghép fold `--pairing paired` (mặc định) hay `full` vẫn **chờ nhóm chốt** (spec mục 3); chọn một và giữ nguyên cho mọi biến thể.
- Biến môi trường: `LMMD_GPU` (mặc định `L4`; `A10G`, `A100` nếu cần nhanh hơn), `LMMD_MAX_PAR` (số GPU song song, mặc định 8).

## 4. Checkpoint và chạy lại
- Mỗi run: `outputs/p1_lmmd/<run>/resume.pt` ghi sau mỗi epoch (trọng số, AdamW, lịch lr, GradScaler, trạng thái mọi bộ sinh ngẫu nhiên,
  lịch sử, checkpoint tốt nhất; ghi nguyên tử). Volume đầu ra commit mỗi 2 phút. Khi xong: `best.pt` (epoch chọn bằng source_val), `last.pt`
  (epoch cuối), `metrics.json`, `predictions_test.csv` (epoch chọn), `predictions_test_last.csv` (epoch cuối); `resume.pt` bị xoá sau khi `metrics.json` đã ghi.
- Container bị ngắt/lỗi: Modal thử lại tối đa 3 lần, `train_cls.py` tiếp từ `resume.pt`. Suite dừng hẳn (mất mạng, Ctrl+C khi không
  `--detach`): gọi lại đúng lệnh `suite`; run có `metrics.json` được bỏ qua, run dở chạy tiếp.
- Đã kiểm trên CPU (dữ liệu giả, M5 có LMMD bật): ngắt giữa chừng rồi chạy lại cho lịch sử và `predictions_test.csv` trùng từng byte với
  run liền mạch. Trên GPU, kết quả sau resume có thể lệch nhỏ do phép tính cuDNN không tất định (như mọi run GPU).
- Nhánh khác Rm ghi vào `outputs/p1_lmmd_<nhánh>/`; khi tổng hợp thêm `--arm-tag <nhánh>`.
- Log từng run: Volume `cxr-drr-outputs:/_modal_logs/`.

## 4b. Bằng chứng (2026-12-04; chi tiết: spec P1-LMMD-m5-v2 mục 9)
- Mỗi run tự ghi `provenance.json` (mã băm cây mã nguồn tính trong container, commit/dirty do máy phát lệnh truyền qua `CXR_GIT_*`, mã băm đầu vào, GPU/torch/`MODAL_TASK_ID`; không ghi token) và `SHA256SUMS` khi xong. Cây git chưa commit thì `dirty = true`: commit và gắn thẻ trước khi chạy suite chính.
- Sau khi tải về: `python scripts/seal_evidence.py --runs-dir outputs/p1_lmmd --sign consolidation --suite configs/experiments/p1_lmmd_consolidation_Rm.yaml --spec docs/specs/P1-LMMD-m5-v2.md` (phải ĐẠT), người khác chạy lại với `--verify`.
- `summarize_lmmd.py` in "Kết luận máy móc" theo quy tắc 3/4 fold nguồn của PROTOCOL; kết luận chỉ lấy từ đó, không đọc tay.

## 5. Thời gian và chi phí (chưa đo)
Đông đặc Rm: ~780 CT huấn luyện × 20 tư thế ≈ 15 nghìn ảnh/epoch, 60 epoch; M5/M5c đi thêm một batch đích mỗi bước. Ảnh DRR được dựng sẵn
uint8 một lần khi khởi tạo (`SourceDRR(precompute=True)`, ~1 GB RAM thay vì ~30 MB mỗi CT), nên GPU là điểm nghẽn. Đo bằng `smoke`
(dòng `sec` mỗi epoch) rồi nhân lên trước khi chạy cả suite; ghi số đo vào `docs/COMPUTE.md`.
