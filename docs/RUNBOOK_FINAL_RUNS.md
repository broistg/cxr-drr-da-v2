# Runbook đợt chạy cuối: T1-rerun → T6, K1, R1 (2026-12-12)

Spec: `docs/specs/P1-T6-age-gap.md` (sửa đổi 1, 2), `P1-K1-drr-pretrain-klabels.md` (sửa đổi 1), `P1-R1-real-adult-source.md`. Ưu tiên T6 > K1 > R1 (`EXPERIMENT_DESIGN_OVERVIEW.md` mục 6). M5 không chạy (spec LMMD mục 14).
Kiểm dữ liệu trước khi chạy: `docs/DATA_CHECK_FINAL_RUNS.md`.

Mọi lệnh chạy từ gốc repo, PowerShell, env `cxrda`. Mỗi terminal mới:

```powershell
$env:PYTHONUTF8 = "1"; $env:HF_HOME = "C:\drr-data\.hf"
$M = "C:\Users\Lenovo\miniconda3\envs\cxrda\Scripts\modal.exe"
$PY = "C:\Users\Lenovo\miniconda3\envs\cxrda\python.exe"
```

Quy tắc: không đọc kết quả một phần theo luật; run nào không xong ghi "không chạy / chưa hoàn tất". Ghi vào spec mục 7 **trước khi** thấy số: checkpoint dùng là bản chạy lại (hay best.pt gốc của Đạt).

## 0. Đã làm sẵn trên máy (2026-12-12, không tốn GPU)

| Việc | Lệnh | Kết quả |
|---|---|---|
| Mẫu NIH người lớn T6 (seed 0, cố định) | `prep_nih_adults.py --csv data/raw/nih/Data_Entry_2017.csv` | `data/processed/nih_adults/` 2.438 ảnh, 400 bn dương (46–50 bn dương PA mỗi tầng) |
| Mẫu nguồn R1 (seed 0, cố định) | `prep_nih_adults.py ... --mode r1` | `data/processed/nih_r1/` 8.092 ảnh = 2.023 dương + 6.069 âm, 4 fold |
| Tải ảnh (HF, chỉ ảnh cần) | `fetch_nih_hf.py --manifest data/processed/nih_adults/manifest.csv data/processed/nih_r1/manifest.csv` | 9.888 ảnh, 0 lỗi |
| Kiểm chất lượng + cache 256 px | `qc_nih_images.py --manifest <...>/manifest.csv` | `qc.md`, `qc_sheet.png`, `x256.npz` mỗi thư mục |
| Đặc trưng probe T6 | `extract_nih_feats.py` (2 lệnh, xem docstring) | `outputs/nih_feats/resnet18_in_{peds,adults}.npz` |
| Kiểm gần trùng K1 | `diagnose.py k1-neardup --feature-check` | `outputs/p1_k1/_neardup.md`: 0/211 (xem giới hạn ở DATA_CHECK) |

## 1. Checkpoint T1: KHÔNG chạy lại (nhóm chốt 2026-12-12)

Dùng 24 `best.pt` GỐC của T1 (12 M1 + 12 null `nall`, seed 0–2) do Đạt gửi: chép vào `outputs/p1_t1/<run>/best.pt` (máy) và `modal volume put cxr-drr-outputs outputs/p1_t1 p1_t1` (cho K1). Khi đó T6 dùng `--out-root outputs/p1_t1` và có thể chấm nhi vào `outputs/nih/consolidation` như cũ. Phần dưới chỉ là phương án dự phòng.

### (Dự phòng) chạy lại

Máy nhóm không còn `best.pt` của T1. Nếu Đạt gửi được 24 `best.pt` gốc (12 M1 + 12 null `nall`, seed 0–2) thì bỏ bước này, đặt chúng vào `outputs/p1_t1/<run>/`, và dùng `--init-root outputs/p1_t1` ở K1, `--out-root outputs/p1_t1` ở T6.

```powershell
& $M run cloud/modal_suite.py::suite --suite-file configs/suites/p1_t1_ckpt_rerun.yaml --dry-run     # 24 run
& $M run --detach cloud/modal_suite.py::suite --suite-file configs/suites/p1_t1_ckpt_rerun.yaml
& $M volume get cxr-drr-outputs p1_t1_rerun outputs/                                                 # ~1,1 GB (best.pt + last.pt)
```
Kiểm tái lập (mô tả): AUROC VinDr TB 12 run M1 so với T1 gốc 0,615; null ~0,5.

## 2. T6 (chỉ suy luận; CPU được, vài chục phút; dùng best.pt GỐC của T1; ĐÃ CHẠY 2026-12-13, kết quả ở spec T6 mục 7)

```powershell
# NHI: chấm lại vào thư mục riêng (outputs/nih_t1; --all bỏ qua run trùng tên ở outputs/nih/consolidation nên cần --out khác)
& $PY scripts/eval_nih.py --sign consolidation --all --out-root outputs/p1_t1 --out outputs/nih_t1
# NGƯỜI LỚN: thư mục --out RIÊNG
& $PY scripts/eval_nih.py --sign consolidation --all --out-root outputs/p1_t1 --manifest data/processed/nih_adults/manifest.csv `
      --cache data/processed/nih_adults/x256.npz --min-age 18 --max-age 200 --label "NIH người lớn" --out outputs/nih_adults
& $PY scripts/diagnose.py m1-nih-age --out-root outputs/p1_t1 --peds-dir outputs/nih_t1/consolidation `
      --adult-dir outputs/nih_adults/consolidation --out outputs/p1_t1/_diag_m1_nih_age.md
```
Chỉ dùng bản chạy lại (`outputs/p1_t1_rerun`, mục 1 dự phòng) nếu không nhận đủ 24 `best.pt` gốc; khi đó đổi `--out-root` và thư mục `--out` thành `..._t1rerun`. Kết luận đọc theo spec mục 5 + (f). Điền spec mục 7.

## 3. K1 (Modal; 15 ô, ~5 phút/ô trên L4)

```powershell
& $M volume put cxr-drr-data data/processed/nih_peds/manifest.csv processed/nih_peds/manifest.csv
& $M volume put cxr-drr-data data/processed/nih_peds/x256.npz processed/nih_peds/x256.npz
& $M run cloud/modal_suite.py::smoke --suite-file configs/suites/p1_k1.yaml --only k1_t0              # 20 bước, ghi outputs/modal_smoke; số không dùng
& $M run --detach cloud/modal_suite.py::suite --suite-file configs/suites/p1_k1.yaml
& $M volume get cxr-drr-outputs p1_k1 outputs/
& $PY scripts/summarize_k1.py --root outputs/p1_k1                                                     # cần outputs/p1_k1/_neardup.md (đã có)
```
`init-root` trong suite là `outputs/p1_t1` (24 `best.pt` GỐC, phải có trên Volume: `modal volume put cxr-drr-outputs outputs/p1_t1 p1_t1`, mục 1). Chỉ đổi thành `outputs/p1_t1_rerun` nếu dùng bản chạy lại (dự phòng). Train_k1 kiểm loại checkpoint (a0, N tất cả, nhãn xáo đúng) và dừng nếu sai.

## 4. R1 (Modal; 16 run, ~10 phút/run)

```powershell
& $M volume put cxr-drr-data data/processed/nih_r1/manifest.csv processed/nih_r1/manifest.csv
& $M volume put cxr-drr-data data/processed/nih_r1/x256.npz processed/nih_r1/x256.npz
& $M run cloud/modal_suite.py::smoke --suite-file configs/suites/p1_r1.yaml --only r1_f0               # 2 epoch, 2.000 ảnh
& $M run --detach cloud/modal_suite.py::suite --suite-file configs/suites/p1_r1.yaml
& $M volume get cxr-drr-outputs p1_r1 outputs/
& $PY scripts/summarize_r1.py --r1-root outputs/p1_r1 --m1-root outputs/p1_t1                          # M1 = T1 GỐC (predictions có sẵn)
```
R1 không phụ thuộc bước 1 (M1 so sánh là T1 gốc), nên chạy song song được.

## 5. Sau cùng
- Điền mục 7–8 ba spec; `docs/DECISIONS.md`.
- Xoá Volume có VinDr (`& $M volume delete cxr-drr-data` sau khi đã lấy hết kết quả) và ghi ngày vào `docs/ACCESS_REGISTER.md` (cam kết DUA).

## 6. K2 và X1 (viết 2026-12-14; chạy local; chạy được sau khi nhóm duyệt spec tương ứng)
```powershell
# K2: khởi tạo từ R1 thật + K nhãn đích (spec P1-K2; cần outputs/p1_r1 có best.pt của 12 run R1 và outputs/p1_k1)
& $PY scripts/run_suite.py configs/suites/p1_k2.yaml --dry-run      # 15 ô
& $PY scripts/run_suite.py configs/suites/p1_k2.yaml
& $PY scripts/summarize_k2.py --k1-root outputs/p1_k1 --root outputs/p1_k2
# X1a/b/c: lệnh ở docs/specs/P1-X1-controls.md mục 5
```
