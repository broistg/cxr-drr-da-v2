# Phân công chạy thí nghiệm giữa các thành viên

Mục đích: mỗi người chạy một phần của cùng một suite, không chạy trùng, rồi gộp kết quả. Cập nhật tệp này khi nhận hoặc đổi phần; commit để cả nhóm thấy.

## Cách chia
`run_suite.py <suite> --shard i/n` chia các run (biến thể x seed) cho n người, **tất định và cân bằng theo chi phí ước lượng** (`suite.shard_jobs`): mọi người tính ra cùng một phần chia từ cùng suite, nên không cần tệp danh sách run. Điều kiện: cả nhóm dùng **cùng n** và **cùng phiên bản suite** (cùng commit; bổ sung hay đổi biến thể làm đổi cách chia). Phần i của n cũng nhận `--only`, nhưng nếu hai người dùng `--only` khác nhau thì cách chia khác nhau: không kết hợp trong lúc chia việc.
Xem phần mình sẽ chạy: `python scripts/run_suite.py <suite> --shard i/n --dry-run`.

## Bảng nhận phần (điền tên, ngày; để trống nếu chưa ai nhận)
Số phần n = ___ (thống nhất trước khi bắt đầu; ghi ngày: ___)

| Suite | Phần | Người chạy | Ngày nhận | Trạng thái (số run xong / tổng) | Đã gửi gói kết quả |
|---|---|---|---|---|---|
| p1_t1_consolidation (84) | 1/n |  |  |  |  |
| p1_t1_consolidation (84) | 2/n |  |  |  |  |
| p1_t1_consolidation (84) | 3/n |  |  |  |  |
| p1_t1_consolidation (84) | 4/n |  |  |  |  |
| p1_t3_effusion (24) | 1/n |  |  |  |  |
| p1_t3_effusion (24) | 2/n |  |  |  |  |
| p1_t5_consolidation (48) | 1/n |  |  |  |  |
| p1_t5_consolidation (48) | 2/n |  |  |  |  |

## Yêu cầu máy chạy
- Cùng commit mã và cùng cấu hình DRR (`configs/drr.yaml`, `configs/signs/*.yaml`, `configs/split_checksums.json`); cache DRR khớp manifest (`qc_drr_rex.py check`).
- Máy có GPU, cache DRR và, với T1/T3 (chấm VinDr trong từng run), ảnh VinDr-PCXR: **chỉ người đã tự ký DUA VinDr-PCXR** được giữ ảnh (`docs/ACCESS_REGISTER.md`); không đưa lên Kaggle, Colab hay nền tảng ngoài.
- Cache DRR chép trực tiếp giữa các máy của nhóm; chưa đẩy lên nền tảng ngoài khi chưa có phản hồi của tác giả CT-RATE (`docs/DRR_SHARING.md`).
- GPU và thư viện khác nhau có thể cho số lệch nhẹ ở cùng seed; ghi GPU của mình ở cột trạng thái.

## Gửi và gộp kết quả
Người chạy (ở gốc repo):
```
python scripts/share_results.py pack --roots outputs/p1_t1 --out ket_qua_<ten>_t1.zip --who <ten>
```
Gói chỉ có kết quả tổng hợp (json, md, `_summary.csv`). Thêm `--include-weights` nếu người nhận cần chấm NIH bằng `eval_nih.py --all` (cần best.pt); thêm `--include-per-image` (điểm theo ảnh, mã ảnh VinDr) **chỉ khi người nhận đã ký DUA**.
Người tổng hợp:
```
python scripts/share_results.py merge --zips ket_qua_a_t1.zip ket_qua_b_t1.zip
python scripts/eval_nih.py --sign consolidation --all --out-root outputs/p1_t1
```
Gộp không ghi đè run đã có; run trùng tên mà tham số khác bị báo xung đột. Tệp zip kết quả không commit.
