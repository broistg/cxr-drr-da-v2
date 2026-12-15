Bản nháp báo cáo ĐACN (HK261) - cấu trúc theo mẫu 242__ACN_117_2211027.

Biên dịch: pdflatex main -> biber main -> pdflatex main -> pdflatex main
(Overleaf: Compiler pdfLaTeX; biblatex dùng backend biber.)

So với mẫu, chỉ sửa 2 lỗi của bản mẫu để biên dịch sạch:
  1. bỏ \usepackage{natbib} (xung đột với biblatex);
  2. \begin{left} -> \begin{flushleft} ở Lời cam đoan / Lời cảm ơn / Tóm tắt.

Chỗ cần điền: tìm "\todo" (hiện chữ đỏ trong PDF) - ngày ký, số B0 cross-fit/strict
của đông đặc (outputs/b0/b0.md), bảng kết quả T1/T3, phân công nhiệm vụ.

Contents/ThuNghiemSoBo.tex = phần thử nghiệm sơ bộ COVID-19 (Giai đoạn 0); bỏ dòng
\input{Contents/ThuNghiemSoBo} trong Contents/ThucNghiem.tex nếu không muốn giữ.

scripts_fig/make_figures.py sinh lại các hình trong Images/figs:
  python scripts_fig/make_figures.py <đường dẫn repo cxr-drr-da-v2>
