Bản nháp báo cáo ĐACN (HK261) - cấu trúc theo mẫu 242__ACN_117_2211027.

Biên dịch: pdflatex main -> biber main -> pdflatex main -> pdflatex main
(Overleaf: Compiler pdfLaTeX; biblatex dùng backend biber.)

Lệnh khuyến nghị, chạy trong thư mục report:
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk tự chạy Biber và chạy lại pdfLaTeX khi trích dẫn/tham chiếu cần cập nhật.
Nếu không có latexmk, dùng đủ bốn bước biên dịch ở trên; không dùng bibtex main.
Sau khi sửa outro/reference.bib, cần chạy lại Biber, không chỉ pdfLaTeX.

Đầu ra mới là main.pdf. DACN_report.pdf là bản lưu riêng, không tự cập nhật khi
biên dịch main.tex. Khi kiểm tra sửa đổi, mở main.pdf để tránh đọc nhầm bản cũ.
Nếu trình xem vẫn giữ bản cũ, đóng rồi mở lại main.pdf.

So với mẫu, chỉ sửa 2 lỗi của bản mẫu để biên dịch sạch:
  1. bỏ \usepackage{natbib} (xung đột với biblatex);
  2. \begin{left} -> \begin{flushleft} ở Lời cam đoan / Lời cảm ơn / Tóm tắt.

Chỗ cần điền: tìm "\todo" (hiện chữ đỏ trong PDF) - ngày ký, số B0 cross-fit/strict
của đông đặc (outputs/b0/b0.md), bảng kết quả T1/T3, phân công nhiệm vụ.

Contents/ThuNghiemSoBo.tex = phần thử nghiệm sơ bộ COVID-19 (Giai đoạn 0); bỏ dòng
\input{Contents/ThuNghiemSoBo} trong Contents/ThucNghiem.tex nếu không muốn giữ.

scripts_fig/make_figures.py sinh lại các hình trong Images/figs:
  python scripts_fig/make_figures.py <đường dẫn repo cxr-drr-da-v2>
