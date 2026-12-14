"""Một điểm vào cho các kiểm tra sau huấn luyện (không huấn luyện lại; dùng best.pt/predictions của run đã có).

    python scripts/diagnose.py confounds         --runs RUN [RUN ...]   # điểm có bị giải thích bởi yếu tố ngoài tổn thương (tuổi, độ sáng...)?
    python scripts/diagnose.py gradcam           --runs RUN [RUN ...]   # CAM có chỉ vào tổn thương (hộp/mask)?
    python scripts/diagnose.py occlusion         --runs RUN [RUN ...]   # che vùng tổn thương/vùng ảnh: điểm giảm bao nhiêu?
    python scripts/diagnose.py label-sensitivity DIR [--arm a0]         # độ nhạy theo định nghĩa nhãn (không cần torch)
    python scripts/diagnose.py m1-history        --out-root outputs/p1_t1  # lịch sử target_val theo epoch của run M1 (không cần torch)
    python scripts/diagnose.py m1-strata         --out-root outputs/p1_t1  # M1 và B0 metadata theo tầng MONOCHROME1/tuổi (cần manifest VinDr)
    python scripts/diagnose.py m1-stack          --out-root outputs/p1_t1  # M1 có bổ sung thông tin cho B0 metadata không? (cần manifest VinDr)
    python scripts/diagnose.py m1-nih-age        --out-root outputs/p1_t1  # AUROC của M1 theo tuổi trên NIH nhi + người lớn (P1-T6; cần kết quả eval_nih)
    python scripts/diagnose.py k1-neardup                                 # P1-K1: ảnh gần trùng giữa các fold đích VinDr (CPU, cần PNG VinDr)
    python scripts/diagnose.py x1a --sign S --out-root R --nih-dir D      # P1-X1a: đối chứng NIH nhi (probe ImageNet, stack metadata); CPU
    python scripts/diagnose.py x1b --a-root outputs/p1_t3 --b-root outputs/p1_t1   # P1-X1b: đặc hiệu giữa tràn dịch và đông đặc (chấm 24 run: GPU)
    python scripts/diagnose.py x1c --out-root outputs/p1_t1               # P1-X1c: gộp che hộp (sau `diagnose.py occlusion`)
Cờ còn lại chuyển nguyên cho script con (xem --help của từng lệnh: `diagnose.py gradcam --help`). Mã ở scripts/diag/.
"""
import runpy
import sys
from pathlib import Path

CMDS = {"confounds": "confounds", "gradcam": "gradcam", "occlusion": "occlusion", "label-sensitivity": "label_sensitivity",
        "m1-history": "m1_history", "m1-strata": "m1_strata", "m1-stack": "m1_stack",
        "m1-nih-age": "m1_nih_age", "k1-neardup": "k1_neardup",
        "x1a": "x1a_controls", "x1b": "x1b_cross_sign", "x1c": "x1c_occlusion_agg"}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CMDS:
        sys.exit(__doc__)
    name = CMDS[sys.argv[1]]
    script = Path(__file__).resolve().parent / "diag" / f"{name}.py"
    sys.argv = [f"diagnose.py {sys.argv[1]}"] + sys.argv[2:]
    runpy.run_path(str(script), run_name="__main__")
