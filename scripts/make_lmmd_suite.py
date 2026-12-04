"""Sinh tệp suite (scripts/run_suite.py) cho M1, M5, M5c và null B1 của một dấu hiệu, theo PROTOCOL (4 fold CT × 3 seed) và cross-fit (D59).

    python scripts/make_lmmd_suite.py --sign consolidation --arm-tag Rm                     # ghi configs/experiments/p1_lmmd_consolidation_Rm.yaml
    python scripts/run_suite.py configs/experiments/p1_lmmd_consolidation_Rm.yaml --dry-run # xem lệnh
    python scripts/run_suite.py configs/experiments/p1_lmmd_consolidation_Rm.yaml           # chạy (máy có DRR + GPU)

Biến thể (đúng định nghĩa bảng phương pháp):
  M1  : --arm a0                              ResNet-18 ImageNet, học trên DRR, thử trực tiếp
  M5  : --arm a1 --gamma 1 --warmup-epochs 10 + LMMD (nhãn giả mềm cho ảnh đích)
  M5c : --arm a1 --gamma 0 --warmup-epochs 10 LMMD tắt; ảnh đích vẫn đi qua BatchNorm ở chế độ train nên KHÔNG phải source-only sạch
  B1  : M1 + --shuffle-labels                 null (≥ 12 run)
Tuỳ chọn --null-m5 thêm null của M5 (M5 + nhãn xáo) để đọc "thật − null" cho chính M5.

GHÉP FOLD NGUỒN × FOLD ĐÍCH: CHƯA CHỐT (RUNBOOK_P1_NEG mục C). Hai lựa chọn:
  --pairing paired : fold đích t dùng fold CT nguồn t mod 4 (5 tổ hợp × 3 seed = 15 run mỗi biến thể; fold nguồn 0 lặp hai lần)
  --pairing full   : mọi (fold nguồn, fold đích) (20 tổ hợp × 3 seed = 60 run mỗi biến thể)
Nhóm chọn một rồi giữ nguyên cho mọi biến thể và mọi dấu hiệu (so sánh ghép cặp với M1 cần cùng tổ hợp).
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "M1": {"arm": "a0"},
    "M5": {"arm": "a1", "gamma": 1, "warmup-epochs": 10},
    "M5c": {"arm": "a1", "gamma": 0, "warmup-epochs": 10},
    "B1": {"arm": "a0", "shuffle-labels": True},
}


def fold_pairs(pairing: str, n_src: int, n_tgt: int):
    if pairing == "paired":
        return [(t % n_src, t) for t in range(n_tgt)]
    return [(s, t) for s in range(n_src) for t in range(n_tgt)]


def default_out_dir(arm_tag: str) -> str:
    """Mỗi nhánh nguồn âm một thư mục: tên run không chứa tên tệp fold, chung thư mục thì --skip-if-done bỏ qua nhầm run của nhánh sau."""
    return "outputs/p1_lmmd" if arm_tag == "Rm" else f"outputs/p1_lmmd_{arm_tag}"


def build_suite(sign: str, arm_tag: str, pairing: str, n_src: int = 4, n_tgt: int = 5, seeds=(0, 1, 2), null_m5: bool = False,
                drr_out: str = None, crossfit: str = "data/processed/vindr_pcxr/crossfit.csv",
                vindr_dir: str = "data/processed/vindr_pcxr", out_dir: str = None, only=None) -> dict:
    out_dir = out_dir or default_out_dir(arm_tag)
    drr_out = drr_out or f"data/processed/drr/{sign}"     # bố cục của run_rex_stream.py / sync_drr_hf.py pull: <gốc>/<dấu hiệu>/cache/<profile>/<view>
    variants = dict(VARIANTS)
    if null_m5:
        variants["B1_M5"] = {**VARIANTS["M5"], "shuffle-labels": True}
    if only:
        variants = {k: v for k, v in variants.items() if k in only}
    out = []
    for name, args in variants.items():
        for s, t in fold_pairs(pairing, n_src, n_tgt):
            out.append({"name": f"{name}_f{s}_cf{t}", "args": {**args, "val-fold": s, "target-fold": t}})
    return {
        "name": f"p1_lmmd_{sign}_{arm_tag}",
        "description": f"M1/M5/M5c/B1 cho {sign}, nguồn {arm_tag}, ghép fold '{pairing}'. Spec: docs/specs/P1-LMMD-m5-v2.md.",
        "defaults": {"sign": sign, "profile": "moderate", "views": ["ap"], "select": "source_val",
                     "splits": f"data/processed/source_splits/{sign}_{arm_tag}.yaml", "drr-out": drr_out,
                     "crossfit": crossfit, "vindr-dir": vindr_dir, "out-dir": out_dir},
        "seeds": list(seeds),
        "variants": out,
        "diagnostics": [],
        "summary": False,      # summarize_exp1.py chưa đọc tên run có _<dấu hiệu>_cf<k>; tổng hợp bằng scripts/summarize_lmmd.py
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sign", required=True)
    ap.add_argument("--arm-tag", default="Rm", help="nhánh nguồn âm: tệp data/processed/source_splits/<sign>_<tag>.yaml (R, Rm, N)")
    ap.add_argument("--pairing", choices=["paired", "full"], default="paired")
    ap.add_argument("--null-m5", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="chỉ các biến thể này, ví dụ M5 M5c")
    ap.add_argument("--drr-out", default=None, help="mặc định data/processed/drr/<dấu hiệu> (nơi sync_drr_hf.py pull ghi cache)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if not (ROOT / "configs/signs" / f"{a.sign}.yaml").exists():
        sys.exit(f"không có configs/signs/{a.sign}.yaml")
    s = build_suite(a.sign, a.arm_tag, a.pairing, null_m5=a.null_m5, drr_out=a.drr_out, only=a.only)
    s["description"] += f" Thư mục DRR: {s['defaults']['drr-out']}."
    out = a.out or ROOT / "configs/experiments" / f"{s['name']}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(s, allow_unicode=True, sort_keys=False), encoding="utf8")
    n = len(s["variants"]) * len(s["seeds"])
    print(f"ghi {out}: {len(s['variants'])} biến thể × {len(s['seeds'])} seed = {n} run")


if __name__ == "__main__":
    main()
