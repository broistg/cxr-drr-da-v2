"""Tổng kết mask giả tràn khí theo tiêu chí viết trước (configs/masks/pneumothorax_eval.yaml, docs/specs/PTX_MASK_EVAL.md).

    python scripts/summarize_ptx_masks.py

Chỉ đọc: state.json, out/metrics/*.json, controls/controls.csv trong work_dir và rex_download_plan.json trong rex_root.
Chỉ lấy ca "done" với ĐÚNG cấu hình hiện tại (cùng mã config_sha như make_ptx_masks.py). Còn ca nào chưa xong hoặc lỗi
(trong state, danh sách đối chứng hoặc kế hoạch tải) thì kết luận là "CHƯA ĐỦ DỮ LIỆU".Ca đã dùng để tìm lỗi/sửa thuật toán (báo riêng, không tính vào kết luận): work_dir/dev_cases.txt (mỗi dòng một volume,
ngoài git) và/hoặc --dev-cases.
Ghi work_dir/summary/ptx_eval.{json,md} (có tên volume: ngoài git, không commit).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drr_pipeline.masks import controls as C  # noqa: E402
from drr_pipeline.masks import pneumothorax as P  # noqa: E402
from drr_pipeline.masks import storage as S  # noqa: E402

EVAL_CONFIG = ROOT / "configs/masks/pneumothorax_eval.yaml"


def _f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def render(res: dict, n_missing: int) -> str:
    c = res["criteria"]
    L = [f"# Mask giả tràn khí: tổng kết (nguồn {res['source']})", "",
         f"Tiêu chí (viết trước): phát hiện = trùng ReX >= {c['detect_min_tp_ml']} mL; dương giả đối chứng = mask >= {c['control_fp_ml']} mL; "
         f"dùng được nếu phát hiện >= {c['min_detect_frac']:.0%} ca độc lập VÀ dương giả <= {c['max_control_fp_frac']:.0%} đối chứng.", ""]
    for k, title in (("independent", "Ca ReX 2g độc lập"), ("dev", "Ca ReX 2g dùng để sửa thuật toán (không tính)")):
        rows = res["positives"][k]
        L += [f"## {title}: phát hiện {sum(r['detected'] for r in rows)}/{len(rows)}", "",
              "| volume | ReX mL | dự đoán mL | trùng mL | phát hiện |", "|---|---|---|---|---|"]
        L += [f"| {r['volume_name']} | {_f(r['ref_ml'], 1)} | {_f(r['pred_ml'], 1)} | {_f(r['tp_ml'], 1)} | {'có' if r['detected'] else 'không'} |"
              for r in rows] + [""]
    for g in ("plain", "hard"):
        rows = res["controls"][g]
        L += [f"## Đối chứng {g}: dương giả {sum(r['false_positive'] for r in rows)}/{len(rows)}", "",
              "| volume | dự đoán mL |", "|---|---|"]
        L += [f"| {r['volume_name']} | {_f(r['pred_ml'], 1)} |" for r in rows] + [""]
    v = res["usable"]
    L += [f"Phát hiện (độc lập): {_f(res['detect_frac_independent'])}; dương giả đối chứng: {_f(res['control_fp_frac'])} "
          f"(plain {_f(res['control_fp_frac_by_group']['plain'])}, hard {_f(res['control_fp_frac_by_group']['hard'])})",
          f"Kết luận theo tiêu chí: {'CHƯA ĐỦ DỮ LIỆU' if v is None else ('DÙNG ĐƯỢC' if v else 'KHÔNG ĐẠT')}"]
    if n_missing:
        L.append(f"Cảnh báo: {n_missing} ca chưa xong với cấu hình hiện tại (thiếu trong bảng).")
    return "\n".join(L) + "\n"


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storage", type=Path, default=S.DEFAULT_STORAGE)
    ap.add_argument("--config", type=Path, default=P.DEFAULT_CONFIG)
    ap.add_argument("--eval-config", type=Path, default=EVAL_CONFIG)
    ap.add_argument("--source", default="hu")
    ap.add_argument("--dev-cases", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = S.load_storage(a.storage)
    work = cfg["work_dir"]
    crit = yaml.safe_load(a.eval_config.read_text(encoding="utf8"))
    sha = P.config_sha(P.load_config(a.config), [a.source])
    dev = list(a.dev_cases)
    dev_file = work / "dev_cases.txt"
    if dev_file.exists():
        dev += [l.strip() for l in dev_file.read_text(encoding="utf8").splitlines() if l.strip()]
    state = json.loads((work / "state.json").read_text(encoding="utf8"))
    groups = {}
    ctl_csv = work / "controls/controls.csv"
    if ctl_csv.exists():
        with open(ctl_csv, encoding="utf8", newline="") as f:
            groups = {r["volume_name"]: r["group"] for r in csv.DictReader(f)}
    recs, missing = [], 0
    for name, case in state.get("cases", {}).items():
        if case.get("status") != "done" or case.get("config_sha") != sha:
            missing += 1
            continue
        mp = work / "out/metrics" / (name.removesuffix(".nii.gz") + ".json")
        if mp.exists():
            recs.append(json.loads(mp.read_text(encoding="utf8")))
        else:
            missing += 1
    planned = set(groups)                                  # ca phải có: đối chứng đã chọn + ca ReX 2g trong kế hoạch tải
    plan_file = cfg["rex_root"] / "manifests/rex_download_plan.json"
    if plan_file.exists():
        plan = json.loads(plan_file.read_text(encoding="utf-8-sig"))
        planned |= {j["volume_name"] for j in plan["jobs"]
                    if any(c["sign"] == "pneumothorax" for c in j.get("channels", []))}
    missing += len(planned - set(state.get("cases", {})))
    res = C.summarize(recs, groups, dev, crit, a.source)
    res["config_sha"], res["cases_not_done"] = sha, missing
    if missing:                                            # tiêu chí chỉ áp dụng khi mọi ca đã xong: không kết luận trên một phần
        res["usable"] = None
    md = render(res, missing)
    out = work / "summary"
    st = S.RunState(work)
    for p in (out / "ptx_eval.json", out / "ptx_eval.md"):
        st.own(p)
        st.own(p.with_name(p.name + ".tmp"))
    S.atomic_write_json(out / "ptx_eval.json", res)
    S.atomic_write_bytes(out / "ptx_eval.md", md.encode("utf8"))
    print(md)
    print(f"ghi {out / 'ptx_eval.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
