"""Chọn ca ĐỐI CHỨNG cho mask giả tràn khí (đo khí dương giả; KHÔNG dùng làm nhãn âm huấn luyện).

    python scripts/select_ptx_controls.py --dry-run     # chỉ đếm, không mạng, không ghi
    python scripts/select_ptx_controls.py               # tra kích thước + SHA-256 CT trên Hugging Face, ghi kế hoạch
    python scripts/make_ptx_masks.py --extra-plan <work_dir>/controls/control_plan.json --only-extra --png

Đối chứng: CT ReX không có finding 2g, báo cáo có câu phủ định tràn khí rõ ràng (negatives.NEG_CONFIRMED), khác bệnh nhân với mọi
ca trong rex_download_plan.json. Hai nhóm (configs/masks/pneumothorax_eval.yaml: controls_per_group, controls_seed):
plain, và hard = báo cáo khẳng định khí thũng/bóng khí/bleb. Mỗi bệnh nhân một CT.
Đầu ra (tên volume, dưới work_dir, ngoài git, không commit): controls/control_plan.json, controls/controls.csv.
Không ghi câu báo cáo. Cần `hf auth login` (trừ --dry-run).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drr_pipeline import rex as R  # noqa: E402
from drr_pipeline.masks import controls as C  # noqa: E402
from drr_pipeline.masks import storage as S  # noqa: E402

EVAL_CONFIG = ROOT / "configs/masks/pneumothorax_eval.yaml"


def ct_lookup(names, sources, api=None):
    """{volume_name: file_record} cho CT có trên kho ở revision cố định."""
    from download_rex import matching_ct_files, original_ct_path
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    paths = {n: original_ct_path(n) for n in names}
    found = matching_ct_files(api, sources, list(paths.values()))
    return {n: found[p] for n, p in paths.items() if p in found}


def main(argv=None, api=None):
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storage", type=Path, default=S.DEFAULT_STORAGE)
    ap.add_argument("--eval-config", type=Path, default=EVAL_CONFIG)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = S.load_storage(a.storage)
    ev = yaml.safe_load(a.eval_config.read_text(encoding="utf8"))
    n, seed = int(ev["controls_per_group"]), int(ev["controls_seed"])
    rex_root, work = cfg["rex_root"], cfg["work_dir"]
    raw = rex_root / "raw/rexgroundingct"
    data, reports = R.load(raw / "dataset.json"), R.load(raw / "reports_dataset.json")
    plan = json.loads((rex_root / "manifests/rex_download_plan.json").read_text(encoding="utf-8-sig"))
    sources = json.loads((ROOT / "configs/rex_sources.json").read_text(encoding="utf8"))
    if plan["sources"] != sources:
        raise SystemExit("rex_download_plan.json khác revision trong configs/rex_sources.json")

    cands = C.candidates(R.iter_entries(data, splits=None), reports)
    # chỉ CT-RATE train/valid mới có đường dẫn CT gốc
    cands = [c for c in cands if c["volume_name"].startswith(("train_", "valid_"))]
    ordered = C.pick(cands, n, seed, exclude_patients={j["patient_id"] for j in plan["jobs"]},
                     exclude_volumes={j["volume_name"] for j in plan["jobs"]})
    by_g = {g: sum(c["group"] == g for c in ordered) for g in ("plain", "hard")}
    print(f"ứng viên phủ định rõ: {len(cands)}; sau khi bỏ bệnh nhân trùng, mỗi bệnh nhân 1 CT: plain {by_g['plain']}, hard {by_g['hard']}")
    if a.dry_run:
        pre = C.take(ordered, n)
        print(f"[dry-run] sẽ tra {len(pre)} CT (+ dự phòng nếu thiếu trên kho); không mạng, không ghi")
        return 0

    chosen, tried = [], 0
    for k in (n, 2 * n, 4 * n, None):                   # tra dần, chỉ thêm ca dự phòng khi thiếu CT
        head = []
        cnt = {"plain": 0, "hard": 0}
        for c in ordered:
            if k is None or cnt[c["group"]] < k:
                head.append(c)
                cnt[c["group"]] += 1
        recs = ct_lookup([c["volume_name"] for c in head], sources, api)
        tried = len(head)
        chosen = C.take(ordered, n, available=set(recs))
        if all(sum(c["group"] == g for c in chosen) >= min(n, by_g[g]) for g in ("plain", "hard")):
            break
    jobs = [{"volume_name": c["volume_name"], "patient_id": c["patient_id"], "split": c["source_split"],
             "source_split": c["source_split"], "channels": [], "mask": None, "ct": recs[c["volume_name"]],
             "control_group": c["group"]} for c in chosen]
    out = work / "controls"
    state = S.RunState(work)
    plan_path, csv_path = out / "control_plan.json", out / "controls.csv"
    for p in (plan_path, csv_path):
        state.own(p)
        state.own(p.with_name(p.name + ".tmp"))
    S.atomic_write_json(plan_path, {"sources": sources, "seed": seed, "per_group": n, "jobs": jobs})
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["volume_name", "patient_id", "source_split", "group"])
    for c in chosen:
        w.writerow([c["volume_name"], c["patient_id"], c["source_split"], c["group"]])
    S.atomic_write_bytes(csv_path, buf.getvalue().encode("utf8"))
    gb = sum(j["ct"]["size"] for j in jobs) / 1e9
    print(f"đã tra {tried} CT; chọn plain {sum(c['group'] == 'plain' for c in chosen)}, hard {sum(c['group'] == 'hard' for c in chosen)}; "
          f"CT tổng {gb:.2f} GB (tải lần lượt từng ca, xoá sau ca)\nghi {plan_path}\n    {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
