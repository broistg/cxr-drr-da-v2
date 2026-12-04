"""Gói bằng chứng sau khi chạy xong một suite (docs/specs/P1-LMMD-m5-v2.md mục 9): đối chiếu run với suite, kiểm mã băm đầu ra và đầu vào, kiểm
một phiên bản mã duy nhất, rồi ghi EVIDENCE.json + EVIDENCE.md cạnh các run. ``verify`` cho người khác kiểm lại từ đầu, kể cả việc tính lại bảng
tổng hợp từ predictions và so với bảng đã lưu.

Không huấn luyện, không đổi số liệu; chỉ đọc và ghi thêm tệp EVIDENCE.*.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import lmmd_summary as LS
from . import provenance as PV

REQUIRED = ("metrics.json", "provenance.json", "SHA256SUMS", "predictions_test.csv", "predictions_test_last.csv", "best.pt", "last.pt")
_NAME = re.compile(r"^(?P<v>.+)_f(?P<f>\d+)_cf(?P<t>\d+)$")


def expected_runs(suite_path: Path, variants: Optional[List[str]] = None) -> List[tuple]:
    """[(biến thể, seed, fold nguồn, fold đích)] theo suite (cùng hàm khai triển với run_suite.py và Modal). ``variants``: chỉ các biến thể
    đã chạy khi dừng sớm theo cổng của spec (mục 3b); None = cả suite."""
    from . import suite as S
    out = []
    for j in S.expand(S.load_suite(Path(suite_path))):
        m = _NAME.match(j["variant"])
        if m and (variants is None or m["v"] in variants):
            out.append((m["v"], int(j["seed"]), int(m["f"]), int(m["t"])))
    return out


def _approx_equal(a, b, tol=1e-9) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_approx_equal(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_approx_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tol or (a != a and b != b)
    return a == b


def collect(runs_dir: Path, suite_path: Optional[Path] = None, split_checksums: Optional[Path] = None, sign: Optional[str] = None,
            variants: Optional[List[str]] = None) -> dict:
    runs_dir = Path(runs_dir)
    dirs = sorted(p.parent for p in runs_dir.glob("*/metrics.json"))
    problems: List[str] = []
    rows, code, git, dirty, resumed = [], {}, {}, [], []
    inputs: Dict[str, set] = {}
    absent: set = set()
    found = []
    env = {"gpu": set(), "torch": set(), "python": set()}
    for d in dirs:
        miss = [f for f in REQUIRED if not (d / f).exists()]
        if miss:
            problems.append(f"{d.name}: thiếu {', '.join(miss)}")
        problems += PV.verify_sums(d)
        m = json.loads((d / "metrics.json").read_text(encoding="utf8"))
        a = m["args"]
        v = LS.variant_of(a)
        found.append((v, int(a["seed"]), int(a["val_fold"]), int(a["target_fold"])) if v else None)
        row = {"run": d.name, "variant": v, "seed": a.get("seed"), "val_fold": a.get("val_fold"), "target_fold": a.get("target_fold"),
               "best_epoch": m.get("best_epoch"), "epochs_run": m.get("epochs_run"), "source_val_auroc": m.get("source_val_auroc"),
               "test_auroc": (m.get("test") or {}).get("auroc"), "test_last_auroc": (m.get("test_last_epoch") or {}).get("auroc"),
               "sha256": {f: PV.sha256_file(d / f) for f in ("metrics.json", "predictions_test.csv", "predictions_test_last.csv") if (d / f).exists()}}
        pp = d / "provenance.json"
        if pp.exists():
            p = json.loads(pp.read_text(encoding="utf8"))
            code.setdefault(p["code_tree_sha256"], []).append(d.name)
            g = p.get("git") or {}
            git.setdefault(g.get("sha"), []).append(d.name)
            if g.get("dirty"):
                dirty.append(d.name)
            if p.get("code_changed_on_resume"):
                problems.append(f"{d.name}: mã đã đổi giữa hai lần chạy tiếp (code_changed_on_resume)")
            if p.get("resumes"):
                resumed.append(d.name)
            for k, x in (p.get("inputs") or {}).items():
                inputs.setdefault(k, set()).add(x.get("sha256") or x.get("listing_sha256") or x.get("kind"))
                if x.get("kind") == "missing":
                    absent.add(k)
            e = p.get("environment") or {}
            for k in env:
                if e.get(k):
                    env[k].add(str(e[k]))
            row["row_provenance"] = {"git": g.get("sha"), "code": p["code_tree_sha256"][:12]}
        rows.append(row)
    if len(code) > 1:
        problems.append(f"CÓ {len(code)} phiên bản mã khác nhau trong cùng suite: " + "; ".join(f"{h[:12]}×{len(r)}" for h, r in code.items()))
    problems += [f"đầu vào '{k}' không tồn tại lúc chạy (không có mã băm để chứng minh)" for k in sorted(absent)]
    for k, s in inputs.items():
        if len(s) > 1:
            problems.append(f"đầu vào '{k}' khác nhau giữa các run ({len(s)} mã băm)")
    chk = {}
    if split_checksums and Path(split_checksums).exists():
        known = json.loads(Path(split_checksums).read_text(encoding="utf8"))
        for name in ("splits", "crossfit"):
            for d in dirs[:1]:
                pr = json.loads((d / "provenance.json").read_text(encoding="utf8")) if (d / "provenance.json").exists() else {}
                inp = (pr.get("inputs") or {}).get(name) or {}
                path = (inp.get("path") or "").replace("\\", "/")
                ref = next((h for k, h in known.items() if path.endswith(k.split("data/", 1)[-1])), None)
                chk[name] = {"path": path, "sha256": inp.get("sha256"), "registered": ref, "match": bool(ref and ref == inp.get("sha256"))}
                if not chk[name]["match"]:
                    problems.append(f"đầu vào '{name}' KHÔNG khớp mã băm đã đăng ký trong split_checksums.json")
    exp = None
    if suite_path:
        want = expected_runs(suite_path, variants)
        have = [f for f in found if f]
        exp = {"expected": len(want), "found": len(have), "missing": [list(x) for x in sorted(set(want) - set(have))],
               "unexpected": [list(x) for x in sorted(set(have) - set(want))], "duplicates": len(have) - len(set(have))}
        if exp["missing"] or exp["unexpected"] or exp["duplicates"]:
            problems.append(f"run không khớp suite: thiếu {len(exp['missing'])}, ngoài suite {len(exp['unexpected'])}, trùng {exp['duplicates']}")
    return {"n_runs": len(dirs), "variants_checked": variants, "runs": rows, "suite_check": exp, "split_check": chk, "code_versions": {h: len(r) for h, r in code.items()},
            "git": {str(k): len(v) for k, v in git.items()}, "dirty_runs": len(dirty), "resumed_runs": resumed,
            "environment": {k: sorted(v) for k, v in env.items()}, "problems": problems}


def write_bundle(runs_dir: Path, report: dict, spec_path: Optional[Path], suite_path: Optional[Path], sign: str, pairing: str) -> Path:
    runs_dir = Path(runs_dir)
    summ = runs_dir / f"_summary_{sign}.json"
    files = {"spec": spec_path, "suite": suite_path, "summary_json": summ if summ.exists() else None,
             "summary_md": (runs_dir / f"_summary_{sign}.md") if (runs_dir / f"_summary_{sign}.md").exists() else None}
    ev = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sign": sign, "pairing": pairing,
          "files": {k: ({"path": str(v), "sha256": PV.sha256_file(Path(v), normalize_eol=True)} if v and Path(v).exists() else None) for k, v in files.items()},
          "report": report}
    (runs_dir / "EVIDENCE.json").write_text(json.dumps(ev, indent=1, ensure_ascii=False), encoding="utf8")
    ok = not report["problems"]
    L = [f"# Bằng chứng: {sign} ({runs_dir.name}) — {'ĐẠT' if ok else 'CÓ VẤN ĐỀ'}", "", f"Tạo lúc {ev['created_utc']} (UTC). Ghép fold: {pairing}.", ""]
    L += [f"- Run tìm thấy: {report['n_runs']}" + (f" / cần {report['suite_check']['expected']}" if report["suite_check"] else "")]
    if report.get("variants_checked"):
        L += [f"- **Dừng sớm theo cổng đăng ký trước:** chỉ đối chiếu các biến thể đã chạy: {', '.join(report['variants_checked'])}. Biến thể còn lại KHÔNG chạy; mọi kết luận phải ghi rõ điều đó."]
    L += [f"- Phiên bản mã: {len(report['code_versions'])} (mã băm cây mã nguồn: " + ", ".join(h[:12] for h in report["code_versions"]) + ")"]
    L += [f"- Commit: {', '.join(report['git'])}; run chạy khi cây làm việc có sửa (dirty): {report['dirty_runs']}"]
    L += [f"- Run chạy tiếp sau ngắt: {len(report['resumed_runs'])}", f"- GPU: {', '.join(report['environment']['gpu']) or '-'}; torch: {', '.join(report['environment']['torch']) or '-'}"]
    for k, v in (report["split_check"] or {}).items():
        L += [f"- Đầu vào {k}: {'khớp' if v['match'] else 'KHÔNG KHỚP'} mã băm đăng ký ({(v['sha256'] or '-')[:12]})"]
    for k, v in ev["files"].items():
        L += [f"- {k}: " + (f"`{v['path']}` sha256 `{v['sha256'][:16]}…`" if v else "không có")]
    L += ["", "## Vấn đề", ""] + ([f"- {p}" for p in report["problems"]] or ["Không có."])
    L += ["", "Kiểm lại độc lập: `python scripts/seal_evidence.py --verify --runs-dir <thư mục> ...` hoặc `sha256sum -c SHA256SUMS` trong từng run."]
    (runs_dir / "EVIDENCE.md").write_text("\n".join(L) + "\n", encoding="utf8")
    return runs_dir / "EVIDENCE.json"


def verify(runs_dir: Path, sign: str, pairing: str = "paired", n_boot: int = 2000) -> List[str]:
    """Kiểm lại từ đầu: mã băm từng run, mã băm tệp trong EVIDENCE.json, và tính lại bảng tổng hợp từ predictions so với bảng đã lưu."""
    runs_dir = Path(runs_dir)
    problems: List[str] = []
    evp = runs_dir / "EVIDENCE.json"
    if not evp.exists():
        return ["thiếu EVIDENCE.json"]
    ev = json.loads(evp.read_text(encoding="utf8"))
    for d in sorted(p.parent for p in runs_dir.glob("*/metrics.json")):
        problems += PV.verify_sums(d)
    for k, v in ev["files"].items():
        if v and (not Path(v["path"]).exists() or PV.sha256_file(Path(v["path"]), normalize_eol=True) != v["sha256"]):
            problems.append(f"{k}: tệp thiếu hoặc khác với lúc niêm phong ({v['path']})")
    saved = runs_dir / f"_summary_{sign}.json"
    if saved.exists():
        fresh = json.loads(json.dumps(LS.summarize(LS.read_runs(runs_dir, sign), pairing, n_boot)))
        if not _approx_equal(fresh, json.loads(saved.read_text(encoding="utf8")), 1e-9):
            problems.append("bảng tổng hợp tính lại từ predictions KHÁC bảng đã lưu (bootstrap cố định hạt giống nên lẽ ra phải trùng)")
    return problems
