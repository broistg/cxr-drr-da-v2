"""Luật đọc báo cáo CT-RATE cho tràn khí màng phổi: trạng thái từng câu, bên, mức độ, cờ; gộp theo volume và theo scan.

Tham số (từ khoá, regex, thứ tự ưu tiên) ở ``configs/report_rules/pneumothorax.yaml``. Chỉ dùng thư viện chuẩn + yaml.
Phủ định dùng lại ``ctrate_normals.clause_negated`` (luật mệnh đề đã kiểm tay cho consolidation/effusion, D60 mục "Kiểm bộ lọc báo cáo
nhánh N"); CHƯA kiểm tay cho tràn khí. Kết quả là đề cử để người đọc duyệt, không phải nhãn.

Trạng thái một mệnh đề nhắc tràn khí, xét theo thứ tự (cái đầu tiên đúng thắng):
  1. uncertain            : có từ nghi ngờ trong cửa sổ quanh thuật ngữ (``hedge``)
  2. historical_or_postop : cửa sổ có từ "đã hết" (``resolved``)
  3. negated              : ``clause_negated`` (sau khi thay cụm "no change in ..." bằng "unchanged")
  4. present              : cửa sổ có từ "hiện tại" (``current``)
  5. historical_or_postop : mệnh đề có ``resolved``, hoặc có ``history`` mà không có ``current``
  6. present
Cửa sổ = đoạn từ dấu phẩy/"and" gần nhất phía trước tới dấu phẩy gần nhất phía sau thuật ngữ.
Hậu phẫu / dẫn lưu / thoái lui KHÔNG đổi trạng thái của câu khẳng định; chúng là cờ riêng (``postop``, ``drain``, ``regressing``).
Câu / volume nhiều trạng thái: lấy theo ``priority`` (mặc định present > uncertain > historical_or_postop > negated); không câu nào khớp
từ khoá -> ``not_mentioned`` (KHÔNG phải negated).
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import yaml

from . import ctrate_normals as N
from .ctrate import parse_volume_name

PRESENT, UNCERTAIN, HISTORICAL, NEGATED, NOT_MENTIONED = (
    "present", "uncertain", "historical_or_postop", "negated", "not_mentioned")
STATUSES = (PRESENT, UNCERTAIN, HISTORICAL, NEGATED)
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "report_rules" / "pneumothorax.yaml"
# Từ mà đề bài gốc (prompt 1) xếp thẳng vào historical_or_postop; chỉ dùng để ĐẾM số câu khẳng định mà luật gốc sẽ làm mất.
_PROMPT1_HIST = re.compile(r"\b(?:post[- ]?op\w*|postoperative|pneumonectomy|lobectomy|chest tube|drain\w*|resolved|regressed)\b", re.I)


def _any(patterns: Iterable[str]) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.I)


@dataclass
class Rules:
    columns: List[str]
    term: re.Pattern
    priority: List[str]
    hedge: re.Pattern
    no_change: re.Pattern
    resolved: re.Pattern
    history: re.Pattern
    history_strong: Optional[re.Pattern]
    current: re.Pattern
    sentence_flags: Dict[str, re.Pattern]
    side: Dict[str, re.Pattern]
    severity: Dict[str, re.Pattern]
    volume_flags: Dict[str, re.Pattern]
    review: dict


def load_rules(path=None) -> Rules:
    c = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf8"))
    prio = list(c["priority"])
    if sorted(prio) != sorted(STATUSES):
        raise ValueError(f"priority phải là hoán vị của {STATUSES}, nhận {prio}")
    comp = lambda d: {k: re.compile(v, re.I) for k, v in d.items()}  # noqa: E731
    return Rules(columns=list(c["columns"]), term=_any(c["keywords"]), priority=prio, hedge=_any(c["hedge"]),
                 no_change=_any(c["no_change"]), resolved=_any(c["resolved"]), history=_any(c["history"]),
                 history_strong=_any(c["history_strong"]) if c.get("history_strong") else None,
                 current=_any(c["current"]), sentence_flags=comp(c["sentence_flags"]), side=comp(c["side"]),
                 severity=comp(c["severity"]), volume_flags=comp(c["volume_flags"]), review=dict(c.get("review") or {}))


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in N._SPLIT.split(text or "") if s and s.strip()]


def clauses(sentence: str) -> List[str]:
    return [c.strip() for c in N._CLAUSE.split(sentence) if c and c.strip()]


_LEFT_CUT = re.compile(r"[,;]|\band\b", re.I)
# Cửa sổ để xác định BÊN: ngoài dấu phẩy còn cắt ở xuống dòng/hai dấu cách (impression CT-RATE nối các ý bằng xuống dòng đã bị gộp thành
# "  ") và ở "and" nối sang ý khác ("left pneumothorax and emphysema in both hemithorax"), trừ khi "and" nối hai bên ("right and left").
_SIDE_LEFT_CUT = re.compile(r"[,;]|\s{2,}|\n|(?<!right)(?<!left)\s+\band\b", re.I)
_SIDE_RIGHT_CUT = re.compile(r"[,;]|\s{2,}|\n|\s+\band\b(?!\s+(?:the\s+)?(?:(?:upper|lower|middle)\s+lobe\s+of\s+the\s+)?(?:right|left)\b)", re.I)
# Danh sách bị phủ định bởi động từ đứng SAU: "Contusion, pneumothorax or hemothorax were not observed" (ctrate_normals._LOC coi "hemithorax"
# là từ chỉ vị trí nên không đi qua được danh sách này).
_LIST_NEG_AFTER = re.compile(r"^(?:\s*(?:,|\bor\b|\band\b|\bnor\b)\s*[A-Za-z-]+(?:\s+[A-Za-z-]+){0,3}?)+\s+(?:is|are|was|were)\s+not\s+"
                             r"(?:seen|observed|detected|identified|noted|found|visualized|evident)\b", re.I)
# "No findings consistent with A, B, C were observed" / "No appearance was detected ... compatible with A, B or C": từ phủ định đầu mệnh đề
# bao phủ cả danh sách đứng sau cụm "compatible with/consistent with/...".
_NEG_SCOPE = re.compile(r"^\W*(?:there\s+(?:is|are|was|were)\s+)?(?:no|without|absence of)\b[^,;]*?\b"
                        r"(?:compatible with|consistent with|suggestive of|suggesting|in favor of|such as|including)\b", re.I)


def window(clause: str, m: re.Match) -> str:
    """Đoạn quanh thuật ngữ: từ dấu phẩy/'and' gần nhất phía trước tới dấu phẩy gần nhất phía sau."""
    before, after = clause[:m.start()], clause[m.end():]
    cuts = list(_LEFT_CUT.finditer(before))
    start = cuts[-1].end() if cuts else 0
    end = after.find(",")
    return before[start:] + m.group(0) + (after if end < 0 else after[:end])


def side_window(clause: str, m: re.Match) -> str:
    """Như ``window`` nhưng dùng riêng để đoán bên (xem _SIDE_LEFT_CUT / _SIDE_RIGHT_CUT)."""
    before, after = clause[:m.start()], clause[m.end():]
    cuts = list(_SIDE_LEFT_CUT.finditer(before))
    r = _SIDE_RIGHT_CUT.search(after)
    return before[cuts[-1].end() if cuts else 0:] + m.group(0) + (after if not r else after[:r.start()])


def _negated(clause: str, rules: Rules) -> bool:
    """Phủ định cả mệnh đề. "no change in the pneumothorax" -> khẳng định (đổi thành "unchanged"), nhưng chỉ khi cụm "no increase/change..."
    đứng NGAY trước thuật ngữ ("no change in the size of the pneumothorax"); "No significant increase in density, pleural effusion or
    pneumothorax were detected" vẫn là phủ định (trước đây bị đổi thành "unchanged" làm mất từ phủ định)."""
    def sub(m: re.Match) -> str:
        if m.group(0).lower().startswith("no"):
            tail = clause[m.end():]
            if not re.match(r"\s+(?:in|of)\s+(?:(?!or\b|and\b|nor\b)[\w-]+\s+){0,5}?(?:" + rules.term.pattern + ")", tail, re.I):
                return m.group(0)
        return " unchanged "
    c = rules.no_change.sub(sub, clause)
    if N.clause_negated(c, rules.term):
        return True
    ms = list(rules.term.finditer(c))
    if ms and all(_LIST_NEG_AFTER.match(c[m.end():]) for m in ms):
        return True
    sc = _NEG_SCOPE.match(c)
    return bool(sc and ms and all(m.start() >= sc.end() and not N._VERB_BETWEEN.search(c[sc.end():m.start()]) for m in ms))


def _best(statuses: Iterable[str], priority: Sequence[str]) -> Optional[str]:
    s = set(statuses)
    return next((p for p in priority if p in s), None)


def clause_status(clause: str, rules: Rules) -> Optional[dict]:
    """None nếu mệnh đề không nhắc tràn khí; ngược lại {'status', 'windows'}."""
    ms = list(rules.term.finditer(clause))
    if not ms:
        return None
    wins = [window(clause, m) for m in ms]
    if any(rules.hedge.search(w) for w in wins):
        st = UNCERTAIN
    elif any(rules.resolved.search(w) for w in wins):
        st = HISTORICAL
    elif rules.history_strong and rules.history_strong.search(clause):
        st = HISTORICAL
    elif _negated(clause, rules):
        st = NEGATED
    elif any(rules.current.search(w) for w in wins):
        st = PRESENT
    elif rules.resolved.search(clause) or any(rules.history.search(w) and not rules.current.search(w) for w in wins):
        st = HISTORICAL
    else:
        st = PRESENT
    return {"status": st, "windows": wins, "side_windows": [side_window(clause, m) for m in ms]}


def _side(texts: Sequence[str], rules: Rules) -> str:
    s = rules.side
    for t in texts:
        if s["bilateral"].search(t):
            return "bilateral"
    r = any(s["right"].search(t) for t in texts)
    lft = any(s["left"].search(t) for t in texts)
    return "bilateral" if (r and lft) else "right" if r else "left" if lft else "unknown"


def merge_sides(sides: Iterable[str]) -> str:
    s = set(sides) - {"unknown"}
    if "bilateral" in s or {"right", "left"} <= s:
        return "bilateral"
    return next(iter(s)) if s else "unknown"


def classify_sentence(sentence: str, rules: Rules) -> Optional[dict]:
    """None nếu câu không nhắc tràn khí. Trạng thái câu = trạng thái ưu tiên cao nhất trong các mệnh đề nhắc tràn khí;
    bên/mức độ lấy từ cửa sổ của các mệnh đề có trạng thái đó (bên: cửa sổ trước, không thấy thì cả mệnh đề nếu chỉ một bên)."""
    per = [(c, r) for c in clauses(sentence) for r in [clause_status(c, rules)] if r]
    if not per:
        return None
    st = _best((r["status"] for _, r in per), rules.priority)
    sides, sev = [], set()
    for c, r in per:
        if r["status"] != st:
            continue
        side = _side(r["side_windows"], rules)
        if side == "unknown":
            cs = _side([c], rules)
            side = cs if cs != "bilateral" or rules.side["bilateral"].search(c) else "unknown"  # phải và trái rời nhau trong mệnh đề: không đoán
        sides.append(side)
        sev |= {k for k, p in rules.severity.items() for w in r["windows"] if p.search(w)}
    out = {"status": st, "side": merge_sides(sides), "severity": "|".join(k for k in rules.severity if k in sev)}
    for k, p in rules.sentence_flags.items():
        out[k] = int(bool(p.search(sentence)))
    out["prompt1_hist_word"] = int(bool(_PROMPT1_HIST.search(sentence)))
    return out


def affirmed(text: str, term: re.Pattern, sign: str = "") -> bool:
    """Có mệnh đề nhắc `term` mà không bị phủ định (luật ctrate_normals.clause_negated)."""
    return any(term.search(c) and not N.clause_negated(c, term, sign) for s in split_sentences(text) for c in clauses(s))


def volume_flags(text: str, rules: Rules) -> Dict[str, int]:
    return {k: int(affirmed(text, p, "pleural_effusion" if k == "effusion" else "")) for k, p in rules.volume_flags.items()}


def classify_report(row: Dict[str, str], rules: Rules) -> List[dict]:
    """Các câu nhắc tràn khí của một hàng CSV (mọi cột trong rules.columns), kèm cột nguồn và chỉ số câu."""
    out = []
    for col in rules.columns:
        for i, s in enumerate(split_sentences(row.get(col) or "")):
            r = classify_sentence(s, rules)
            if r:
                out.append({"source": col, "sent_idx": i, "sentence": s, **r})
    return out


def drain_side(text: str, rules: Rules) -> str:
    """Bên của ống dẫn lưu nhắc trong báo cáo ("Chest tube is seen on the right"); 'unknown' nếu không có hoặc hai bên mâu thuẫn không rõ."""
    drain = rules.sentence_flags["drain"]
    return merge_sides(_side([s], rules) for s in split_sentences(text) if drain.search(s))


def aggregate(sents: List[dict], rules: Rules, text: Optional[str] = None) -> dict:
    """Gộp câu -> volume. not_mentioned khi không có câu nào. Nếu truyền `text` (toàn báo cáo) và câu tràn khí không nêu bên, lấy bên của ống
    dẫn lưu (chỉ cho present/uncertain; ống dẫn lưu nằm đúng bên có tràn khí)."""
    counts = {f"n_{s}": sum(x["status"] == s for x in sents) for s in STATUSES}
    st = _best((x["status"] for x in sents), rules.priority) or NOT_MENTIONED
    win = [x for x in sents if x["status"] == st]
    sev = {v for x in win for v in x["severity"].split("|") if v}
    out = {"status": st, **counts,
           "conflict": int(counts[f"n_{PRESENT}"] > 0 and counts[f"n_{NEGATED}"] > 0),
           "side": merge_sides(x["side"] for x in win) if win else "",
           "severity": "|".join(k for k in rules.severity if k in sev)}
    if text and out["side"] == "unknown" and st in (PRESENT, UNCERTAIN):
        out["side"] = drain_side(text, rules)
    for k in rules.sentence_flags:
        out[f"{k}_in_ptx_sentence"] = int(any(x[k] for x in win))
    return out


def _recon_no(name: str) -> int:
    try:
        return int(parse_volume_name(name).recon.rsplit("_", 1)[-1])
    except ValueError:
        return 10 ** 9


def one_volume_per_scan(volumes: Dict[str, dict], prefer: Sequence[set] = ()) -> Dict[str, dict]:
    """{scan_id: hàng của volume đại diện}. Đại diện: volume nằm trong tập ưu tiên đầu tiên của `prefer` (vd ReX 2g, rồi ReX), rồi số tái
    tạo nhỏ nhất. Hàng nhận thêm ``n_recons`` và ``recon_status_disagree`` (trạng thái khác nhau giữa các bản tái tạo)."""
    by = defaultdict(list)
    for name, row in volumes.items():
        by[parse_volume_name(name).scan].append(name)
    out = {}
    for scan, names in by.items():
        rank = lambda n: (next((i for i, s in enumerate(prefer) if n in s), len(prefer)), _recon_no(n), n)  # noqa: E731
        rep = min(names, key=rank)
        out[scan] = {**volumes[rep], "n_recons": len(names),
                     "recon_status_disagree": int(len({volumes[n]["status"] for n in names}) > 1)}
    return out


SIDES = ("right", "left", "bilateral", "unknown")


def load_overrides(path) -> Dict[str, dict]:
    """{scan_id: {'status'?, 'side'?, 'reason'}} từ manual_overrides.yaml; file không tồn tại -> rỗng. Cần ít nhất status hoặc side, và reason."""
    p = Path(path)
    if not p.exists():
        return {}
    ov = (yaml.safe_load(p.read_text(encoding="utf8")) or {}).get("overrides") or {}
    for k, v in ov.items():
        bad = ("status" in v and v["status"] not in STATUSES) or ("side" in v and v["side"] not in SIDES)
        if bad or not ({"status", "side"} & set(v)) or not v.get("reason"):
            raise ValueError(f"override {k}: cần status thuộc {STATUSES} và/hoặc side thuộc {SIDES}, kèm reason; nhận {v}")
    return ov


def apply_overrides(scans: Dict[str, dict], overrides: Dict[str, dict]) -> None:
    """Ghi đè ``status``/``side`` của scan (tại chỗ), giữ giá trị của luật ở ``status_auto``/``side_auto``. scan_id không có trong dữ liệu -> ValueError."""
    miss = sorted(set(overrides) - set(scans))
    if miss:
        raise ValueError(f"override cho scan không có trong dữ liệu: {miss}")
    for sid, r in scans.items():
        o = overrides.get(sid)
        r["status_auto"], r["side_auto"], r["manual_override"] = r["status"], r.get("side", ""), int(bool(o))
        r["override_reason"] = (o or {}).get("reason", "")
        if o:
            r["status"] = o.get("status", r["status"])
            r["side"] = o.get("side", r.get("side", ""))


def review_sample(sent_rows: List[dict], rules: Rules, seed=None, n_negated=None) -> List[dict]:
    """Toàn bộ câu thuộc review.include_all + n câu negated ngẫu nhiên (random.Random(seed), lấy từ danh sách đã sắp)."""
    rv = rules.review
    seed = rv.get("seed", 42) if seed is None else seed
    n_neg = rv.get("n_negated", 100) if n_negated is None else n_negated
    keep = set(rv.get("include_all", [PRESENT, UNCERTAIN]))
    key = lambda r: (r["volume_name"], r["source"], r["sent_idx"])  # noqa: E731
    full = sorted((r for r in sent_rows if r["status"] in keep), key=key)
    neg = sorted((r for r in sent_rows if r["status"] == NEGATED), key=key)
    picked = sorted(random.Random(seed).sample(neg, min(n_neg, len(neg))), key=key)
    order = {s: i for i, s in enumerate(rules.priority)}
    rows = [{**r, "review_group": r["status"]} for r in full] + [{**r, "review_group": "negated_random"} for r in picked]
    rows.sort(key=lambda r: (order.get(r["status"], 99), key(r)))
    return [{"sample_id": i + 1, **r, "reviewer_decision": "", "reviewer_note": ""} for i, r in enumerate(rows)]
