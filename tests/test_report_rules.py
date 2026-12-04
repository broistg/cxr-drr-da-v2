"""Luật báo cáo tràn khí (report_rules). Mọi câu là câu tự viết theo văn phong CT-RATE, không chép báo cáo thật. Không cần dữ liệu."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drr_pipeline import report_rules as R  # noqa: E402

RULES = R.load_rules()

# (câu, trạng thái, bên, mức độ)
CASES = [
    # phủ định kiểu CT-RATE
    ("No pneumothorax was detected.", "negated", None, None),
    ("There is no pneumothorax.", "negated", None, None),
    ("Pneumothorax was not observed.", "negated", None, None),
    ("Pneumothorax was not detected in either hemithorax.", "negated", None, None),
    ("No pleural effusion or pneumothorax was detected.", "negated", None, None),
    ("No pleural effusion, thickening or pneumothorax was observed in both hemithorax.", "negated", None, None),
    ("The lungs are expanded without pneumothorax.", "negated", None, None),
    ("Pleural effusion and pneumothorax were not observed.", "negated", None, None),
    ("No air in the pleural space was seen.", "negated", None, None),
    ("No hydropneumothorax is present.", "negated", None, None),
    # khẳng định
    ("Minimal pneumothorax is observed in the right apical region.", "present", "right", "minimal|apical"),
    ("A small left pneumothorax measuring 8 mm is seen anteriorly.", "present", "left", "small|anterior"),
    ("Bilateral pneumothorax is present, larger on the right.", "present", "bilateral", None),
    ("Large pneumothorax in the left hemithorax causing collapse of the lung.", "present", "left", "large"),
    ("Pleural air is noted in the right anterior hemithorax.", "present", "right", "anterior"),
    ("Left hydropneumothorax is observed.", "present", "left", None),
    ("Pneumothoraces are seen in both hemithoraces.", "present", "bilateral", None),
    ("There is no change in the right pneumothorax compared to the previous examination.", "present", "right", None),
    ("Compared to the previous examination, a pneumothorax is observed on the left.", "present", "left", None),
    # khẳng định kèm dẫn lưu/hậu phẫu/thoái lui: vẫn present, cờ riêng
    ("Right pneumothorax persists despite the chest tube.", "present", "right", None),
    ("Postoperative minimal pneumothorax is seen in the left apex after lobectomy.", "present", "left", "minimal|apical"),
    ("The left pneumothorax has regressed but a minimal residual pneumothorax remains.", "present", "left", "minimal"),
    # nghi ngờ
    ("Possible minimal pneumothorax in the right apex.", "uncertain", "right", "minimal|apical"),
    ("A small pneumothorax cannot be excluded on the left.", "uncertain", "left", "small"),
    ("Appearance suspicious for pneumothorax in the anterior right hemithorax.", "uncertain", "right", "anterior"),
    ("Pneumothorax? Clinical correlation is recommended.", "uncertain", "unknown", None),
    # tiền sử / đã hết
    ("The previously described left pneumothorax has completely regressed.", "historical_or_postop", "left", None),
    ("Pneumothorax seen in the previous examination has resolved.", "historical_or_postop", "unknown", None),
    ("The patient has a history of right pneumothorax.", "historical_or_postop", "right", None),
    # từ khoá thêm sau lần chạy 1 (lỗi chính tả có thật, "free air" trong khoang màng phổi)
    ("Free air measuring 6 mm is observed in the thickest part of the left hemithorax.", "present", "left", None),
    ("Free air was seen between the right pleural leaves.", "present", "right", None),
    ("No free air was detected in the pleural space.", "negated", None, None),
    ("Right hemopneumothorax is observed.", "present", "right", None),
    ("A minimal hydropnomothorax is seen on the left.", "present", "left", "minimal"),
    # sửa sau khi người đọc duyệt 257 câu (2026-12-03). Phủ định bị mất vì "no ... increase" bị coi là "no change":
    ("No significant increase in density, pleural effusion or pneumothorax was detected at other levels.", "negated", None, None),
    ("Alveolar contusion, pneumothorax or hemothorax were not observed in the lung parenchyma.", "negated", None, None),
    ("Traumatic pneumothorax, hemithorax, alveolar contusion were not observed.", "negated", None, None),
    ("No findings consistent with bilateral pleural effusion, pneumothorax, pneumonia were observed.", "negated", None, None),
    ("No appearance was detected in both lungs that could be compatible with pneumonia, pneumothorax or pleural effusion.", "negated", None, None),
    ("There is no increase in the size of the pneumothorax.", "present", None, None),
    # tràn khí cũ đã hết
    ("The pneumothorax observed in the right hemithorax in the previous examination was completely resorbed.", "historical_or_postop", None, None),
    ("Pneumothorax, which was observed on the right in the previous examination, was not detected in the current examination.", "historical_or_postop", None, None),
    ("Findings of pneumothorax in the right lung are total regression.", "historical_or_postop", None, None),
    ("There are pneumothorax and thoracic tubes in the previous examination of the right lung.", "historical_or_postop", None, None),
    ("It was learned that the patient was followed up for pneumothorax.", "historical_or_postop", None, None),
    ("Increased parapleural thickness on the right in a patient who underwent wedge resection and pleurectomy due to pneumothorax.", "historical_or_postop", None, None),
    ("Free air images measuring 7mm (14mm in the previous examination) were observed in the right hemithorax.", "present", "right", None),
    # khí trong ổ dịch/mủ, nghi rò phế quản-màng phổi, PTX hay bóng khí
    ("There is air in the pleural effusion.", "uncertain", None, None),
    ("Findings evaluated in favor of pneumothorax or blep formations are observed in the right lung.", "uncertain", "right", None),
    # bên: ý khác nối bằng xuống dòng (hai dấu cách) hoặc "and" không được kéo bên khác vào
    ("Large pneumothorax in the left lung  Findings compatible with emphysema in both lungs, bulla-blep formations", "present", "left", "large"),
    ("Coronary bypass surgery, left pneumothorax and emphysema in both hemithorax and neck.", "present", "left", None),
    ("Pneumothorax is seen in the middle lobe of the right lung and the upper lobe of the left lung.", "present", "bilateral", None),
]


@pytest.mark.parametrize("sent,status,side,sev", CASES)
def test_sentence_status(sent, status, side, sev):
    r = R.classify_sentence(sent, RULES)
    assert r is not None, sent
    assert r["status"] == status, (sent, r)
    if side is not None:
        assert r["side"] == side, (sent, r)
    if sev is not None:
        assert r["severity"] == sev, (sent, r)


def test_enough_cases():
    assert len(CASES) >= 25


@pytest.mark.parametrize("sent", ["Centrilobular emphysema is present in both lungs.", "No pleural effusion was detected.",
                                  "Subcutaneous emphysema in the chest wall.", "Mediastinal structures are normal.",
                                  "Mosaic attenuation with air trapping in both hemithoraces.",
                                  "Air bronchograms are seen in the consolidation in the right hemithorax.",
                                  "Free air is observed in the abdomen under the diaphragm."])
def test_no_keyword_is_none(sent):
    assert R.classify_sentence(sent, RULES) is None


def test_postop_drain_flags_keep_present():
    r = R.classify_sentence("Right pneumothorax persists despite the chest tube.", RULES)
    assert r["status"] == "present" and r["drain"] == 1 and r["prompt1_hist_word"] == 1
    r = R.classify_sentence("Postoperative minimal pneumothorax is seen in the left apex after lobectomy.", RULES)
    assert r["postop"] == 1 and r["status"] == "present"
    r = R.classify_sentence("The left pneumothorax has regressed but a minimal residual pneumothorax remains.", RULES)
    assert r["regressing"] == 1 and r["status"] == "present"


def test_mixed_clauses_priority():
    # mệnh đề phủ định + mệnh đề khẳng định trong cùng câu -> present
    r = R.classify_sentence("There is no pneumothorax on the right; however, a minimal pneumothorax is seen on the left.", RULES)
    assert r["status"] == "present" and r["side"] == "left"


def test_volume_aggregation_and_not_mentioned():
    row = {"Findings_EN": "Minimal right pneumothorax is seen. No pleural effusion was detected.",
           "Impressions_EN": "No pneumothorax."}
    v = R.aggregate(R.classify_report(row, RULES), RULES)
    assert v["status"] == "present" and v["conflict"] == 1 and v["n_present"] == 1 and v["n_negated"] == 1
    assert v["side"] == "right" and v["severity"] == "minimal"
    empty = R.aggregate(R.classify_report({"Findings_EN": "Lungs are clear.", "Impressions_EN": ""}, RULES), RULES)
    assert empty["status"] == "not_mentioned"      # không nhắc tràn khí KHÔNG phải negated
    neg = R.aggregate(R.classify_report({"Findings_EN": "No pneumothorax.", "Impressions_EN": ""}, RULES), RULES, "A chest tube on the left. No pneumothorax.")
    assert neg["status"] == "negated" and neg["side"] == "unknown"      # chỉ present/uncertain mới lấy bên từ ống dẫn lưu
    assert R.volume_flags("A thoracic tube is seen in the right hemithorax. The thorax tube entry site is clean.", RULES)["chest_tube"] == 1


def test_manual_overrides(tmp_path):
    scans = {"a": {"status": "present"}, "b": {"status": "present"}}
    R.apply_overrides(scans, {"a": {"status": "negated", "reason": "x"}})
    assert scans["a"] == {"status": "negated", "side": "", "status_auto": "present", "side_auto": "", "manual_override": 1, "override_reason": "x"}
    sd = {"c": {"status": "present", "side": "right"}}
    R.apply_overrides(sd, {"c": {"side": "bilateral", "reason": "y"}})
    assert sd["c"]["status"] == "present" and sd["c"]["side"] == "bilateral" and sd["c"]["side_auto"] == "right"
    assert scans["b"]["status"] == "present" and scans["b"]["manual_override"] == 0
    with pytest.raises(ValueError):
        R.apply_overrides(scans, {"zzz": {"status": "negated", "reason": "x"}})
    p = tmp_path / "o.yaml"
    p.write_text("overrides:\n  a: {status: bogus, reason: x}\n", encoding="utf8")
    with pytest.raises(ValueError):
        R.load_overrides(p)
    assert R.load_overrides(tmp_path / "none.yaml") == {}
    assert len(R.load_overrides(ROOT / "configs" / "report_rules" / "manual_overrides.yaml")) == 10
