import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fjd.model import explain_terms, risk_band, to_frame  # noqa: E402
from fjd.rules import check_rules  # noqa: E402
from fjd.text import clean_text  # noqa: E402
from fjd.validate import MAX_CHARS, check_input  # noqa: E402

NORMAL = ("We are looking for a junior software developer to join our team in Johor Bahru. "
          "You will work with the senior engineers on web applications and help with testing. "
          "A degree in computer science is required and you should be able to work in a team.")
SCAM = ("Work from home data entry job, no experience needed. Earn $500 per week. "
        "Pay a small registration fee of RM50 to start immediately. Contact us on WhatsApp "
        "and send your bank account details to receive your salary every Friday for the job.")


def ids(text):
    return [r.rule_id for r in check_rules(text)]


def test_rules_fire_on_scam_text():
    assert {"R1", "R3", "R4", "R6", "R7", "R8", "R9"} <= set(ids(SCAM))


def test_rules_quiet_on_normal_text():
    assert ids(NORMAL) == []


def test_personal_email_rule():
    assert "R2" in ids("send cv to hr.recruit2026@gmail.com")
    assert "R2" not in ids("send cv to hr@utm.my")


def test_clean_text_masks_contact_details():
    out = clean_text("Email <b>boss@gmail.com</b> or call +60 12-345 6789, see https://x.y/z")
    assert "gmail" not in out and "345" not in out
    assert "emailtoken" in out and "phonetoken" in out and "urltoken" in out


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_input_rejected(text):
    assert not check_input(text).ok


def test_short_input_rejected():
    assert not check_input("Hiring now, apply today").ok


def test_non_english_rejected():
    malay = ("Kami sedang mencari pembantu kedai untuk bekerja di cawangan baru kami di Skudai. "
             "Calon mesti boleh bekerja syif dan mempunyai lesen memandu sendiri serta rajin bekerja.")
    assert not check_input(malay).ok


def test_long_input_truncated_with_message():
    res = check_input(NORMAL * 200)
    assert res.ok and len(res.text) == MAX_CHARS and res.messages


def test_risk_band_order():
    assert risk_band(0.9, 0.2) == "High"
    assert risk_band(0.15, 0.2) == "Medium"
    assert risk_band(0.01, 0.2) == "Low"


MODEL = ROOT / "outputs" / "models" / "mlp.joblib"


@pytest.mark.skipif(not MODEL.exists(), reason="run scripts/train_poc.py first")
def test_model_scores_and_explains_within_3_seconds():
    import joblib
    bundle = joblib.load(MODEL)
    model = bundle["model"]
    t0 = time.perf_counter()
    scam = to_frame("Data Entry Clerk", SCAM)
    normal = to_frame("Junior Software Developer", NORMAL, "3000-4000", "Entry level", "Bachelor's Degree")
    p_scam = model.predict_proba(scam)[0, 1]
    p_normal = model.predict_proba(normal)[0, 1]
    terms = explain_terms(model, scam, top_k=3)
    assert time.perf_counter() - t0 < 3.0
    assert p_scam > p_normal
    assert len(terms) == 3
