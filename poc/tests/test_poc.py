import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from fjd.model import explain_terms, risk_band, to_frame  # noqa: E402
from fjd.rules import check_rules  # noqa: E402
from fjd.text import clean_text  # noqa: E402
from fjd.validate import MAX_CHARS, check_advert, check_input  # noqa: E402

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


def test_ignored_suffix_cannot_trigger_warnings():
    check, title, body = check_advert("Clerk", NORMAL * 150 + " Pay a registration fee.")
    assert check.ok and check.messages
    assert len(title) + 1 + len(body) == MAX_CHARS
    assert title + "\n" + body == check.text
    assert "R1" not in ids(title + " " + body)


def test_leading_spaces_do_not_hide_the_advert():
    check, title, body = check_advert("", " " * 16000 + NORMAL)
    assert check.ok and title == "" and body == NORMAL
    assert to_frame(title, body).text.iloc[0] == to_frame("", NORMAL).text.iloc[0]


def test_invalid_long_input_retains_both_messages():
    check, _, _ = check_advert("", "!" * 16000)
    assert not check.ok and len(check.messages) == 2


def test_group_split_keeps_renamed_and_masked_adverts_together():
    import numpy as np
    import pandas as pd
    from scripts.train_poc import split_adverts
    texts = pd.Series([f"opening {i} email {name}@example.com" for i in range(100)
                       for name in ("alice", "bob")])
    labels = np.repeat(np.arange(100) % 2, 2)
    parts = split_adverts(texts, labels)
    assert sorted(np.concatenate(parts)) == list(range(len(texts)))
    groups = [set(texts.iloc[idx].map(clean_text)) for idx in parts]
    assert sum(map(len, groups)) == 100
    assert all(set(labels[idx]) == {0, 1} for idx in parts)


def test_scoring_retains_exact_validation_threshold():
    import numpy as np
    from scripts.train_poc import scores
    result = scores(np.array([0, 1]), np.array([0.1922, 0.1924]), 0.19237)
    assert result["threshold"] == 0.19237
    assert result["tp"] == 1 and result["fp"] == 0


@pytest.mark.skipif(not MODEL.exists(), reason="run scripts/train_poc.py first")
def test_app_displays_risk_guidance_and_fallback():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.text_input[0].set_value("Junior Software Developer")
    app.text_area[0].set_value(NORMAL)
    app.text_input[1].set_value("3000-4000")
    app.selectbox[0].select("Entry level")
    app.selectbox[1].select("Bachelor's Degree")
    app.button[0].click().run()
    assert not app.exception
    assert "Low risk" in app.header[0].value
    assert "(0% fraud score" not in app.header[0].value
    assert any("No strong words" in x.value for x in app.markdown)
    assert any("None of our warning rules" in x.value for x in app.markdown)
    assert app.info and any("can be wrong" in x.value for x in app.markdown)

    app.text_input[0].set_value("Part Time Data Entry Clerk (Work From Home)")
    app.text_area[0].set_value(
        "Urgently hiring part time data entry staff to work from home. No experience needed, only need "
        "a phone or laptop. Earn up to RM300 per day by typing simple documents in your free time. "
        "Limited slots available, apply today before it is full. You must pay a refundable deposit of "
        "RM50 for the training kit. After that please send your bank account details and IC number to "
        "our HR officer on WhatsApp so we can pay your salary every week. Students and fresh graduates "
        "are welcome to join our company."
    )
    app.text_input[1].set_value("")
    app.selectbox[0].select("Not stated")
    app.selectbox[1].select("Not stated")
    app.button[0].click().run()
    assert not app.exception
    assert "High risk" in app.header[0].value
    assert any("R1 Upfront fee" in x.value for x in app.markdown)
    assert any("percentage points" in x.value or "No strong words" in x.value for x in app.markdown)
    assert app.info and any("can be wrong" in x.value for x in app.markdown)
