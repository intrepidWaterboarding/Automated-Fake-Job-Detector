"""Streamlit interface for the Automated Fake Job Detector proof of concept.

Run from the poc folder:  .venv\\Scripts\\streamlit run app.py
Pasted text is processed in memory only. Nothing is written to disk or logged.
"""
import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from fjd.model import NOT_STATED, explain_terms, risk_band, to_frame  # noqa: E402
from fjd.rules import check_rules  # noqa: E402
from fjd.validate import check_advert  # noqa: E402

MODEL_PATH = ROOT / "outputs" / "models" / "hybrid.joblib"
EXPERIENCE = [NOT_STATED, "Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive",
              "Not Applicable"]
EDUCATION = [NOT_STATED, "High School or equivalent", "Certification", "Vocational", "Associate Degree",
             "Bachelor's Degree", "Master's Degree", "Doctorate", "Professional", "Unspecified"]
BAND_TEXT = {
    "High": ("High risk", "This advert looks similar to fake adverts the model has seen. Verify it carefully."),
    "Medium": ("Medium risk", "Some signs look like fake adverts. Check the company before you apply."),
    "Low": ("Low risk", "The model did not find strong signs of a fake advert. This is not a guarantee."),
}


@st.cache_resource
def load_model(modified_ns):
    """Reload after retraining, even if the server stays up."""
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Fake Job Detector (PoC)", page_icon=":mag:", layout="wide")
st.title("Automated Fake Job Detector")
st.write("SCSE3103 Group 4 proof of concept. Verify the employer before you apply.")

if not MODEL_PATH.is_file():
    st.error("Model file not found. Run scripts/train_poc.py first.")
    st.stop()

bundle = load_model(MODEL_PATH.stat().st_mtime_ns)
left, right = st.columns([1, 1.1], gap="large")

with left.form("advert"):
    title = st.text_input("Job title", max_chars=200)
    description = st.text_area("Job advert text", height=260,
                               help="Paste the full advert. Do not paste your IC, bank details or CV.")
    c1, c2, c3 = st.columns(3)
    salary = c1.text_input("Salary range (if listed)", max_chars=60)
    experience = c2.selectbox("Experience asked", EXPERIENCE)
    education = c3.selectbox("Education asked", EDUCATION)
    submitted = st.form_submit_button("Check advert")

if submitted:
    check, checked_title, checked_body = check_advert(title, description)
    for msg in check.messages:
        right.warning(msg)
    if check.ok:
        frame = to_frame(checked_title, checked_body, salary or None, experience, education)
        model, threshold = bundle["model"], bundle["threshold"]
        prob = float(model.predict_proba(frame)[0, 1])
        band = risk_band(prob, threshold)
        label, advice = BAND_TEXT[band]

        score = "<1%" if prob < 0.005 else ">99%" if prob >= 0.995 else f"{prob:.0%}"
        right.header(f"{label} ({score} fraud score)")
        right.progress(min(prob, 1.0))
        right.write(advice)

        terms = [(t, e) for t, e in explain_terms(model, frame, top_k=5) if abs(e) >= 0.01]
        lines = [f"- `{term}` {'raises' if effect > 0 else 'lowers'} the score by {abs(effect) * 100:.1f} percentage points"
                 for term, effect in terms] or ["- No strong words found."]
        right.markdown("**Terms that affected the score most**\n" + "\n".join(lines))

        hits = check_rules(f"{checked_title} {checked_body}")
        rules = [f"- **{r.rule_id} {r.name}:** {r.warning}" for r in hits] or ["- None of our warning rules matched."]
        right.markdown("**Warning signs found (rule base)**\n" + "\n".join(rules))

        right.info("Before you apply: find the company's official website, search the company name with "
                   "'scam', and never pay any fee to get a job.")
        right.write("The model learned from 2012-2014 adverts. Its score can be wrong, especially for "
                    "new scam styles and non-standard English.")
