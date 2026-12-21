"""Input validation for pasted job adverts (FR2, NFR security)."""
import re
from dataclasses import dataclass, field

MIN_WORDS = 20
MAX_CHARS = 15000

# Small list of very common English words, used only to guess the language.
_EN_WORDS = set(
    "the and to of a in for is you with on we are be will our as your this that "
    "or an at by from have work team experience job skills company role".split()
)
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")


@dataclass
class CheckResult:
    ok: bool
    text: str = ""
    messages: list = field(default_factory=list)


def check_input(raw):
    """Return whether the text can be scored, plus messages for the user."""
    if raw is None or not str(raw).strip():
        return CheckResult(False, "", ["Please paste a job advert first."])

    text = str(raw).strip()
    messages = []
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        messages.append(f"Text was longer than {MAX_CHARS} characters, only the first part was checked.")

    words = _WORD.findall(text)
    if len(words) < MIN_WORDS:
        return CheckResult(False, text, messages + [
            f"The advert is too short ({len(words)} words). Paste at least {MIN_WORDS} words, "
            "including the job description, so the result is meaningful."
        ])

    english_share = sum(w.lower() in _EN_WORDS for w in words) / len(words)
    if english_share < 0.08:
        return CheckResult(False, text, messages + [
            "This text does not look like English. The model was trained on English adverts only, "
            "so it cannot give a reliable result for this input."
        ])

    return CheckResult(True, text, messages)


def check_advert(title, description):
    """Validate and split one shared, length-limited copy of the submitted advert."""
    title = (title or "").strip()
    description = (description or "").strip()
    result = check_input(f"{title}\n{description}")
    if not title:
        return result, "", result.text
    checked_title, _, checked_body = result.text.partition("\n")
    return result, checked_title, checked_body
