"""Text cleaning shared by training and the web app."""
import html
import re

_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"(https?://\S+|www\.\S+|#URL_[0-9a-f]+#)", re.I)
_EMAIL = re.compile(r"([\w.+-]+@[\w-]+\.[\w.-]+|#EMAIL_[0-9a-f]+#)", re.I)
_PHONE = re.compile(r"(\+?\d[\d\s\-()]{7,}\d|#PHONE_[0-9a-f]+#)")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACE = re.compile(r"\s+")


def clean_text(text):
    """Lowercase, strip HTML and replace URLs, emails and phone numbers with tokens.

    Masking contact details also keeps personal data out of the features.
    """
    if text is None:
        return ""
    text = html.unescape(str(text))
    text = _CTRL.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = _URL.sub(" urltoken ", text)
    text = _EMAIL.sub(" emailtoken ", text)
    text = _PHONE.sub(" phonetoken ", text)
    return _SPACE.sub(" ", text).strip().lower()
