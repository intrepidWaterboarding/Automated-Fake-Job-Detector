"""Feature pipeline, models, risk bands and explanations."""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .text import clean_text, mask_text

NOT_STATED = "Not stated"
META_COLS = ["required_experience", "required_education"]


def to_frame(title="", description="", salary_range=None, experience=None, education=None):
    """Turn one advert (or many, via build_frame) into the model input frame."""
    return build_frame(pd.DataFrame([{
        "title": title, "description": description, "salary_range": salary_range,
        "required_experience": experience, "required_education": education,
    }]))


def build_frame(df):
    out = pd.DataFrame(index=df.index)
    out["text"] = (df["title"].fillna("") + " . " + df["description"].fillna("")).map(clean_text)
    salary = df["salary_range"].fillna("").astype(str).str.strip()
    out["salary_stated"] = (salary != "").astype(int)
    for col in META_COLS:
        out[col] = df[col].fillna(NOT_STATED).replace("", NOT_STATED).astype(str)
    out["style"] = [_style(mask_text(body)) + _style(mask_text(title))
                    for body, title in zip(df["description"].fillna(""), df["title"].fillna(""))]
    return out


def make_features(max_features=20000):
    return ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                                  max_features=max_features, sublinear_tf=True), "text"),
        ("meta", OneHotEncoder(handle_unknown="ignore"), META_COLS),
        ("salary", "passthrough", ["salary_stated"]),
    ])


def make_baseline(seed=42):
    return Pipeline([
        ("features", make_features()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, alpha=0.25, random_state=seed)),
    ])


def _style(text):
    """Aggregate formatting only. The caller has already masked contact details."""
    lower = text.lower()
    words = re.findall(r"\w+", lower)
    length, count = max(len(text), 1), max(len(words), 1)
    tokens = text.split()
    return [
        np.log1p(length), np.log1p(count), len(set(words)) / count,
        sum(map(len, words)) / count, sum(len(w) > 9 for w in words) / count,
        sum(c.isupper() for c in text) / length, sum(c.isdigit() for c in text) / length,
        sum(c.isspace() for c in text) / length, sum(ord(c) > 127 for c in text) / length,
        sum(len(w) > 1 and w.isupper() for w in tokens) / count,
        len(re.findall(r"[a-z][A-Z]", text)) / count,
        len(re.findall(r"[.:,;!?][a-zA-Z]", text)) / count,
        len(re.findall(r"[.:,;!?]\s", text)) / count,
        np.log1p(max(map(len, tokens), default=0)),
        *[np.log1p(lower.count(t)) for t in (
            "!", "?", "$", "£", "%", "@", "/", "+", "*", ":", ",", ";", "(", "-", ".",
            "  ", "www", "urltoken", "emailtoken", "phonetoken", "|", "&", "~",
        )],
    ]


class AdvertDetector(ClassifierMixin, BaseEstimator):
    """Combine a linear text margin with a separate vote on style and metadata."""

    def __init__(self, seed=42):
        self.seed = seed

    def _layout(self, frame):
        style = np.vstack(frame["style"].to_numpy())
        fields = self.encoder_.transform(frame[["salary_stated", *META_COLS]])
        return np.column_stack([style, fields])

    def fit(self, frame, y):
        self.classes_ = np.array([0, 1])
        self.vectorizer_ = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b|[^\w\s]", binary=True, ngram_range=(1, 2),
        )
        words = self.vectorizer_.fit_transform(frame["text"])
        self.svm_ = LinearSVC(C=1, dual=True, random_state=self.seed).fit(words, y)
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoder_.fit(frame[["salary_stated", *META_COLS]])
        self.forest_ = ExtraTreesClassifier(n_estimators=220, random_state=self.seed, n_jobs=2)
        self.forest_.fit(self._layout(frame), y)
        return self

    def _style_margin(self, frame):
        votes = self.forest_.predict_proba(self._layout(frame))[:, 1]
        trees = self.forest_.n_estimators
        # Smooth unanimous votes so the log odds stay finite.
        return logit((trees * votes + 0.5) / (trees + 1))

    @staticmethod
    def _combine(margin, style):
        # Put the two signals on similar scales. This is a ranking score.
        return expit(6 * (margin + 1) + style)

    def predict_proba(self, frame):
        words = self.vectorizer_.transform(frame["text"])
        score = self._combine(self.svm_.decision_function(words), self._style_margin(frame))
        return np.column_stack([1 - score, score])


def risk_band(prob, threshold):
    """Three bands so the user sees uncertainty instead of a hard yes/no."""
    if prob >= threshold:
        return "High"
    if prob >= threshold / 2:
        return "Medium"
    return "Low"


def explain_terms(model, frame, top_k=5, candidates=25):
    """Remove one weighted text feature, holding style and other features fixed."""
    row = model.vectorizer_.transform(frame["text"]).tocsr()
    if row.shape[0] != 1:
        raise ValueError("Explain one advert at a time")
    contributions = row.data * model.svm_.coef_[0, row.indices]
    picks = np.argsort(-np.abs(contributions))[:candidates]
    # Look up only this advert's terms instead of sorting the whole vocabulary.
    tokens = model.vectorizer_.build_analyzer()(frame["text"].iloc[0])
    vocab = model.vectorizer_.vocabulary_
    active = {vocab[word]: word for word in tokens if word in vocab}
    words = [active[col] for col in row.indices]
    margin = model.svm_.decision_function(row)[0]
    style = model._style_margin(frame)[0]
    base = model._combine(margin, style)
    changes = base - model._combine(margin - contributions[picks], style)
    # Show readable terms only. Avoid Markdown delimiters from punctuation features.
    effects = [(words[j], float(delta)) for j, delta in zip(picks, changes)
               if re.fullmatch(r"\w+(?: \w+)?", words[j])]
    return sorted(effects, key=lambda x: -abs(x[1]))[:top_k]
