"""Feature pipeline, models, risk bands and explanations."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .text import clean_text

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


def make_mlp(seed=42):
    return Pipeline([
        ("features", make_features()),
        ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                              alpha=1e-4, batch_size=128, learning_rate_init=1e-3,
                              max_iter=12, early_stopping=False, random_state=seed)),
    ])


def risk_band(prob, threshold):
    """Three bands so the user sees uncertainty instead of a hard yes/no."""
    if prob >= threshold:
        return "High"
    if prob >= threshold / 2:
        return "Medium"
    return "Low"


def explain_terms(pipe, frame, top_k=5, candidates=25):
    """Leave-one-term-out explanation for one advert.

    Each TF-IDF term found in the advert is removed in turn and the change in the
    fraud probability is recorded. Terms with the biggest drop pushed the score up.
    """
    features = pipe.named_steps["features"]
    clf = pipe.named_steps["clf"]
    x = features.transform(frame).tocsr()
    vocab = features.named_transformers_["tfidf"].get_feature_names_out()
    n_text = len(vocab)

    row = x[0]
    cols = [c for c in row.indices if c < n_text]
    if not cols:
        return []
    weights = {c: row[0, c] for c in cols}
    cols = sorted(cols, key=lambda c: -weights[c])[:candidates]

    base = clf.predict_proba(x)[0, 1]
    batch = x[np.zeros(len(cols), dtype=int)].tolil()
    for i, c in enumerate(cols):
        batch[i, c] = 0.0
    probs = clf.predict_proba(batch.tocsr())[:, 1]
    effects = sorted(zip(cols, base - probs), key=lambda t: -abs(t[1]))[:top_k]
    return [(vocab[c], float(d)) for c, d in effects]
