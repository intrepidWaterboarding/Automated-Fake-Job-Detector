"""Proof of concept: train the baseline and the MLP, then evaluate on a held-out test set.

Run from the poc folder:  .venv\\Scripts\\python scripts\\train_poc.py
"""
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, accuracy_score)
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from fjd.model import build_frame, make_baseline, make_mlp, explain_terms, risk_band, to_frame, META_COLS  # noqa: E402
from fjd.rules import RULES, check_rules  # noqa: E402
from fjd.text import clean_text  # noqa: E402
from scripts.download_data import SHA256  # noqa: E402

DATA = ROOT / "data" / "raw" / "dataset_46655.pq"
OUT = ROOT / "outputs"
SEED = 42

# The MLP uses a fixed budget of 12 epochs.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def scores(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": round(precision_score(y, pred, zero_division=0), 3),
        "recall": round(recall_score(y, pred), 3),
        "f1": round(f1_score(y, pred), 3),
        "average_precision": round(average_precision_score(y, prob), 3),
        "accuracy": round(accuracy_score(y, pred), 3),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def best_threshold(y, prob):
    """Threshold with the best F1 on the validation split."""
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(t[i])


def split_adverts(descriptions, labels):
    """Keep repeated descriptions in one partition, including renamed adverts."""
    groups = descriptions.map(clean_text).to_numpy()
    cv = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    folds = [idx for _, idx in cv.split(groups, labels, groups)]
    parts = [np.concatenate(block) for block in (folds[:14], folds[14:17], folds[17:])]
    if sum(len(set(groups[i])) for i in parts) != len(set(groups)):
        raise ValueError("A normalised description crosses the split boundary")
    return parts


def main():
    data_sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if data_sha != SHA256:
        raise SystemExit("Unexpected dataset hash. Check data/raw and run scripts/download_data.py.")
    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    raw = pd.read_parquet(DATA)
    n_loaded = len(raw)

    # Remove missing descriptions and exact repeats before grouping the remaining ads.
    raw = raw.dropna(subset=["description"]).copy()
    n_before = len(raw)
    raw["_key"] = (raw["title"].fillna("") + "|" + raw["description"].fillna("")).str.lower().str.strip()
    raw = raw.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)
    y_all = raw["fraudulent"].astype(int).to_numpy()

    # 14/3/3 folds approximate a stratified 70/15/15 split without separating duplicates.
    i_train, i_val, i_test = split_adverts(raw["description"], y_all)
    frame = build_frame(raw)
    X_tr, X_va, X_te = frame.iloc[i_train], frame.iloc[i_val], frame.iloc[i_test]
    y_tr, y_va, y_te = y_all[i_train], y_all[i_val], y_all[i_test]

    # 3. Baseline: logistic regression with balanced class weights.
    t0 = time.perf_counter()
    lr = make_baseline(SEED).fit(X_tr, y_tr)
    lr_time = time.perf_counter() - t0

    # 4. MLP: oversample the fraud class in the training split only (1 fraud : 4 real).
    rng = np.random.default_rng(SEED)
    pos = np.where(y_tr == 1)[0]
    neg = np.where(y_tr == 0)[0]
    extra = rng.choice(pos, size=max(0, len(neg) // 4 - len(pos)), replace=True)
    order = rng.permutation(np.concatenate([neg, pos, extra]))
    t0 = time.perf_counter()
    mlp = make_mlp(SEED).fit(X_tr.iloc[order], y_tr[order])
    mlp_time = time.perf_counter() - t0

    # 5. Thresholds from validation, final numbers from test only.
    results = {}
    curves = {}
    for name, model in [("Logistic Regression (baseline)", lr), ("MLP 128-64 (proposed)", mlp)]:
        thr = best_threshold(y_va, model.predict_proba(X_va)[:, 1])
        prob_te = model.predict_proba(X_te)[:, 1]
        results[name] = scores(y_te, prob_te, thr)
        curves[name] = precision_recall_curve(y_te, prob_te)

    raw_text = (raw["title"].fillna("") + " " + raw["description"].fillna(""))
    rule_pred = raw_text.iloc[i_test].map(lambda t: int(bool(check_rules(t)))).to_numpy()
    results["Keyword rules only"] = scores(y_te, rule_pred.astype(float), 0.5)
    results["Keyword rules only"]["average_precision"] = None

    # 6. Rule base check on the training split (rules are for explanation, not scoring).
    rule_rows = []
    tr_text = raw_text.iloc[i_train]
    for r in RULES:
        hit = tr_text.map(r.matches).to_numpy()
        rule_rows.append({"rule": r.rule_id, "name": r.name, "hits": int(hit.sum()),
                          "fraud_share_of_hits": round(float(y_tr[hit].mean()), 3) if hit.any() else None,
                          "source": r.source})
    pd.DataFrame(rule_rows).to_csv(OUT / "rule_check_train.csv", index=False)

    # 7. Group-wise error rates on the test split (fairness check).
    mlp_thr = results["MLP 128-64 (proposed)"]["threshold"]
    pred_te = (mlp.predict_proba(X_te)[:, 1] >= mlp_thr).astype(int)
    group_rows = []
    for col in META_COLS:
        for g, sub in X_te.assign(y=y_te, p=pred_te).groupby(col):
            neg_n, pos_n = int((sub.y == 0).sum()), int((sub.y == 1).sum())
            group_rows.append({
                "attribute": col, "group": g, "ads": len(sub), "fraud_ads": pos_n,
                "false_positive_rate": round(float(((sub.p == 1) & (sub.y == 0)).sum() / neg_n), 3) if neg_n else None,
                "false_negative_rate": round(float(((sub.p == 0) & (sub.y == 1)).sum() / pos_n), 3) if pos_n else None,
            })
    pd.DataFrame(group_rows).to_csv(OUT / "group_errors_test.csv", index=False)

    # 8. Failure cases for manual review (titles only, no contact details).
    te = raw.iloc[i_test].assign(prob=mlp.predict_proba(X_te)[:, 1], pred=pred_te)
    fails = te[te.pred != te.fraudulent][["title", "fraudulent", "prob"]].copy()
    fails["type"] = np.where(fails.fraudulent == 1, "false negative", "false positive")
    fails.sort_values("prob", ascending=False).to_csv(OUT / "failure_cases_test.csv", index=False)

    # 9. Latency of one full check (features + score + explanation + rules).
    times = []
    for _, r in raw.iloc[i_test[:40]].iterrows():
        t0 = time.perf_counter()
        f = to_frame(r["title"], r["description"], r["salary_range"], r["required_experience"], r["required_education"])
        p = mlp.predict_proba(f)[0, 1]
        explain_terms(mlp, f)
        check_rules(f"{r['title']} {r['description']}")
        risk_band(p, mlp_thr)
        times.append(time.perf_counter() - t0)

    meta = {
        "dataset": "OpenML 46655 fake_job_postings2 (EMSCAD subset)",
        "dataset_sha256": data_sha,
        "rows_loaded": n_loaded, "missing_descriptions": n_loaded - n_before,
        "duplicates_removed": n_before - len(raw), "rows_after_dedup": len(raw),
        "split_method": "StratifiedGroupKFold by cleaned description, 14/3/3 of 20 folds",
        "fraud_after_dedup": int(y_all.sum()),
        "split": {"train": len(i_train), "validation": len(i_val), "test": len(i_test),
                  "train_fraud": int(y_tr.sum()), "validation_fraud": int(y_va.sum()), "test_fraud": int(y_te.sum())},
        "mlp_training_rows_after_oversampling": int(len(order)),
        "train_seconds": {"baseline": round(lr_time, 1), "mlp": round(mlp_time, 1)},
        "latency_seconds": {"mean": round(float(np.mean(times)), 3), "max": round(float(np.max(times)), 3)},
        "mlp_input_features": int(mlp.named_steps["clf"].n_features_in_),
        "tfidf_terms": int(len(mlp.named_steps["features"].named_transformers_["tfidf"].vocabulary_)),
        "sklearn": sklearn.__version__, "seed": SEED,
        "results_test": results,
    }
    (OUT / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    joblib.dump({"model": mlp, "threshold": mlp_thr, "sklearn": sklearn.__version__}, OUT / "models" / "mlp.joblib")
    joblib.dump({"model": lr, "threshold": results["Logistic Regression (baseline)"]["threshold"]},
                OUT / "models" / "baseline_lr.joblib")

    # 10. Figures for the design document.
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    colors = {"Logistic Regression (baseline)": "#7a7a7a", "MLP 128-64 (proposed)": "#1f5fa8"}
    for name, (p, r, _) in curves.items():
        ax.plot(r, p, label=f"{name}, AP {results[name]['average_precision']:.3f}", color=colors[name], lw=2)
    rp = results["Keyword rules only"]
    ax.scatter([rp["recall"]], [rp["precision"]], color="#c0392b", zorder=3,
               label=f"Keyword rules only (P {rp['precision']:.2f}, R {rp['recall']:.2f})")
    ax.axhline(y_te.mean(), color="#bbbbbb", ls="--", lw=1, label=f"Random guess ({y_te.mean():.2f})")
    ax.set_xlabel("Recall (fraud class)")
    ax.set_ylabel("Precision (fraud class)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "pr_curve_test.png")
    plt.close(fig)

    r = results["MLP 128-64 (proposed)"]
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=200)
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Real", "Fake"])
    ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_mlp_test.png")
    plt.close(fig)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
