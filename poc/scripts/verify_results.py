"""Repeat the split and check both saved models against the published counts."""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_poc import (BASELINE, DATA, OUT, PROPOSED, SHA256, best_threshold,
                               build_frame, clean_text, passes_ac2, scores, split_adverts)


def require(ok, description):
    if not ok:
        raise ValueError(description)


def main():
    report = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    require(hashlib.sha256(DATA.read_bytes()).hexdigest() == SHA256 == report["dataset_sha256"],
            "Dataset or reported hash changed")
    raw = pd.read_parquet(DATA).dropna(subset=["description"]).copy()
    keys = (raw.title.fillna("") + "|" + raw.description).str.lower().str.strip()
    raw = raw.loc[~keys.duplicated()].reset_index(drop=True)
    y = raw.fraudulent.astype(int).to_numpy()
    train, val, test = split_adverts(raw.description, y)
    parts = [train, val, test]
    require(np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(raw))), "Incomplete split")
    for column in (raw.description, raw.title.fillna("") + " . " + raw.description):
        cleaned = column.map(clean_text)
        groups = [set(cleaned.iloc[idx]) for idx in parts]
        require(sum(map(len, groups)) == len(set.union(*groups)), "Overlapping groups")
    print("All rows accounted for. No repeated descriptions or combined texts across splits.")
    for split, idx in zip(("train", "validation", "test"), parts):
        require(len(idx) == report["split"][split] and
                y[idx].sum() == report["split"][split + "_fraud"], f"Counts changed for {split}")

    val_frame, test_frame = build_frame(raw.iloc[val]), build_frame(raw.iloc[test])
    for name, file in [(BASELINE, "baseline_lr"), (PROPOSED, "hybrid")]:
        bundle = joblib.load(OUT / "models" / f"{file}.joblib")
        model = bundle["model"]
        pred = model.predict_proba(val_frame)[:, 1]
        cutoff = best_threshold(y[val], pred)
        require(np.isclose(cutoff, bundle["threshold"], atol=1e-12, rtol=0), "Threshold mismatch")
        for key, labels, prob in [("results_validation", y[val], pred),
                                  ("results_test", y[test], model.predict_proba(test_frame)[:, 1])]:
            actual = scores(labels, prob, bundle["threshold"])
            require(actual == report[key][name], f"Metrics mismatch for {name} on {key}")
            print(name, key, "TP", actual["tp"], "FP", actual["fp"], "FN", actual["fn"],
                  "precision", actual["precision"], "recall", actual["recall"])
    result = report["results_test"][PROPOSED]
    require(passes_ac2(result) == report["ac2_test_passed"], "Wrong AC2 status")
    print("AC2:", "met" if passes_ac2(result) else "not met")


if __name__ == "__main__":
    main()
