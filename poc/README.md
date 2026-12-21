# Automated Fake Job Detector - proof of concept

SCSE3103 Cognitive Computing, Section 02, Group 4. This folder is the proof of concept (PoC) for the
Project Design stage. It checks one job advert and gives a fraud risk level, the words that affected
the score and warning signs from a small rule base. It is advisory only.

## Run it

Python 3.13 on Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\download_data.py
.venv\Scripts\python scripts\train_poc.py
.venv\Scripts\python -m pytest -q
.venv\Scripts\streamlit run app.py
```

`download_data.py` gets OpenML dataset 46655 (about 9.6 MB) and checks its SHA-256 hash.
`train_poc.py` can take several minutes on a laptop CPU and writes everything to `outputs/`.

## Folders

| Path | What it is |
|---|---|
| `src/fjd/text.py` | Text cleaning, masks URLs, emails and phone numbers |
| `src/fjd/validate.py` | Input checks (empty, too short, too long, non-English) |
| `src/fjd/rules.py` | Rule base R1 to R9 (IF-THEN warning signs with sources) |
| `src/fjd/model.py` | Features, logistic regression baseline, MLP, risk bands, explanation |
| `scripts/train_poc.py` | Split, train, tune threshold on validation, test once, save results |
| `app.py` | Streamlit interface |
| `tests/` | pytest tests for rules, validation, cleaning and the trained model |
| `outputs/` | `metrics.json`, figures, rule check, group errors, failure cases |
| `MODEL_CARD.md` | Short model card |

`data/raw/` and `outputs/models/` are not committed. The MLP file is about 83 MB, so rebuild it
with `train_poc.py` instead of committing it.

## Data

EMSCAD by Vidros et al. (2017), via the Kaggle copy by Bansal (2020, CC0) and the OpenML subset 46655
(12,725 adverts, 6 columns). Used for academic coursework only.

## Evaluation

The split groups identical descriptions after cleaning, even when the job titles differ.
With seed 42, 14 of 20 stratified group folds go to training, three to validation and
three to testing. Oversampling applies only to the MLP training set. Both learned models
use the full-precision threshold that maximises validation F1. See the
[model card](MODEL_CARD.md) for held-out results and limitations.

Run the tests **after training** to include the model and Streamlit checks.
Without the local model, pytest skips those two checks. Only load model files
you trained yourself.

## Privacy

The app does not save or log the pasted text. Streamlit usage statistics are switched off in
`.streamlit/config.toml`. Do not paste IC numbers, bank details or CVs.
