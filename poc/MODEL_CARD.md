# Model card - Fake Job Detector MLP (PoC, 15 Dec 2026)

**Use.** Gives job seekers a second opinion on one English job advert. Advisory only. Not for
blacklisting employers, hiring decisions or legal evidence.

**Model.** scikit-learn MLPClassifier, 20,023 inputs (TF-IDF word 1-2 grams, one-hot experience and
education, salary-stated flag), hidden layers 128 and 64 (ReLU), logistic output, Adam, batch 128,
L2 alpha 0.0001, 12 epochs, seed 42. 2,571,393 weights.

**Data.** OpenML 46655 (EMSCAD subset, 2012 to 2014 adverts). After removing 1 empty and 139
duplicate adverts: 12,585 adverts, 535 fake (4.3%). Stratified split 8,809 / 1,888 / 1,888.
Fake adverts oversampled to 1:4 in the training split only.

**Threshold.** 0.192, chosen on the validation split for the best F1. Risk bands: High at or above
the threshold, Medium at or above half of it, Low below that.

**Test results (1,888 adverts, 80 fake).** Precision 0.769, recall 0.500, F1 0.606, PR-AUC 0.680.
Logistic regression baseline: precision 0.755, recall 0.463, F1 0.574, PR-AUC 0.676.
Keyword rules only: precision 0.255, recall 0.163, F1 0.198.

**Known limits.**
- Half of the fake adverts in the test split are missed at this threshold.
- Training loss reached about 0.001, so the MLP overfits; early stopping is planned.
- Old adverts (2012 to 2014); new scam styles (for example WhatsApp recruitment) are not
  covered well.
- Only 80 fake adverts in the test split, so small differences between models are not reliable.
- English only.

**Fairness check.** False positive rate stayed between 0.0% and 1.4% for experience and education
groups with at least 100 adverts. False negative rates per group are not reliable because each group
has very few fake adverts.
