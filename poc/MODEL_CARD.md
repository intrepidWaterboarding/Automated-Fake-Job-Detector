# Model card - Fake Job Detector MLP (PoC, 21 Dec 2026)

**Use.** Gives job seekers a second opinion on one English job advert. Advisory only. Not for
blacklisting employers, hiring decisions or legal evidence.

**Model.** scikit-learn MLPClassifier, 20,023 inputs (TF-IDF word 1-2 grams, one-hot experience and
education, salary-stated flag), hidden layers 128 and 64 (ReLU), logistic output, Adam, batch 128,
L2 alpha 0.0001, 12 epochs, seed 42. 2,571,393 weights.

**Data.** OpenML 46655 contains 12,725 adverts from 2012 to 2014. After removing one
missing description and 139 duplicate title/description pairs, 12,585 adverts remain,
including 535 labelled fake. Identical cleaned descriptions stay together across job titles.
The training, validation and test sets contain 8,811, 1,887 and 1,887 adverts respectively.
The MLP uses a 1:4 ratio of fake to genuine adverts after oversampling the training set.

**Decision rule.** The MLP threshold that maximised validation F1 was 0.2553 (rounded).
The app uses the saved full value. A score at or above that threshold is High risk.
A score at least half the threshold but below it is Medium risk. Lower scores are Low risk.
The score is not calibrated to the real-world prevalence of scams.

**Test results.** The test split contains 81 fake and 1,806 genuine adverts.
AP means average precision. The rules baseline flags any match.

| Method | Precision | Recall | F1 | AP | Fake ads detected | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 0.846 | 0.407 | 0.550 | 0.604 | 33 | 6 |
| Logistic regression | 0.756 | 0.383 | 0.508 | 0.589 | 31 | 10 |
| Keyword rules | 0.130 | 0.086 | 0.104 | - | 7 | 47 |

**Limitations.** The MLP missed 48 of 81 fake adverts. It falls short of the 0.70 recall
target. Old English adverts may not represent current recruitment scams. Identical
descriptions are grouped, but similar templates can still span splits. Results from the
earlier row-level split are not directly comparable. The next evaluation should use
grouped cross-validation and independent recent examples.

**Fairness check.** Across experience and education groups with at least 100 adverts,
false positive rates ranged from 0.0% to 1.3%. Each group had only 2 to 44 fake adverts,
so false negative rates are uncertain. See the [breakdown](outputs/group_errors_test.csv).
