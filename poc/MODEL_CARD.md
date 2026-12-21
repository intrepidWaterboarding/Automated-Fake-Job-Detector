# Model card - Fake Job Detector, 21 December 2026

Use this prototype to review one English job advert. Check the employer independently before sending money or documents. A low score cannot establish that an offer is safe.

## Data and decision

We verified OpenML 46655 by SHA-256, removed one missing description and 139 duplicate title/description pairs, and kept 12,585 adverts including 535 fakes. We kept the grouped split from commit `da2c3d3`. Seed 42 assigns 14, 3 and 3 of 20 stratified group folds to training, validation and testing. The sets have 8,811, 1,887 and 1,887 adverts, including 375, 79 and 81 fakes. Each cleaned description stays in one set. Similar templates may still occur across sets.

We compared text features and formatting signals on the validation data. A linear SVM reads binary TF-IDF unigrams and bigrams including punctuation. A forest of 220 extremely randomised trees reads aggregate writing style and job metadata. Rules give separate warnings. See [Section 4](../docs/design/4.0-cognitive-method-design.md) for the formula.

For each learned model we selected a threshold on validation by maximising the smaller of precision minus 0.50 and recall minus 0.70. The hybrid scored 0.593 precision and 0.810 recall on validation. We locked its threshold at 0.3797126082865291 before evaluation. The app uses the saved threshold. Scores at or above it mean High risk. Those from half the threshold up to it mean Medium risk. Lower scores mean Low risk. The displayed score is uncalibrated.

## Test results

| Method | Precision | Recall | F1 | Average precision | Caught | False alarms | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text SVM + style trees | 0.500 | 0.716 | 0.589 | 0.703 | 58 | 58 | 23 |
| Logistic regression | 0.510 | 0.617 | 0.559 | 0.589 | 50 | 48 | 31 |
| Keyword rules | 0.130 | 0.086 | 0.104 | - | 7 | 47 | 74 |

**AC2 passes on this split.** Recall is 58/81 and precision is 58/116. There is no precision margin. With one more false alarm at the same recall, AC2 would fail. The previous MLP at its F1 threshold caught 33 with six false alarms. The new approach catches 25 more at the cost of 52 extra false alarms. Both the model and the threshold policy changed. The earlier project had already reported results on these test rows, so independent recent examples are still needed.

**AC6 fails.** Among [groups with at least 100 adverts](outputs/group_errors_test.csv), the false positive rate ranged from 0.7% for Mid-Senior level to 11.1% for High School or equivalent. Even within education the gap is 10.1 percentage points, above the five-point limit. Small fraud counts make group recall uncertain. Review false alarms by education and experience before wider use.

The data is from 2012 to 2014. Current scams, other languages, unusual formatting and groups with little data may behave differently. Do not use the score to blacklist an employer or decide on a job application.
