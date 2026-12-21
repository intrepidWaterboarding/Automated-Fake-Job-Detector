# Appendix C: Group Error Analysis

The hybrid model was evaluated by the experience and education requirements stated in job adverts. The false positive rate (FPR) is the number of genuine adverts incorrectly flagged as High risk divided by the total number of genuine adverts in the group. The false negative rate (FNR) is the proportion of fraudulent adverts in a group that were missed.

The following table includes only groups with at least 100 adverts. Experience and education are separate breakdowns of the same 1,887 test adverts, so their totals must not be added together.

| Attribute | Group | Total adverts | Fraudulent | Genuine | FPR | FNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Experience | Associate | 253 | 2 | 251 | 3.2% | 50.0% |
| Experience | Entry level | 263 | 17 | 246 | 5.3% | 0.0% |
| Experience | Mid-Senior level | 452 | 15 | 437 | 0.7% | 33.3% |
| Experience | Not Applicable | 128 | 5 | 123 | 8.1% | 40.0% |
| Experience | Not stated | 675 | 37 | 638 | 3.4% | 35.1% |
| Education | Bachelor's Degree | 529 | 10 | 519 | 1.0% | 30.0% |
| Education | High School or equivalent | 210 | 11 | 199 | 11.1% | 18.2% |
| Education | Not stated | 833 | 44 | 789 | 2.5% | 31.8% |
| Education | Unspecified | 164 | 4 | 160 | 5.6% | 25.0% |

The approximate FPR differences, calculated using the rounded rates in the CSV, are:

| Comparison | Minimum FPR | Maximum FPR | Gap |
| --- | ---: | ---: | ---: |
| Experience | 0.7% | 8.1% | 7.4 percentage points |
| Education | 1.0% | 11.1% | 10.1 percentage points |
| All eligible rows | 0.7% | 11.1% | 10.4 percentage points |

**AC6 result: Not met.** The maximum gap exceeds the five-percentage-point target. Even when comparing education categories alone, the gap is about 10.1 percentage points.

The results should be interpreted carefully. For example, the Associate experience group includes only two fraudulent adverts. Missing one changes its FNR by 50 percentage points. Groups with fewer than 100 total adverts are excluded from the comparison, and a rate with a zero denominator is undefined rather than zero. These groups describe advert requirements, not protected characteristics of job seekers. The observed disparities do not establish why the errors occur.

The next evaluation should investigate false positives by category, test a version without metadata features using grouped cross-validation, and use new independently labelled examples before wider deployment.

**Source:** [Group errors CSV](../../poc/outputs/group_errors_test.csv), [model card](../../poc/MODEL_CARD.md).

**Review note (21 December 2026):** [Evidence revision af0ab010](https://github.com/intrepidWaterboarding/Automated-Fake-Job-Detector/tree/af0ab010d694a288bc6bd2d358de67393bcc4d3d/poc/outputs). The rounded subgroup rates and differences were checked from the supplied CSV with AI assistance. The author should review the draft and record their personal checks and AI-use declaration.
