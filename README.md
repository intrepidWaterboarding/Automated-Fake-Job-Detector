# Automated Fake Job Detector

SCSE3103 Cognitive Computing, Section 02, Group 4

Our [Streamlit prototype](poc/README.md#run-it) checks an English job advert for signs of fraud. A text SVM and Extra Trees produce a risk score. Nine separate rules explain common warning signs. A score alone cannot verify an employer.

## Project design

1. [Introduction and changes from the proposal](docs/design/1.0-introduction.md)
2. [Revised requirements and acceptance criteria](docs/design/2.0-revised-requirements.md)
3. [System design and diagrams](docs/design/3.0-system-design.md)
4. [Cognitive method design](docs/design/4.0-cognitive-method-design.md)
5. [Data management plan](docs/design/5.0-data-management-plan.md)
6. [Evaluation plan and test cases](docs/design/6.0-evaluation-plan.md)
7. [Proof of concept and results](docs/design/7.0-proof-of-concept.md)
8. [Security, ethics and trustworthiness](docs/design/8.0-security-ethics-trustworthiness.md)
9. [Prototype plan and milestones](docs/design/9.0-prototype-plan.md)

[References](docs/design/references.md) / [Training rule checks](poc/outputs/rule_check_train.csv) / [Setup and tests](poc/README.md) / [Appendix C: group error rates](docs/design/appendix-c-group-errors.md)

## Results and limitations

On the [grouped test split](poc/outputs/metrics.json), the model caught 58 of 81 fraudulent adverts and flagged 58 genuine adverts. Recall was 71.60% and precision was 50.00%, exactly at the precision target. False positive rates ranged from 0.7% to 11.1% across eligible groups, exceeding our five-point limit. The [model card](poc/MODEL_CARD.md) explains the trade-off and why we still need to evaluate recent adverts.
