# Model Card

## Intended Use

This project is a retrospective machine learning study for an academic AI in
EHR course. It explores whether ICU data available by 6 hours after admission
can predict in-hospital mortality.

## Not Intended For

This repository is not a clinical decision-support system. The models should
not be used for triage, treatment decisions, alarm generation, or deployment in
care settings without external validation, calibration, governance review, and
clinical safety evaluation.

## Data

The project uses a course-provided subset derived from MIMIC-IV. MIMIC-IV is
credentialed health data and is not redistributed in this repository.

The latest cohort has 16,651 first ICU stays whose patients were alive and still
in the ICU at the 6-hour prediction time. In-hospital mortality is 18.18%.

## Model Families

- Logistic regression
- Random forest
- ExtraTrees
- XGBoost
- LightGBM
- CatBoost and EBM (optional backends)
- ICU6H-MAFNet, a missingness-aware temporal fusion network, in static-only,
  temporal+static and full variants

## Evaluation

All models share one patient-grouped, stratified 60/20/20 split. Preprocessing
is fit on training rows only; early stopping, calibration, thresholds and model
selection use validation rows only; and the test split is scored once, after
selection is frozen. See [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md).

Metrics: average precision (primary), AUC-ROC, Brier score, paired bootstrap
differences, and threshold metrics (precision, recall, F1, specificity, NPV).

## Performance

Test split of 3,331 stays (18.19% prevalence), mean across seeds 1, 2 and 3:

| Model | AP | AUROC | Brier |
|---|---:|---:|---:|
| MAFNet-T+S | 0.4857 | 0.7852 | 0.1218 |
| LightGBM | 0.4829 | 0.7875 | 0.1346 |
| MAFNet-Full | 0.4816 | 0.7846 | 0.1227 |
| MAFNet-S | 0.2733 | 0.6480 | 0.1429 |

These results are exploratory: every patient in the cohort has already been
seen in a test partition during development, and no independent holdout exists.
Full results are in [`docs/results_summary.md`](docs/results_summary.md).

## Limitations

- Single-source retrospective data limits generalizability.
- No independent holdout; results are exploratory.
- A runnable demo uses synthetic data only; the real results need restricted
  MIMIC-IV access.
- Class imbalance makes threshold selection clinically sensitive.
- Subgroup performance has not been evaluated for the current models.
- The models do not replace clinical judgment.

## Ethical And Safety Notes

Mortality prediction can influence care allocation if misused. False negatives
may miss high-risk patients; false positives may cause unnecessary escalation or
alarm fatigue. Any future deployment would require prospective validation,
subgroup fairness analysis, calibration monitoring, and clinician-facing
explanations.
