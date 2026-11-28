# Evaluation Protocol

The project uses retrospective train/validation/test evaluation for early ICU
mortality prediction.

## Corrected six-hour benchmark

One first ICU stay represents each patient. The frozen partitions contain 9,990 training, 3,330 validation and 3,331 historical test patients. Positive-class average precision (AP) measures how well the model ranks in-hospital deaths. The experiments report AP and AUROC on the same patients for each comparison.

The medication screen uses three stratified folds within the training partition (fold seed 173). Each patient receives one out-of-fold prediction for each feature set. The hybrid comparison uses historical validation, which also supplies neural early stopping. Paired 95% intervals resample the same patients for both models across 1,000 draws. They describe the fitted predictions on that partition.

The historical test has been examined during prior model development. For a new extract, the runner excludes patients used in earlier cohorts, reserves a fresh partition before training, and freezes the choice of challenger before scoring it. [Cohort and evaluation commands](cohort_admission_reason.md#run-with-additional-authorized-data)

## Original course split policy

- Target: `mortality`
- Default split: 60% train, 20% validation, 20% test
- Stratification: enabled
- Patient grouping: enabled when `subject_id` is available
- Random seed: `42` unless explicitly overridden

The validation split is used for threshold selection. The held-out test split is
reserved for final aggregate reporting.

## Threshold Policies

Thresholds are selected on validation probabilities only, then applied unchanged
to validation and test records:

| Policy | Intent |
|---|---|
| `high_sensitivity` | Favor recall for screening-style use |
| `balanced_f1` | Balance precision and recall |
| `high_precision` | Reduce false positives |

The original model suite reports these operating points alongside threshold-independent metrics.

## Metrics

Primary aggregate metrics:

- AUC-ROC
- Average precision
- Brier score
- Accuracy
- Precision
- Recall
- Specificity
- F1
- NPV

Calibration summaries are stored in each model's
`threshold_policy_report.json`. Bootstrap confidence intervals can be requested
from the model-suite runner with `--bootstrap-iterations`.

## Reporting Rule

Only aggregate results are written. Row-level predictions are intentionally not
saved by the model-suite and final-summary workflows.
