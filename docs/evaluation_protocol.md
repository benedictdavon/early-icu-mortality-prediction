# Evaluation Protocol

The project uses retrospective train/validation/test evaluation for early ICU
mortality prediction at a fixed prediction time of ICU admission plus 6 hours.

## Cohort

- First ICU stay per patient, chosen before any eligibility filter, so an
  excluded first stay is never replaced by a later one.
- The patient must be alive and still in the ICU at the 6-hour prediction time.
- Label: the index admission's in-hospital death flag.

## Corrected six-hour benchmark

One first ICU stay represents each patient. The frozen partitions contain 9,990 training, 3,330 validation and 3,331 historical test patients. Positive-class average precision (AP) measures how well the model ranks in-hospital deaths. The experiments report AP and AUROC on the same patients for each comparison.

The medication screen uses three stratified folds within the training partition (fold seed 173). Each patient receives one out-of-fold prediction for each feature set. The hybrid comparison uses historical validation, which also supplies neural early stopping. Paired 95% intervals resample the same patients for both models across 1,000 draws. They describe the fitted predictions on that partition.

The historical test has been examined during prior model development. For a new extract, the runner excludes patients used in earlier cohorts, reserves a fresh partition before training, and freezes the choice of challenger before scoring it. [Cohort and evaluation commands](cohort_admission_reason.md#run-with-additional-authorized-data)

## Split policy

- One split manifest (`tools/make_split_manifest.py`) shared by every model.
- 60% train, 20% validation, 20% test, stratified on `mortality`.
- Grouped by `subject_id`, so no patient appears in more than one split.
- Split seed `42`. Model seeds (1, 2 and 3 in the full profile) change training
  only, never the split.
- The manifest's sha256 is recorded per run and checked at every stage; a
  changed manifest stops a resumed run.

## Fitting Scope

- Imputers, scalers, encoders and feature selection are fit on training rows
  only.
- Early stopping, checkpoints, calibrators (Platt scaling for MAFNet) and
  thresholds are chosen on validation rows only.

## Model Selection

The corrected benchmark runs in two phases:

1. Train every model and score validation rows. Rank by validation average
   precision, with validation AUROC as the tie-break, and freeze the ranking in
   `selection.json`.
2. Verify the sha256 of `selection.json`, then score the test split once.

Test scores never feed back into selection.

## Threshold Policies

Thresholds are selected on validation probabilities only, then applied unchanged
to validation and test records:

| Policy | Intent |
|---|---|
| `high_sensitivity` | Favor recall for screening-style use |
| `balanced_f1` | Balance precision and recall |
| `high_precision` | Reduce false positives |

The tabular model suite reports these operating points alongside threshold-independent metrics.

## Metrics

- Average precision (primary)
- AUC-ROC
- Brier score
- Accuracy, precision, recall, specificity, F1 and NPV at each threshold policy

The benchmark reports each model as the mean, minimum and maximum across seeds,
and compares models with a paired bootstrap (1,000 resamples) on AP, AUROC and
Brier score. Resampling is by subject when a subject has more than one stay and
by stay otherwise. A paired difference smaller than either model's
seed-to-seed range is flagged "within seed variance".

## Evidence Status

Every patient in the current cohort has already been seen in a test partition
whose scores were inspected during development. No independent holdout exists,
so benchmark reports are labelled `exploratory`.

## Reporting Rule

Only aggregate results are written to reports. Per-stay probabilities stay in
the local run directory and are never committed.
