# Evaluation protocol

This protocol covers the corrected, bedside, trajectory and medication experiments.
The [shared-input benchmark](../reports/shared_input_benchmark.md) uses the same cohort
and split, but it compares models out-of-fold on the training patients under its
[own protocol](../shared_input_benchmark_protocol.md). The prediction is made
six hours after ICU admission, and the outcome is death during the same hospital
admission.

## Cohort

- Each patient contributes one stay, the first ICU stay. It is chosen before the
  eligibility filters, so an excluded first stay is never replaced by a later one.
- The patient must be alive and still in the ICU at hour six.
- The label is the index admission's in-hospital death flag.

## Split

- One split manifest (`tools/make_split_manifest.py`) is shared by every model.
- 60% training, 20% validation, 20% test, stratified on the outcome and grouped
  by patient, so no patient appears in two splits.
- The split seed is fixed at 42. Model seeds affect training only, not the split.
- The manifest's SHA-256 is recorded for each run and checked at every stage. A
  resumed run stops if it changes.

## What each split is used for

| Split | Used for |
|---|---|
| Training | Fitting models, and fitting imputation, scaling, encoding and feature selection |
| Validation | Early stopping, checkpoint choice, calibration (Platt scaling for MAFNet), thresholds, and model and blend selection |
| Test | One final score per frozen model |

Each benchmark writes its validation ranking and chosen model to
`selection.json` and records the file's hash. The test split is scored only after
that file exists, and test scores are never used to make a choice.

## Metrics

- Average precision (AP) is the main metric. Because only 18% of patients die,
  AP reflects how well deaths are ranked more directly than AUROC does.
- AUROC and the Brier score are reported alongside it.
- Calibration is reported as the calibration slope, mean predicted risk against
  the observed rate, expected calibration error, and a reliability curve in
  equal-count bins. Published bins are merged until each holds at least 10
  deaths and 10 survivors.
- The tabular suite also reports precision, recall, specificity, F1 and NPV at
  three thresholds chosen on validation: high sensitivity, balanced F1 and high
  precision.

## Uncertainty

- Models that depend on a random seed are trained with seeds 1, 2 and 3 and reported as the
  mean with the range across seeds.
- Model comparisons use a paired bootstrap with 1,000 resamples of patients:
  both models are scored on the same resampled patients.
- A difference smaller than either model's seed-to-seed range is treated as
  noise, even if its bootstrap interval excludes zero.

## Evidence status

Every patient in the current extract was in a test split during earlier
development, so all results are labelled exploratory. The
[medication experiment](../reports/medication_experiment.md#evaluating-on-new-patients)
describes how a saved model can be evaluated on new patients.

## Reporting

Reports and commits contain aggregate results only. Per-patient probabilities
stay in local run directories.
