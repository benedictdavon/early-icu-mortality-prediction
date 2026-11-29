# Evaluation protocol

All results in this repository follow the same protocol. The prediction is made
six hours after ICU admission, for death during the index hospital admission.

## Cohort

- One stay per patient: the first ICU stay, chosen before any eligibility filter,
  so an excluded first stay is never replaced by a later one.
- The patient must be alive and still in the ICU at hour six.
- The label is the index admission's in-hospital death flag.

## Split

- One split manifest (`tools/make_split_manifest.py`) is shared by every model.
- 60% training, 20% validation, 20% test, stratified on the outcome and grouped
  by patient, so no patient appears in two splits.
- The split seed is fixed (42). Model seeds change training only, never the
  split.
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
that file exists, and test scores never feed back into a choice.

## Metrics

- **Average precision (AP)** is the primary metric. With 18% of patients dying,
  it reflects how well deaths are ranked better than AUROC does.
- **AUROC** and the **Brier score** are reported alongside it.
- **Calibration:** slope, mean predicted risk against observed rate, expected
  calibration error, and a reliability curve in equal-count bins.
- **Operating points:** the tabular suite reports precision, recall, specificity,
  F1 and NPV at three thresholds chosen on validation: high sensitivity,
  balanced F1, and high precision.

## Uncertainty

- Models with random training are run with seeds 1, 2 and 3 and reported as the
  mean with the range across seeds.
- Model comparisons use a paired bootstrap with 1,000 resamples of patients:
  both models are scored on the same resampled patients.
- A difference smaller than either model's seed-to-seed range is treated as
  noise, whatever its interval says.

## Evidence status

Every patient in the current extract was seen in a test partition during earlier
development, so every result is labelled exploratory. The
[medication experiment](medication_experiment.md#evaluating-on-new-patients)
describes how a frozen model is evaluated on patients it has never seen.

## Reporting

Only aggregate results are written to reports and committed. Per-patient
probabilities stay in local run directories.
