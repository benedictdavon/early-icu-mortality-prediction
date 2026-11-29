# Model Card

## Intended Use

Retrospective research on whether ICU data available six hours after ICU
admission can predict in-hospital mortality. The project began as an academic
AI in EHR course assignment.

## Not Intended For

This repository is not a clinical decision-support system. The models should
not be used for triage, treatment decisions, alarm generation, or deployment in
care settings without external validation, calibration, governance review, and
clinical safety evaluation.

## Population and Outcome

The data are a course-provided MIMIC-IV extract. MIMIC-IV is credentialed
health data and is not redistributed in this repository.

The cohort uses the first ICU stay for each patient. The prediction time is six
hours after ICU admission, and patients must be alive and still in the ICU at
that time. The positive outcome is death during the index hospital admission.
Of 16,651 eligible patients, 3,027 died in hospital (18.18%).

## Models

- **Bedside ensemble.** Fixed-weight probability average of LightGBM (25%),
  XGBoost (25%), a residual MLP (35%) and MAFNet-T+S (15%). The tabular models
  use physiology, admission context, structured bedside assessments (GCS, RASS,
  exam findings, respiratory support) and additional labs, and each averages
  seeds 1, 2 and 3.
- **Trajectory hybrid.** Equal-weight average of the frozen bedside ensemble and
  three models (LightGBM, XGBoost, residual MLP) refit with additional
  assessment summaries and structured chart indicators.
- **MAFNet**, a custom missingness-aware temporal fusion network, in
  static-only (MAFNet-S), temporal plus static (MAFNet-T+S) and full variants.
- **Tabular model suite:** logistic regression, random forest, ExtraTrees,
  XGBoost and LightGBM. CatBoost and EBM are optional backends.
- **Medication challenger:** the trajectory hybrid refit with a count of
  distinct verified medication orders and nine medication-group indicators.
  Orders must be entered at or after ICU admission and verified by hour six. An
  order records prescribing intent, not administration.

## Evaluation

All models share one patient-grouped, stratified split: 9,990 training, 3,330
validation and 3,331 test patients. Preprocessing is fit on training rows only.
Early stopping, calibration, thresholds and model selection use validation rows
only, and selection is frozen before the test split is scored. Confidence
intervals use 1,000 paired patient bootstrap resamples. See
[`docs/evaluation_protocol.md`](docs/evaluation_protocol.md).

Metrics: average precision (AP, primary), AUROC, Brier score, paired bootstrap
differences, and threshold metrics (precision, recall, F1, specificity, NPV).

## Performance

Test split, 3,331 patients, 606 deaths:

| Model | AP | AUROC | Brier | Calibration slope |
|---|---:|---:|---:|---:|
| Trajectory hybrid | 0.6501 | 0.8631 | 0.0995 | 1.03 |
| Bedside ensemble | 0.6444 | 0.8615 | 0.1007 | 1.10 |
| LightGBM on the original measurement channels | 0.4981 | 0.8021 | 0.1202 | 0.88 |
| MAFNet-T+S (validation-selected checkpoint) | 0.4738 | 0.7803 | 0.1233 | 0.96 |

The bedside ensemble's AP advantage over the LightGBM baseline is +0.146 (95%
CI 0.120 to 0.175). The trajectory hybrid's gain over the bedside ensemble is
not significant (+0.0057 AP, 95% CI −0.0031 to 0.0154). Both ensembles are well
calibrated (expected calibration error about 0.02) but slightly under-predict
overall: 16.8% mean predicted risk against 18.2% observed for the trajectory
hybrid. Details: [`docs/bedside_benchmark.md`](docs/bedside_benchmark.md#calibration).

On the same 3,330 validation patients, the medication challenger scored 0.6640
AP and 0.8636 AUROC against 0.6572 and 0.8617 for the trajectory hybrid. The
paired AP difference was +0.0068 (95% CI 0.0020 to 0.0118); the AUROC interval
spans zero. The validation set also supplied neural early stopping, so the
challenger still needs evaluation on new patients. Details:
[`docs/cohort_admission_reason.md`](docs/cohort_admission_reason.md).

The corrected MAFNet benchmark (mean across seeds 1, 2 and 3) is in
[`docs/results_summary.md`](docs/results_summary.md).

## Limitations

- **No independent holdout.** Every patient in this extract was already seen in
  a test partition during earlier development, so all results are exploratory.
- Single-source retrospective data; ordering practices, charting and outcome
  prevalence differ between sites.
- Calibration was measured on the development cohort's test split only. Absolute
  risks will drift in a new population, and no threshold for clinical action is
  established.
- Subgroup performance has not been evaluated for the current models.
- The runnable demo uses synthetic data only; the real results need restricted
  MIMIC-IV access. Raw records, patient-level predictions and model artifacts
  stay local.

## Ethical and Safety Notes

Mortality prediction can influence care allocation if misused. False negatives
may miss high-risk patients; false positives may cause unnecessary escalation or
alarm fatigue. Any future deployment would require prospective validation,
subgroup fairness analysis, calibration monitoring, and clinician-facing
explanations.
