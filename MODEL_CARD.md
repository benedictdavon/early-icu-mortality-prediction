# Model Card

## Intended use

Retrospective research on predicting in-hospital mortality from ICU data
available six hours after ICU admission. The project started as a course
assignment on AI for electronic health records.

## Not intended for

These models are not a clinical decision-support system. They should not be used
for triage, treatment decisions, alarms or any deployment in care without
external validation, recalibration, governance review and a clinical safety
evaluation.

## Population and outcome

The data are a MIMIC-IV extract provided by the course. MIMIC-IV is credentialed
health data and is not included in this repository.

Each patient contributes their first ICU stay. The prediction is made six hours
after ICU admission, and the patient must be alive and still in the ICU at that
time. The outcome is death during the same hospital admission. Of the 16,651
eligible patients, 3,027 died in hospital (18.18%).

## Models

- Bedside ensemble: a weighted average of LightGBM (25%), XGBoost (25%), a
  residual MLP (35%) and MAFNet-T+S (15%). The tabular models use physiology,
  admission context, structured bedside assessments (GCS, RASS, exam findings,
  respiratory support) and extra labs, each averaged over seeds 1, 2 and 3.
- Trajectory hybrid: an equal-weight average of the bedside ensemble and three
  models (LightGBM, XGBoost, residual MLP) retrained with additional assessment
  summaries and chart indicators.
- MAFNet: a custom temporal network for missing and irregular measurements, in
  static-only (MAFNet-S), temporal plus static (MAFNet-T+S) and full variants.
- Tabular model suite: logistic regression, random forest, ExtraTrees, XGBoost
  and LightGBM. CatBoost and EBM are optional.
- Medication model: the trajectory hybrid retrained with the number of verified
  medication orders and nine drug-group indicators. Orders must be entered after
  ICU admission and verified by hour six. They show what was prescribed, which is
  not always what was given.

## Evaluation

All models use one patient-grouped, stratified split: 9,990 training, 3,330
validation and 3,331 test patients. Preprocessing is fit on the training set.
Early stopping, calibration, thresholds and model selection use the validation
set, and each model is fixed before the test set is scored. Confidence intervals
come from 1,000 paired bootstrap resamples of patients. See the
[evaluation protocol](docs/evaluation_protocol.md).

Metrics: average precision (AP, the main metric), AUROC, Brier score,
calibration, and precision, recall, F1, specificity and NPV at chosen thresholds.

## Performance

Test set, 3,331 patients, 606 deaths:

| Model | AP | AUROC | Brier | Calibration slope |
|---|---:|---:|---:|---:|
| Trajectory hybrid | 0.6501 | 0.8631 | 0.0995 | 1.03 |
| Bedside ensemble | 0.6444 | 0.8615 | 0.1007 | 1.10 |
| LightGBM on the original measurement channels | 0.4981 | 0.8021 | 0.1202 | 0.88 |
| MAFNet-T+S (validation-selected checkpoint) | 0.4738 | 0.7803 | 0.1233 | 0.96 |

The bedside ensemble improves on the LightGBM baseline by 0.146 AP (95% CI 0.120
to 0.175). The trajectory hybrid's further gain of 0.0057 AP (−0.0031 to 0.0154)
is not significant. Both ensembles are well calibrated, with an expected
calibration error of about 0.02, but slightly under-predict overall: 16.8% mean
predicted risk against 18.2% observed for the trajectory hybrid. Details are in
the [bedside report](docs/bedside_benchmark.md#calibration).

On the 3,330 validation patients, the medication model scored 0.6640 AP and
0.8636 AUROC, against 0.6572 and 0.8617 for the trajectory hybrid. The AP gain is
0.0068 (95% CI 0.0020 to 0.0118); the AUROC interval includes zero. The
validation set was also used for early stopping, so the model still needs to be
tested on new patients. Details are in the
[medication report](docs/medication_experiment.md).

The corrected MAFNet benchmark, averaged over three seeds, is in
[results_summary.md](docs/results_summary.md).

## Limitations

- There is no independent holdout. Every patient in this extract was already in a
  test split during earlier development, so all results are exploratory.
- The data come from a single source. Ordering, charting and mortality rates
  differ between hospitals.
- Calibration was only measured on this cohort's test set. Predicted risks will
  drift in a new population, and no clinical decision threshold has been set.
- Subgroup results ([subgroup analysis](docs/subgroup_analysis.md)): AUROC is
  0.81 to 0.89 across age groups, sexes and first ICU units, and calibration is
  close in most groups. A single risk threshold flags a much smaller share of
  deaths in low-mortality groups (67% under age 50 and 46% in the CVICU, against
  90% at 80 and over). The CCU predictions are too compressed (slope 1.27). Race
  and ethnicity and combinations of groups were not analyzed.
- The demo uses synthetic data. Reproducing the real results needs MIMIC-IV
  access. Raw records, patient-level predictions and model files stay local.

## Ethical and safety notes

A mortality model used in care could affect which patients receive treatment. A false
negative can miss a high-risk patient; a false positive can cause unnecessary
escalation or alarm fatigue. Any deployment would need prospective validation,
subgroup fairness analysis, calibration monitoring and explanations that
clinicians can use.
