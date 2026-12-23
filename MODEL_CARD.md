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

Two families of models are described here. They use different inputs and were
evaluated on different patients, so their numbers are not comparable.

**Selected for external testing: shared-input XGBoost.** Three-seed XGBoost
ensembles with Platt calibration, built only from inputs that can be
reconstructed in both MIMIC-IV and eICU
([spec v2](configs/external/eicu_shared_inputs_v2.yaml)):

- `xgboost_primary`: 3 static values, 20 bedside channels and 23 labs (264 columns);
- `xgboost_tier1_sensitivity`: the same without the labs (126 columns).

XGBoost was chosen over logistic regression and MAFNet-T+S under a decision rule
fixed before fitting ([report](docs/reports/shared_input_benchmark.md)). The fitted bundles
contain MIMIC patient lists and are not published.

**Historical MIMIC-only models.**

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

All models share one patient-grouped, stratified split: 9,990 training, 3,330
validation and 3,331 test patients. Preprocessing is fit on the training set.
For the historical MIMIC-only models, early stopping, calibration, thresholds and model selection use the validation
set, and each model is fixed before the test set is scored. Confidence intervals
come from 1,000 paired bootstrap resamples of patients. See the
[evaluation protocol](docs/methods/evaluation_protocol.md).

The shared-input benchmark compared its three model families out-of-fold on the
same three patient-grouped folds of the 9,990 training patients, all reading one
table of eligible observations. It never loaded the test split. The selected
recipe was then refit on the training patients and scored once on the 3,330
validation patients ([protocol](docs/shared_input_benchmark_protocol.md)).

Metrics: average precision (AP, the main metric), AUROC, Brier score,
calibration, and precision, recall, F1, specificity and NPV at chosen thresholds.

## Performance

### Shared-input XGBoost (MIMIC-IV only)

| Profile | Out-of-fold AP, 9,990 training patients | Validation AP, 3,330 patients (scored once) | Validation calibration slope |
|---|---:|---:|---:|
| `xgboost_primary` | 0.560 [0.536, 0.584] | 0.572 | 1.065 |
| `xgboost_tier1_sensitivity` | 0.540 [0.516, 0.564] | 0.544 | 1.107 |

- **Against MAFNet.** MAFNet-T+S minus XGBoost on the primary profile was
  −0.0004 AP (paired 95% interval −0.014 to 0.014). That missed the
  prespecified +0.01 bar for choosing MAFNet. The interval is too wide to show
  that the two models are equivalent.
- **Latency.** Median single-thread CPU latency per patient, end to end, was
  33 ms for XGBoost and 55 ms for MAFNet.
- **Calibration.** On validation, the refit under-predicts slightly: 17.0% mean
  predicted risk against 18.2% observed.

**External performance: not measured.** Both frozen XGBoost bundles completed
an outcome-free inference rehearsal on the eICU demo, but external performance
remains unmeasured pending credentialed eICU-CRD v2.0 access and verified
exclusion of demo patients. See the [eICU handoff](docs/reports/external_validation_status.md).

### Historical MIMIC-only models (exploratory test split)

Test set, 3,331 patients, 606 deaths:

| Model | AP | AUROC | Brier | Calibration slope |
|---|---:|---:|---:|---:|
| Trajectory hybrid | 0.6501 | 0.8631 | 0.0995 | 1.03 |
| Bedside ensemble | 0.6444 | 0.8615 | 0.1007 | 1.10 |
| LightGBM on the original measurement channels | 0.4981 | 0.8021 | 0.1202 | 0.88 |
| MAFNet-T+S (validation-selected checkpoint) | 0.4738 | 0.7803 | 0.1233 | 0.96 |

The bedside ensemble improves on the LightGBM baseline by 0.146 AP (95% CI 0.119
to 0.175). The trajectory hybrid's further gain of 0.0057 AP (−0.0031 to 0.0154)
is not significant. Both ensembles are well calibrated, with an expected
calibration error of about 0.02, but slightly under-predict overall: 16.8% mean
predicted risk against 18.2% observed for the trajectory hybrid. Details are in
the [bedside report](docs/reports/bedside_benchmark.md#calibration).

On the 3,330 validation patients, the medication model scored 0.6640 AP and
0.8636 AUROC, against 0.6572 and 0.8617 for the trajectory hybrid. The AP gain is
0.0068 (95% CI 0.0020 to 0.0118); the AUROC interval includes zero. The
validation set was also used for early stopping, so the model still needs to be
tested on new patients. Details are in the
[medication report](docs/reports/medication_experiment.md).

The corrected MAFNet benchmark, averaged over three seeds, is in
the [corrected benchmark](docs/reports/corrected_benchmark.md).

## Limitations

- There is no independent holdout. Every patient in this extract was already in a
  test split during earlier development, so all results are exploratory.
- The data come from a single source. Ordering, charting and mortality rates
  differ between hospitals. No model has an external performance estimate yet.
  On the eICU demo, GCS and RASS were charted far less often than in MIMIC
  (GCS in about 40% of stays against 88–89%), so external inputs will be
  sparser.
- Calibration was only measured on MIMIC-IV patients from this extract. Predicted risks will
  drift in a new population, and no clinical decision threshold has been set.
- Subgroup results ([subgroup analysis](docs/reports/subgroup_analysis.md)): AUROC is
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
