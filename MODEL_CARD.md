# Model card for six-hour ICU mortality prediction

## Population and outcome

The corrected benchmark uses the first ICU stay for each patient in a course-provided MIMIC-IV extract. The prediction time is six hours after ICU admission. Patients must still be in the ICU and alive at that time. The positive outcome is death during the index hospital admission. Of 16,651 eligible patients, 3,027 died in hospital.

## Models and inputs

The archived hybrid averages four probabilities with equal weights. Three come from LightGBM, XGBoost and a residual multilayer perceptron fitted on physiology, admission context and documented assessments. The fourth comes from an earlier bedside ensemble that includes MAFNet.

The medication challenger keeps the earlier bedside ensemble fixed. It refits the other three models with a count of distinct verified orders and nine medication-group indicators. Each order must be entered after or at ICU admission and verified by hour six. An order records prescribing intent. Actual administration would require a separate record.

## Evaluation

The frozen split contains 9,990 training patients, 3,330 validation patients and 3,331 historical test patients. On the same validation patients, the archived hybrid scored 0.6572 AP and 0.8617 AUROC. The medication challenger scored 0.6640 AP and 0.8636 AUROC. AP denotes average precision for in-hospital death.

The paired AP difference was 0.0068 (95% CI 0.0020 to 0.0118). The AUROC interval spans zero. The validation set also supplied neural early stopping. The archived model's 0.6501 AP and 0.8631 AUROC on historical test patients verify the saved model and preprocessing. The medication challenger awaits evaluation on fresh patients. [Experiment report](docs/cohort_admission_reason.md)

## Intended use and limits

The intended use is retrospective research. Data come from a single course extract. Ordering practices, chart availability and outcome prevalence may differ at other sites. These experiments measure ranking performance. They establish neither calibrated absolute risks for a new population nor a threshold for triage, treatment or alarms. Raw records, patient-level predictions and model artifacts remain local.
