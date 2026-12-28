# Leakage audit

Before building on the course project, I audited the original pipeline. I found
eight defects. Most of them let information from after the six-hour prediction
time, or from the test patients, reach the models. After fixing them,
LightGBM's test average precision (AP) fell from 0.63 to 0.48.

## Method

I reproduced each suspected defect on a small synthetic input before changing
any code, for example a lab result released after the cutoff or a temperature
recorded in Fahrenheit. Where the original run's saved artifacts could answer a
question directly, such as how labels were assigned, which rows the feature
selector used, or what a checkpoint contained, I measured it from aggregate
counts. Each fix then got a regression test built from the same synthetic case.

## Findings

| # | Defect | Effect | Measured on the original run |
|---|---|---|---|
| 1 | Cohort eligibility was based on the first charted record instead of ICU admission. | Patients who died or left the ICU before hour six stayed in the cohort, so their outcome was effectively visible during the observation window. | 192 stays with death before hour six (about 6% of deaths) and 123 that left the ICU before hour six. 44 met both conditions, so 271 stays were removed. |
| 2 | Mortality labels were matched by patient instead of admission. | A death during a later admission was counted as a death in the index stay. | 302 survivors labelled as deaths; prevalence 20.87% instead of 19.08%. |
| 3 | "Prior" diagnoses included the current and later admissions. | Discharge billing codes from the index admission, and metastatic cancer codes from later admissions, became features. | Reproduced on synthetic histories; both features were MAFNet inputs. |
| 4 | Measurements from outside the six-hour window were used. | Hour-zero features accepted values from any time before admission, such as a lactate taken 72 hours earlier, and lab results counted from the time of collection even when they were released after the cutoff. | Reproduced on synthetic events. |
| 5 | Fahrenheit and Celsius temperatures shared one variable. | 98.6 °F was treated as a fever, which inflated SIRS and critical-value counts. | Reproduced on synthetic events. |
| 6 | Feature selection was fit on all rows. | The XGBoost feature selector saw the test patients' outcomes before the split. | The selection logs show all 16,922 rows. |
| 7 | Raw timestamps were used as features. | MAFNet's aggregate branch one-hot encoded admission timestamps. | 50,750 of its 52,506 aggregate inputs were timestamp indicators. |
| 8 | MAFNet had three training bugs. | The input decay could not learn because its gradient was zero at initialization, the next-bin forecasting task could see future bins, and hidden values stayed visible through their time and count inputs. | All 86 decay parameters in the saved checkpoint were still at their initial value. |

## Effect on the results

| | Before | After |
|---|---:|---:|
| Cohort | 16,922 stays | 16,651 stays |
| In-hospital mortality | 20.87% | 18.18% |
| LightGBM, test AP | 0.6289 | 0.4829 (mean of 3 seeds) |
| LightGBM, test AUROC | 0.8475 | 0.7875 (mean of 3 seeds) |
| MAFNet temporal + static, test AP | 0.5896 | 0.4857 (mean of 3 seeds) |

The drop comes from all the fixes together; I did not measure each one
separately. The corrected numbers are the baseline for everything that follows.
An ensemble with bedside inputs later reached test AP 0.64 on the corrected cohort
(see the [bedside and trajectory report](bedside_benchmark.md)).

## Safeguards in place now

- Cohort eligibility, feature windows and the temporal tensors all use the same
  prediction time, `intime + 6h`, from one helper. A stay is eligible only if the
  patient is alive and still in the ICU at that time.
- A lab or charted value counts only if it was stored by the cutoff.
- One patient-grouped split manifest is shared by every model and checked by hash
  at each stage. Preprocessing and feature selection are fit on training data
  only.
- Each benchmark writes its model choice to a hashed `selection.json` before the
  test set is scored once.
- `tools/validate_corrected_inputs.py` stops a run if the cohort, features,
  events and split do not match, or if a removed column reappears.
- Each finding has synthetic regression tests:

  | Finding | Tests |
  |---|---|
  | 1 | `test_cohort_eligibility.py` |
  | 2 | `test_mortality_labels.py` |
  | 3 | `test_prior_history.py` |
  | 4 | `test_observation_availability.py`, `test_temporal_events_availability.py` |
  | 5 | `test_temperature_units.py` |
  | 6 | `test_train_only_preprocessing.py`, `test_selection_protocol.py`, `test_split_manifest.py` |
  | 7 | `test_mafnet_branch_features.py` |
  | 8 | `test_mafnet_input_decay.py`, `test_mafnet_causal_forecast.py`, `test_mafnet_corruption_consistency.py` |

## Notes

Seven of the eight defects were in data preparation (cohort, labels, features and
preprocessing). None of them raised an error or a warning, and the original
0.63 AP looked plausible. Reproducing each bug
on a small synthetic example first made the fixes straightforward, and those
examples now serve as the regression tests.
