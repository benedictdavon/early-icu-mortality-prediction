# Leakage audit

After the course ended, I audited the original pipeline before building on it.
The audit found eight defects. Most let information from after the six-hour
prediction time, or from the test patients, reach the models. Fixing them lowered
the best test average precision (AP) from 0.63 to 0.48. The old score was
inflated, not better.

## How the audit worked

Each suspected defect was reproduced on a small synthetic input before anything
was changed. A missing file, a lab result released after the cutoff, or a
temperature in Fahrenheit was enough to show the bug in isolation. Where the
original run's saved artifacts could answer a question (how labels were
assigned, which rows a feature selector saw, what a checkpoint contained), I
measured it directly from aggregate counts. Every fix then got a regression test
built from the same synthetic case.

## Findings

| # | Defect | How it leaked or distorted results | Measured on the original run |
|---|---|---|---|
| 1 | **Cohort eligibility tied to the wrong time.** Stays were kept if they lasted six hours from the first charted record, which usually precedes ICU admission. | Patients who died or left the ICU before hour six stayed in the cohort, so their outcome was effectively visible inside the observation window. | 192 retained stays died before hour six (about 6% of positives); 123 left the ICU before hour six. |
| 2 | **Mortality labels matched by patient, not admission.** | A death in a *later* hospital admission marked the index stay as a death. | 302 survivors labelled as deaths; prevalence 20.87% instead of 19.08%. |
| 3 | **"Prior" diagnoses included the current and future admissions.** | The index admission's billing codes, assigned at discharge, and metastatic codes from later admissions became features. | Reproduced on synthetic histories; both features were MAFNet inputs. |
| 4 | **Measurements outside the six-hour window.** | Hour-zero features accepted values from any time before admission (a lactate drawn 72 hours earlier), and lab results counted from collection time even when they were released after the cutoff. | Reproduced on synthetic events. |
| 5 | **Mixed temperature units.** | Fahrenheit and Celsius readings shared one variable, so 98.6 °F read as a fever and inflated SIRS and critical-value counts. | Reproduced on synthetic events. |
| 6 | **Feature selection fit on all rows.** | The XGBoost feature selector saw the test patients' outcomes before the data was split. | Selection logs show all 16,922 rows. |
| 7 | **Timestamps encoded as features.** | MAFNet's aggregate branch one-hot encoded raw admission timestamps. | 50,750 of its 52,506 aggregate inputs were timestamp indicators. |
| 8 | **Three MAFNet training bugs.** | Input decay could not learn (zero gradient at initialization), the next-bin forecast task could see future bins, and masked values stayed visible through their time and count inputs. | All 86 decay parameters in the saved checkpoint were still at their initial value. |

## Impact

| | Before | After |
|---|---:|---:|
| Cohort | 16,922 stays | 16,651 stays |
| In-hospital mortality | 20.87% | 18.18% |
| Best tabular model, test AP | 0.6289 (LightGBM) | 0.4829 (LightGBM, mean of 3 seeds) |
| Best tabular model, test AUROC | 0.8475 | 0.7875 |
| MAFNet temporal + static, test AP | 0.5896 | 0.4857 (mean of 3 seeds) |

The drop reflects all the fixes together and cannot be split between them. The
corrected numbers are the honest starting point. The bedside features added
afterwards raised test AP to 0.64 on the corrected cohort (see
[bedside_benchmark.md](bedside_benchmark.md)).

## Safeguards now in place

- **One prediction time.** Cohort eligibility, feature windows and the temporal
  tensors all use `intime + 6h` from one helper. A stay is eligible only if the
  patient is alive and still in the ICU at that time.
- **Availability, not just collection time.** A lab or charted value counts only
  if it was stored by the cutoff.
- **One frozen split.** A patient-grouped split manifest, verified by hash at
  every stage, is shared by every model. Preprocessing and feature selection are
  fit on training rows only.
- **Validation-only selection.** Each benchmark freezes its model choice in a
  hashed `selection.json` before the test split is scored once.
- **Input validation.** `tools/validate_corrected_inputs.py` stops a run if the
  cohort, features, events and manifest disagree, or if a retired column
  reappears.
- **Regression tests.** Each finding has synthetic tests:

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

## What I took from it

- **Check the data definition before the model.** Seven of the eight defects
  were in data preparation (cohort, labels, features and preprocessing), before
  any model was trained.
- **A high score is a reason to look harder.** The original 0.63 AP looked like
  a success.
- **Write the failing case first.** Every defect was easy to fix once a small
  synthetic example reproduced it, and that example became the test.
