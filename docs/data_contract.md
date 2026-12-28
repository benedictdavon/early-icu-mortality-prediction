# Data contract

The code needs local, authorized access to the MIMIC-IV extract provided by the
course. Raw data and patient-level processed data are never committed.

## Raw input layout

By default, scripts read from `data/`. A local path can be supplied through
`ICU_DATA_DIR` or by editing an uncommitted `configs/paths.yaml`.

Expected raw tables depend on the stage being run:

| Stage | Expected sources |
|---|---|
| Cohort selection | ICU stays, admissions, patients |
| Feature extraction | ICU chartevents, outputevents, hospital labevents, diagnoses |
| Labels | Hospital admission outcome fields for in-hospital mortality |

The course data has recoded identifiers and shifted dates. `subject_id`, `hadm_id`
and `stay_id` are only used as identifiers, never as model features.

## Inputs for the medication and cohort experiment

The [experiment runner](../src/experiments/run_cohort_admission_reason.py) reads
these local files in addition to the processed pipeline outputs.

| Input | Purpose |
|---|---|
| `processed/final_cohort.csv` and `processed/split_manifest.csv` with its JSON metadata | Match patients to their first ICU stay and their split |
| `processed_pre_repair/final_cohort.csv` | Identify patients already used in the earlier cohort |
| `icu/_chartevents.csv` and `icu/_d_items.csv` | Link structured assessments to an ICU stay and check observation and storage times |
| `hosp/_pharmacy.csv` | Join orders on `subject_id` and `hadm_id`. Require `entertime` and `verifiedtime` within the ICU window, with entry at or before verification |
| `processed/first6h_events.csv`, extracted feature matrices and fitted model files | Replay the saved models' predictions on the same stays |

The pharmacy count uses distinct `poe_id` values per stay, or `pharmacy_id` when an
entry has no provider order ID. The nine indicators match prespecified medication
names, and medications outside those groups still count. A new extract needs
identifiers that are consistent with this one before the runner can find and
reserve new patients.

## Processed feature contract

Processed feature CSVs must contain:

| Column | Required | Notes |
|---|---:|---|
| `mortality` | yes | Binary target from the index admission's in-hospital death flag, values `0` or `1` |
| `stay_id` | yes | Key for the split manifest and every join |
| `subject_id` | yes | Used only for patient-grouped split separation |
| `hadm_id` | yes | Index admission identifier |
| Feature columns | yes | Numeric or categorical columns derived from data available by the 6-hour prediction time |

Outcome proxies, identifiers, and post-window columns are removed by
`data.schema.build_feature_matrix` before model fitting.
`tools/validate_corrected_inputs.py` checks the cohort, feature, event and
manifest files against each other before any model trains.

## Data safety

MIMIC-IV is credentialed data, and its data use agreement forbids sharing it in
any form, including small excerpts. This repository is public, so it only holds
code, synthetic test data and aggregate results:

- Raw tables, extracted or preprocessed features, event files, split manifests,
  row-level predictions and model files stay local (`data/` and `results/` are
  ignored by git).
- Notebooks are committed without outputs.
- Published tables and figures never report a count of 1–9 patients, or enough
  other numbers to work one out by subtraction.

[`tools/check_patient_data.py`](../tools/check_patient_data.py) enforces the first
two rules. It refuses data, model and spreadsheet files, unlisted CSVs and
images, and notebooks with saved outputs. It also reads file contents, commit
messages and tag messages for patient identifiers, timestamps and rows of data.
CI runs it on the full history, but by then the commit is already public, so
install the pre-push hook once per clone:

```bash
cp tools/git-hooks/pre-push "$(git rev-parse --git-common-dir)/hooks/pre-push"
```

The check cannot see inside images or recognise every table of clinical values,
so a clean result does not replace reading what you publish.

## Pipeline outputs

| Artifact | Producer |
|---|---|
| `data/processed/final_cohort.csv`, `cohort_flow.json` | `src/cohort_selection.py` |
| `data/processed/extracted_features.csv` | `src/extract_features.py --disable-expanded-features` |
| `data/processed/extracted_features_expanded.csv` | `src/extract_features.py --enable-expanded-features` |
| `data/processed/first6h_events.csv` | `tools/build_first6h_events.py` |
| `data/processed/split_manifest.csv` | `tools/make_split_manifest.py` |
| `results/<run>/model_suite/` | `src/experiments/run_model_suite.py` |
| `results/<run>/xgboost_expanded_ablation/` | `tools/run_xgboost_ablation.py` |
| `results/<run>/corrected_benchmark/` | `src/experiments/run_corrected_benchmark.py` |
| `results/<run>/final_summary.md` | `src/experiments/generate_final_summary.py` |

`python -m pipeline run --profile full` produces all of them in order.

All patient-level CSVs, model files and row-level predictions stay local.
