# Data Contract

This project expects authorized local access to the course-provided MIMIC-IV
subset. Raw data and patient-level processed data must not be committed.

## Raw Input Layout

By default, scripts read from `data/`. A local path can be supplied through
`ICU_DATA_DIR` or by editing an uncommitted `configs/paths.yaml`.

Expected raw tables depend on the stage being run:

| Stage | Expected sources |
|---|---|
| Cohort selection | ICU stays, admissions, patients |
| Feature extraction | ICU chartevents, outputevents, hospital labevents, diagnoses |
| Labels | Hospital admission outcome fields for in-hospital mortality |

The course data has recoded identifiers and edited dates. The code treats
`subject_id`, `hadm_id`, and `stay_id` as identifiers, not model features.

## Processed Feature Contract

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

## Standard Artifacts

| Artifact | Producer |
|---|---|
| `data/processed/final_cohort.csv` | `src/cohort_selection.py` |
| `data/processed/extracted_features.csv` | `src/feature_extraction.py --disable-expanded-features` |
| `data/processed/extracted_features_expanded.csv` | `src/feature_extraction.py --enable-expanded-features` |
| `data/processed/first6h_events.csv` | `tools/build_first6h_events.py` |
| `data/processed/split_manifest.csv` | `tools/make_split_manifest.py` |
| `results/<run>/model_suite/` | `src/experiments/run_model_suite.py` |
| `results/<run>/xgboost_expanded_ablation/` | `tools/run_xgboost_ablation.py` |
| `results/<run>/corrected_benchmark/` | `src/experiments/run_corrected_benchmark.py` |
| `results/<run>/final_summary.md` | `src/experiments/generate_final_summary.py` |

`python -m pipeline run --profile full` produces all of them in order.

Keep all patient-level CSVs, model artifacts, and row-level predictions local.
