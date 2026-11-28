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

## Inputs for the corrected benchmark

The [experiment runner](../src/experiments/run_cohort_admission_reason.py) uses the corrected checkout for cohort construction and outcome labels. Its inputs include the following local files.

| Input | Purpose |
|---|---|
| `processed/final_cohort.csv` and `processed/split_manifest.csv` with its JSON metadata | Match patients to their first ICU stay and frozen partition |
| `processed_pre_repair/final_cohort.csv` | Identify patients already used in the earlier cohort |
| `icu/_chartevents.csv` and `icu/_d_items.csv` | Link structured assessments to an ICU stay and check observation and storage times |
| `hosp/_pharmacy.csv` | Join orders on `subject_id` and `hadm_id`. Require `entertime` and `verifiedtime` within the ICU window, with entry at or before verification |
| `processed/first6h_events.csv`, extracted feature matrices and fitted model files | Reconstruct the archived predictions on the same stays |

The pharmacy count uses distinct `poe_id` values per stay, falling back to `pharmacy_id` for entries without a provider order ID. The nine indicators match prespecified medication names. Unmapped names still contribute to the count. Additional extracts need consistent patient, admission and stay identifiers before the runner can reserve previously unseen patients.

## Original course feature files

Processed feature CSVs must contain:

| Column | Required | Notes |
|---|---:|---|
| `mortality` | yes | Binary target, values `0` or `1` |
| `subject_id` | preferred | Used only for patient-level split separation |
| Feature columns | yes | Numeric or categorical columns derived from allowed first-6h sources |

Outcome proxies, identifiers, and post-window columns are removed by
`data.schema.build_feature_matrix` before model fitting.

## Standard Artifacts

| Artifact | Producer |
|---|---|
| `data/processed/extracted_features.csv` | `src/feature_extraction.py` |
| `data/processed/preprocessed_<model>_features.csv` | `src/data_preprocessing.py` |
| `results/model_suite/` | `src/experiments/run_model_suite.py` |
| `report/FINAL_SUMMARY.md` | `src/experiments/generate_final_summary.py` |

Keep all patient-level CSVs, model artifacts, and row-level predictions local.
