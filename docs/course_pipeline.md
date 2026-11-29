# Original course pipeline

This guide covers the June 2026 course pipeline, its evaluation protocol and its
results on the earlier 16,922-patient cohort. Its cohort and outcome rules differ
from the corrected benchmark described in the [README](../README.md).

## Run the pipeline

This pipeline is no longer on `main`. Its code is preserved at git tag
`legacy-pipeline`, and the commands below run from that checkout:

```bash
git checkout legacy-pipeline
```

Set `ICU_DATA_DIR` to a separate working copy of the course extract before running these commands. They write under `processed/`.

```bash
python src/cohort_selection.py
python src/feature_extraction.py
python src/data_preprocessing.py
```

Expanded tabular features are opt-in and write separate processed
artifacts:

```bash
python src/feature_extraction.py --enable-expanded-features
python src/data_preprocessing.py \
  --input-path data/processed/extracted_features_expanded.csv \
  --model-type xgboost \
  --output-path data/processed/preprocessed_xgboost_expanded_features.csv
```

Training examples:

```bash
# Fast smoke-style run if processed data already exists
python src/main.py --model xgboost --no-tune --no-shap

# XGBoost ensemble
python src/main.py --model xgboost_ensemble --ensemble-size 7 --no-tune

# Other model families
python src/main.py --model random_forest --no-tune --no-shap
python src/main.py --model logistic_regression --no-tune --no-shap
python src/main.py --model rf_bagging --no-tune --no-shap
```

Compare XGBoost with and without expanded features:

```bash
python tools/run_xgboost_ablation.py \
  --baseline-data-path data/processed/preprocessed_xgboost_features.csv \
  --expanded-data-path data/processed/preprocessed_xgboost_expanded_features.csv
```

The ablation script uses validation data for early stopping and threshold-policy
selection, then applies selected thresholds unchanged to the held-out test set.
It saves aggregate reports only.

### Tabular model suite

```bash
python src/experiments/run_model_suite.py \
  --data-path data/processed/preprocessed_xgboost_expanded_features.csv \
  --output-dir results/model_suite
```

The suite runs Logistic Regression, Random Forest, ExtraTrees, XGBoost,
LightGBM, CatBoost, and EBM through a common interface when their dependencies
are installed. Missing optional backends are recorded as skipped. Outputs are
aggregate comparison tables and threshold-policy reports only; row-level
predictions are not written.

### MAFNet

First-6-hour temporal model:

```bash
python src/training/train_mafnet.py \
  --events-path data/processed/first6h_events.csv \
  --cohort-path data/processed/final_cohort.csv \
  --features-path data/processed/preprocessed_xgboost_expanded_features.csv \
  --output-dir results/mafnet \
  --evaluate-test
```

Ablations:

```bash
python src/experiments/run_mafnet_ablations.py \
  --events-path data/processed/first6h_events.csv \
  --cohort-path data/processed/final_cohort.csv \
  --features-path data/processed/preprocessed_xgboost_expanded_features.csv \
  --output-dir results/mafnet_ablations
```

The MAFNet runner writes aggregate metrics, calibration reports, training
curves, and local checkpoints. Checkpoints and patient-level predictions are
ignored by git and should not be committed.

### Reports

Final deliverable summary:

```bash
python src/experiments/generate_final_summary.py \
  --model-suite-dir results/model_suite \
  --output-path report/FINAL_SUMMARY.md
```

See the [assignment deliverables](archive/final_deliverables.md) for the inputs and outputs of the course report.

Model, calibration and bootstrap reports for a completed overnight run:

```bash
python src/experiments/generate_final_polish_reports.py \
  --run-dir results/overnight_20260618_111652
```

This writes aggregate-only `final_model_report.md`,
`calibration_report.md`, `bootstrap_ci_report.md`, and
`ensemble_report.md` under the run directory. Bootstrap paired comparisons and
multi-model calibrated ensembles require aligned local row-level prediction
files. The report lists any missing inputs.

### Overnight GPU run

```bash
bash scripts/run_overnight_training.sh
```

The overnight runner executes cohort selection, baseline and expanded feature
extraction, preprocessing, the tabular model suite, XGBoost baseline-vs-expanded
ablation, XGBoost ensemble, MAFNet, and MAFNet ablations. It requires CUDA by
default and writes logs plus aggregate comparison CSVs under
`results/overnight_<timestamp>/`, including `all_training_results.csv` and
`result_csv_index.csv`.

Common overrides:

```bash
RUN_NAME=overnight_gpu_001 \
MAFNET_EVENTS_PATH=data/processed/first6h_events.csv \
MAFNET_COHORT_PATH=data/processed/final_cohort.csv \
bash scripts/run_overnight_training.sh
```

Set `SKIP_PREPROCESS=1` to reuse existing processed CSVs, `RUN_MAFNET=0` or
`RUN_MAFNET_ABLATIONS=0` to skip temporal neural runs, and `REQUIRE_GPU=0` only
for local dry runs. The script runs `pytest` before training by default; set
`RUN_PYTEST=0` only when you intentionally want to skip that preflight check.

Optional processed-feature leakage check:

```bash
python tools/check_leakage.py --data-path data/processed/preprocessed_xgboost_features.csv
```

## Evaluation protocol

The course training code uses stratified train/validation/test splits. Thresholds are
selected on validation data; the held-out test set is used for final reporting.
When patient identifiers are available, the split utilities keep patients from
appearing in more than one split.

Reported metrics include AUC-ROC, average precision (PR-AUC), Brier score,
calibration summaries, precision, recall, F1, and specificity and NPV for
threshold analysis.

Threshold policies are selected on validation probabilities only and then
applied unchanged to test probabilities:

- high sensitivity
- balanced F1
- high precision

See the [evaluation protocol](evaluation_protocol.md) and
[leakage checklist](leakage_checklist.md). The aggregate result format is
documented in the [result schema](experiment_result_schema.md). Feature
provenance is tracked in the [feature dictionary](feature_dictionary.csv), and
the expanded first-6-hour feature plan is in
[`configs/features_expanded.yaml`](../configs/features_expanded.yaml).

## Course results

Run: `results/overnight_20260618_111652` (2026-06-18). The run completed
preprocessing, tabular model comparison, XGBoost feature ablation, legacy XGBoost
ensemble training, full MAFNet training, MAFNet architecture ablations, final
summary generation, and combined aggregate CSV collection.

The primary tabular comparison uses the validation-selected `balanced_f1`
threshold applied unchanged to the held-out test split.

| Model | Test AUC-ROC | Test PR-AUC | Brier | F1 | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.8475 | 0.6289 | 0.1246 | 0.5755 | 0.6346 | 0.5264 |
| XGBoost | 0.8473 | 0.6271 | 0.1503 | 0.5808 | 0.7054 | 0.4936 |
| CatBoost | 0.8454 | 0.6223 | 0.1466 | 0.5742 | 0.7181 | 0.4783 |
| EBM | 0.8361 | 0.6104 | 0.1195 | 0.5740 | 0.6728 | 0.5005 |
| ExtraTrees | 0.8356 | 0.6014 | 0.1258 | 0.5713 | 0.6530 | 0.5077 |
| Random forest | 0.8286 | 0.5819 | 0.1267 | 0.5582 | 0.6898 | 0.4687 |
| Logistic regression | 0.8188 | 0.5629 | 0.1727 | 0.5431 | 0.6473 | 0.4678 |

The [June results summary](results_summary.md) records the remaining comparisons.

## Subgroup analysis

Subgroup reporting utilities compute aggregate metrics across age group, sex,
major diagnosis group, lactate measured status, missingness level, measurement
intensity quartile, ICU unit type when available, and ventilation status when
available. Reports include subgroup size, mortality rate, AUC-ROC, average
precision, Brier score, calibration slope/intercept, and threshold metrics.
Small subgroups are flagged for cautious interpretation.
