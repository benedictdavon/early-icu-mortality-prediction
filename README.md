# ICU Mortality Prediction

Retrospective machine learning study for early in-hospital mortality prediction
using ICU measurements from the first 6 hours of admission.

This project was built for the NYCU AI in EHR / AI Capstone 2025 course and is
based on a course-provided subset derived from MIMIC-IV.

## Important Disclaimer

This repository is for academic research and portfolio review only. It is not a
clinical decision-support system and should not be used for triage, treatment,
alarm generation, or care decisions. MIMIC-IV data is credentialed health data
and is not redistributed here.

## Project Summary

- Task: binary classification of in-hospital mortality.
- Observation window: first 6 hours after ICU admission.
- Main focus: clinical feature engineering, missing-data handling, class
  imbalance, model comparison, calibration, and threshold tradeoffs.
- All models share one frozen, patient-grouped, stratified split manifest.
  Imputation, scaling, encoding and feature selection are fit on training rows
  only; checkpoints, calibrators, thresholds and model selection use validation
  rows only.

## Repository Layout

```text
.
|-- pipeline/                      # Orchestrator: python -m pipeline run --profile {demo,full}
|-- configs/
|   |-- pipeline/                  # demo.yaml and full.yaml run profiles
|   |-- mafnet.yaml                # MAFNet architecture and training config
|   `-- features_expanded.yaml     # Expanded first-6-hour feature plan
|-- src/
|   |-- cohort_selection.py        # Build the ICU cohort at the 6-hour prediction time
|   |-- feature_extraction.py      # Extract demographics, vitals, labs, labels
|   |-- data_preprocessing.py      # Legacy all-rows preprocessing; not used by the pipeline
|   |-- main.py                    # Train/evaluate single model families
|   |-- data/                      # Schema, split manifest, temporal dataset, branch features
|   |-- evaluation/                # Metrics, bootstrap, selection, benchmark report
|   |-- experiments/               # Model suite, corrected benchmark, final summary
|   |-- feature_extraction/        # Modular feature extraction helpers
|   |-- features/                  # Six-hour event windows and temporal tensors
|   |-- preprocessing/             # Train-only preprocessing helpers
|   |-- training/                  # MAFNet training and neural callbacks
|   `-- models/
|       |-- base/                  # Shared base model and persistence helpers
|       |-- mafnet/                # Missingness-aware temporal fusion network
|       |-- logistic_regression/   # Logistic regression model and interpretation
|       |-- random_forest/         # Random forest and bagging variants
|       `-- xgboost/               # XGBoost model, tuning, and ensemble helpers
|-- tools/
|   |-- build_first6h_events.py    # Long-form first-6-hour events for MAFNet
|   |-- make_split_manifest.py     # Shared patient-grouped split manifest
|   |-- validate_corrected_inputs.py # Hard-stop input checks before training
|   |-- run_xgboost_ablation.py    # Baseline vs expanded feature ablation
|   `-- make_synthetic_mimic.py    # Seeded synthetic data for the demo
|-- docs/
|   |-- results_summary.md         # Aggregate results of the latest full run
|   |-- demo.md                    # Synthetic demo, Docker and CI
|   |-- data_contract.md           # Expected restricted-data layout and columns
|   |-- evaluation_protocol.md     # Split, selection, threshold, and metric protocol
|   |-- experiment_result_schema.md # Aggregate result fields
|   |-- leakage_checklist.md       # Leakage controls for EHR modeling
|   `-- final_deliverables.md      # Final assignment deliverable mapping
|-- report/
|   `-- REPORT.md                  # Course report and detailed methodology
|-- tests/                         # pytest suite (synthetic data only)
|-- figures/                       # Selected non-patient aggregate figures
|-- Dockerfile                     # CPU image that runs the synthetic demo
|-- MODEL_CARD.md                  # Intended use, limits, and safety notes
|-- requirements.txt
|-- requirements-demo.txt          # Pinned CPU versions for the demo and CI
|-- environment.yml
`-- README.md
```

## Data Access

The code expects local MIMIC-IV-derived files. See
[`docs/data_contract.md`](docs/data_contract.md) for the expected directory
layout and processed CSV contract.

By default, the pipeline reads from `data/`. To use another location:

```powershell
$env:ICU_DATA_DIR = "C:\path\to\icu-data"
```

Do not commit raw MIMIC files, processed patient-level CSVs, model artifacts, or
row-level predictions.

## Setup

Python 3.10 or newer with a CUDA build of PyTorch for the full run:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu118  # match your CUDA version
pip install -r requirements.txt
```

The latest full run used Python 3.10, PyTorch 2.7.1 (CUDA 11.8), scikit-learn
1.7.2, LightGBM 4.7.0 and XGBoost 3.2.0. CatBoost (`catboost`) and EBM
(`interpret`) are optional model-suite backends and are not in
`requirements.txt`. For a CPU-only machine, follow
[`requirements-demo.txt`](requirements-demo.txt).

## Pipeline

One command runs the whole benchmark:

```bash
python -m pipeline run --profile full --run-dir results/<run> \
  --set data_dir=/path/to/icu-data
```

The `full` profile ([`configs/pipeline/full.yaml`](configs/pipeline/full.yaml))
requires CUDA, runs the pytest suite once as a preflight, and then runs 11
stages in order, each as a fresh subprocess:

| Stage | Entry point | Output |
| --- | --- | --- |
| `cohort` | `src/cohort_selection.py` | First ICU stays alive and in the ICU at the 6-hour prediction time |
| `features` | `src/feature_extraction.py` | Baseline and expanded first-6-hour feature CSVs (IDs kept) |
| `events` | `tools/build_first6h_events.py` | Long-form first-6-hour events for MAFNet |
| `storetime_report` | `tools/report_storetime_availability.py` | Result-availability report |
| `split_manifest` | `tools/make_split_manifest.py` | One patient-grouped, stratified 60/20/20 split shared by every model |
| `validate_inputs` | `tools/validate_corrected_inputs.py` | Hard stop if cohort, features, events and manifest disagree |
| `train_suite` | `src/experiments/run_model_suite.py` | Tabular model suite |
| `train_xgboost` | `tools/run_xgboost_ablation.py` | Baseline vs expanded feature ablation |
| `train_benchmark` | `src/experiments/run_corrected_benchmark.py` | MAFNet-S, MAFNet-T+S, MAFNet-Full and LightGBM over seeds 1, 2, 3 |
| `evaluate` | `pipeline` | Combined result table and manifest hash checks |
| `report` | `src/experiments/generate_final_summary.py` | `final_summary.md` and the run manifest |

Each stage records the sha256 of its inputs and outputs under
`results/<run>/stage_records/`. A rerun skips stages whose records still match and
reruns a stage, and every stage after it, when an input or parameter changes.
Useful options:

```bash
python -m pipeline run --profile full --run-dir results/<run> --dry-run        # show each stage's decision
python -m pipeline run --profile full --run-dir results/<run> --from-stage train_suite
python -m pipeline run --profile full --run-dir results/<run> --only train     # the three train stages
python -m pipeline run --profile full --run-dir results/<run> --set seeds=[1,2,3,4,5] --set min_seeds=5
```

`scripts/run_overnight_training.sh` and `scripts/run_overnight_training.ps1` are
thin wrappers that turn environment variables (`RUN_NAME`, `REQUIRE_GPU`,
`FEATURE_SELECTION`, `MAX_FEATURES`, `RUN_MAFNET` and others) into `--set`
overrides for the same orchestrator.

### Corrected benchmark

`train_benchmark` fits MAFNet static-only (MAFNet-S), temporal plus static
(MAFNet-T+S) and the full three-branch model (MAFNet-Full), plus a LightGBM
comparator, once per seed. It runs in two phases:

1. Train every model and score validation rows only. Rank by validation average
   precision, then validation AUROC, and freeze the ranking in `selection.json`.
2. Check the sha256 of `selection.json`, then score the test split once and
   write paired bootstrap comparisons (AP, AUROC, Brier; 1,000 resamples).

The report, `results/<run>/corrected_benchmark/benchmark_report.md`, carries
an evidence-status label. It is `exploratory` because every patient in the
cohort has already been seen in a test partition during development.

### Tabular model suite

`train_suite` runs Logistic Regression, Random Forest, ExtraTrees, XGBoost,
LightGBM, CatBoost and EBM through a common interface. Missing optional backends
are recorded as skipped. Feature selection (`none`, `xgboost` or `logistic`) is
fit on training rows only; the full profile uses XGBoost selection with at most
150 features. Thresholds for the `high_sensitivity`, `balanced_f1` and
`high_precision` policies are chosen on validation probabilities and applied
unchanged to the test split. Outputs are aggregate tables only.

### Running a stage by hand

Every stage is an ordinary script, so it can also be run directly, for example:

```bash
python tools/make_split_manifest.py \
  --features-path data/processed/extracted_features_expanded.csv \
  --output-path data/processed/split_manifest.csv \
  --cohort-version <cohort-label> --seed 42
python tools/validate_corrected_inputs.py \
  --cohort data/processed/final_cohort.csv \
  --features data/processed/extracted_features.csv \
  --features data/processed/extracted_features_expanded.csv \
  --events data/processed/first6h_events.csv \
  --manifest data/processed/split_manifest.csv \
  --run-dir results/<run> \
  --report results/<run>/corrected_input_validation.json
python src/experiments/run_corrected_benchmark.py \
  --events-path data/processed/first6h_events.csv \
  --cohort-path data/processed/final_cohort.csv \
  --features-path data/processed/extracted_features_expanded.csv \
  --split-manifest data/processed/split_manifest.csv \
  --config configs/mafnet.yaml \
  --output-dir results/<run>/corrected_benchmark \
  --device cuda --seeds 1,2,3 --min-seeds 3 --n-boot 1000
```

`validate_corrected_inputs.py` reads headers and stay identifiers only. It exits
non-zero and lists every failed check when a cohort still has `duration_hours`, a
features CSV lacks `prior_metastatic_cancer` or still has
`has_metastatic_cancer`, the events lack `storetime`, the manifest hash does not
verify, or the stay sets disagree. A later resume that finds a different
manifest hash stops.

`src/data_preprocessing.py` is a legacy script that fits preprocessing on all
rows before any split. The pipeline does not call it, and its
`preprocessed_*` CSVs are not valid benchmark input.

## Synthetic demo

A seeded synthetic MIMIC-shaped tree runs the whole pipeline on a CPU, with no patient data. Its
numbers are fabricated and mean nothing. See [docs/demo.md](docs/demo.md) for the commands, the
outputs and what the demo does and does not show.

```bash
python tools/make_synthetic_mimic.py --out data/demo
python -m pipeline run --profile demo --run-dir results/demo_run
```

The corrected benchmark report is written to `results/demo_run/corrected_benchmark/benchmark_report.md`.
For Docker: `docker build -t icu-demo . && docker run --rm -v "$PWD/results:/app/results" icu-demo`.

## Evaluation Protocol

Every model reads the same split manifest: a stratified 60/20/20
train/validation/test split grouped by `subject_id`, keyed by `stay_id`, and
verified by sha256 at every stage. Preprocessing is fit on training rows only.
Early stopping, calibration, thresholds and model selection use validation rows
only, and the test split is scored once, after selection is frozen.

Metrics:

- average precision (primary)
- AUC-ROC
- Brier score
- paired bootstrap differences between models (AP, AUROC, Brier)
- calibration summaries
- precision
- recall
- F1 score
- specificity / NPV for threshold analysis

Threshold policies are selected on validation probabilities only and then
applied unchanged to test probabilities:

- high sensitivity
- balanced F1
- high precision

See [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md) and
[`docs/leakage_checklist.md`](docs/leakage_checklist.md). The aggregate result
format is documented in
[`docs/experiment_result_schema.md`](docs/experiment_result_schema.md).
Feature provenance is tracked in
[`docs/feature_dictionary.csv`](docs/feature_dictionary.csv).
The expanded first-6-hour feature plan is documented in
[`configs/features_expanded.yaml`](configs/features_expanded.yaml).

## Reported Results

> **Evidence status: exploratory.** Every patient in this cohort has already been seen in a test partition whose scores were inspected during development. No independent holdout exists, so these results do not confirm a prior finding.

Corrected benchmark run `results/corrected_001` (`2026-11-26`), produced with
`python -m pipeline run --profile full`: 16,651 first ICU stays alive and in
the ICU at the 6-hour prediction time, 18.18% mortality, and one frozen
train / validation / test split (9,990 / 3,330 / 3,331). Models were selected
on validation data only, before any test scoring.

Test results, mean [min, max] across seeds 1, 2 and 3; average precision (AP)
is the primary metric:

| Model | AP | AUROC | Brier |
|---|---|---|---|
| MAFNet-T+S | 0.4857 [0.4738, 0.4951] | 0.7852 [0.7803, 0.7878] | 0.1218 [0.1209, 0.1233] |
| LightGBM | 0.4829 [0.4813, 0.4845] | 0.7875 [0.7869, 0.7886] | 0.1346 [0.1344, 0.1347] |
| MAFNet-Full | 0.4816 [0.4774, 0.4847] | 0.7846 [0.7817, 0.7889] | 0.1227 [0.1222, 0.1229] |
| MAFNet-S | 0.2733 [0.2732, 0.2735] | 0.6480 [0.6479, 0.6481] | 0.1429 [0.1428, 0.1430] |

Adding first-6-hour time series to static features raises AP by 0.22 (paired
bootstrap 95% interval 0.18 to 0.26). The MAFNet aggregate branch adds nothing
measurable, and MAFNet-T+S and LightGBM are a practical tie. The tabular model
suite (XGBoost, random forest, ExtraTrees, LightGBM, logistic regression) falls
in the same AUROC 0.77 to 0.80 band. See
[`docs/results_summary.md`](docs/results_summary.md) for the suite, the feature
ablation and the paired comparisons.

## Methods

Feature groups include:

- demographics
- early vital-sign statistics and trends
- hourly first-6-hour vital/lab bins
- first-vs-last trajectory summaries
- lab summaries
- measurement-process features such as early count and timing
- missingness indicators
- prior diagnosis summaries
- clinically derived features such as shock index, SIRS criteria count, organ
  dysfunction proxies, and focused clinical interactions

Every feature uses data available by the 6-hour prediction time: labs count
only once their result is stored, temperatures are converted to Celsius, and
prior diagnoses come from earlier admissions only. Labels come from the index
admission's in-hospital death flag. The pipeline builds a baseline and an
expanded feature set; in the latest run they performed the same for XGBoost.

Model families in the benchmark:

- logistic regression
- random forest
- ExtraTrees
- XGBoost
- LightGBM
- CatBoost and EBM (optional backends)
- ICU6H-MAFNet, a custom missingness-aware temporal fusion network, in
  static-only, temporal+static and full variants

## Custom MAFNet Architecture

MAFNet consumes 15-minute first-6-hour tensors with values, observation masks,
time-since-last-measurement deltas, and measurement counts. The temporal branch
uses GRU-D-style value and hidden-state decay followed by optional transformer
refinement and temporal attention. Static and aggregate first-window feature
branches are encoded with MLPs, then fused with patient-specific gates before a
binary mortality classifier.

The training runner supports temporal self-supervised pretraining through
masked value reconstruction and next-bin measurement forecasting, followed by
supervised fine-tuning with weighted BCE and small auxiliary losses. Calibration
is fit on validation logits only, using Platt scaling by default with optional
isotonic calibration for ablation.

The benchmark compares three variants over seeds 1, 2 and 3: static-only
(MAFNet-S), temporal plus static (MAFNet-T+S), and temporal plus static plus
aggregate (MAFNet-Full). The aggregate branch excludes raw timestamp columns;
see [`docs/mafnet_branch_features.md`](docs/mafnet_branch_features.md). In the
latest run the temporal branch raised AP by 0.22 over static-only, and the
aggregate branch added nothing measurable. `src/experiments/run_mafnet_ablations.py`
can still run single-seed component ablations (no decay, no transformer, no
auxiliary losses, no gated fusion, no pretraining) outside the pipeline.

## Subgroup Analysis

Subgroup reporting utilities in `src/evaluation/subgroups.py` (not run by the
pipeline) compute aggregate metrics across age group, sex,
major diagnosis group, lactate measured status, missingness level, measurement
intensity quartile, ICU unit type when available, and ventilation status when
available. Reports include subgroup size, mortality rate, AUC-ROC, average
precision, Brier score, calibration slope/intercept, and threshold metrics.
Small subgroups are flagged for cautious interpretation.

## Course And Acknowledgment

Course: Artificial Intelligence Capstone (人工智慧總整與實作) 2025, National Yang Ming Chiao Tung University.
Instructor: 王才沛

This repository reflects my personal implementation and exploration of a course
final project originally conducted as a group assignment.

## References

- MIMIC-IV: https://mimic.mit.edu/
- PhysioNet credentialed health data license: https://physionet.org/
- Full reference list: [`report/REPORT.md`](report/REPORT.md)

## License

Academic use only. Data access and use are governed by the MIMIC-IV / PhysioNet
credentialed health data license.
