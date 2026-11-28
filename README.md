# ICU Mortality Prediction

Predicting in-hospital death from the first six hours of an ICU stay, using MIMIC-IV.

This project began as a group assignment for the NYCU Artificial Intelligence
Capstone 2025 course, which supplied the research question and a MIMIC-IV-derived
extract. The implementation and analysis in this repository are my own. After the
course I audited the pipeline for leakage, rebuilt the cohort and kept improving
the models.

> **Research use only.** This retrospective model has not been validated for triage,
> treatment or alarms. MIMIC-IV requires credentialed access. See the
> [model card](MODEL_CARD.md) for intended use and limitations.

## Highlights

- **Leakage-audited cohort.** 16,651 first ICU stays (3,027 in-hospital deaths),
  each patient in one frozen split. Features use only measurements recorded in
  the first six hours of the ICU stay.
- **Hybrid ensemble.** LightGBM, XGBoost and a residual MLP are blended with
  MAFNet, a custom missingness-aware temporal network built on GRU-D-style decay,
  attention and gated fusion of static and aggregate features.
- **Measured feature additions.** Structured bedside exams, respiratory support
  and verified medication orders were each tested with paired bootstrap
  confidence intervals.
- **Reproducible results.** A checkpoint-only replay reproduced the archived
  ensemble's AP and AUROC exactly.

## Results

| Model | Evaluation patients | Average precision | AUROC |
|---|---|---:|---:|
| Archived hybrid | Validation (3,330) | 0.6572 | 0.8617 |
| Hybrid with verified medication orders | Same validation patients | **0.6640** | **0.8636** |
| Archived hybrid | Previously examined test set (3,331) | 0.6501 | 0.8631 |

Medication orders added **0.0068 AP** (paired 95% CI 0.0020 to 0.0118) and
**0.0019 AUROC** (−0.0001 to 0.0038). Validation also set neural early stopping,
and every eligible patient in this extract had already appeared in an earlier
cohort, so the medication model still needs evaluation on new patients.

For comparison, the best model from the original course run reached 0.6289 AP and
0.8475 AUROC on an earlier 16,922-patient cohort with different eligibility
rules.

## Approach

1. **Cohort.** First ICU stay per patient; patients must be alive and still in
   the ICU at hour six. The label is death during the index hospital admission.
2. **Features.** Vital-sign and lab summaries, hourly trajectories, measurement
   counts and timing, missingness indicators, GCS and RASS, structured exam
   findings, admission context and medication order groups.
3. **Models.** LightGBM, XGBoost and a residual MLP, each averaged over three
   seeds, blended with a MAFNet checkpoint using fixed probability weights.
4. **Evaluation.** Average precision and AUROC on identical patients, paired
   bootstrap intervals, calibration and validation-selected thresholds.

## Documentation

| Topic | Guide |
|---|---|
| Medication results, cohort audit and reproduction | [cohort_admission_reason.md](docs/cohort_admission_reason.md) |
| Bedside features, model comparisons and ablations | [bedside_benchmark.md](docs/bedside_benchmark.md) |
| MAFNet architecture | [icu6h_mafnet_architecture.md](docs/icu6h_mafnet_architecture.md) |
| Original course pipeline, commands and results | [course_pipeline.md](docs/course_pipeline.md) |
| Data layout and leakage controls | [data_contract.md](docs/data_contract.md), [leakage_checklist.md](docs/leakage_checklist.md) |
| Original course report | [REPORT.md](report/REPORT.md) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install lightgbm torch pyarrow pytest
python -m pytest -q
```

The tests run on synthetic fixtures. A Windows/GPU Conda environment from the
original experiments is in [`environment.yml`](environment.yml).

## Reproduce the corrected benchmark

The clinical runs need an authorized MIMIC-IV extract (see the
[data contract](docs/data_contract.md)), the corrected preprocessing checkout and
the saved benchmark models. Package versions and the recorded CUDA configuration
are in the [experiment report](docs/cohort_admission_reason.md#reproduce-the-experiments).

```powershell
$env:ICU_DATA_DIR = "C:/path/to/course-extract"
$env:ICU_CORRECTED_ROOT = "C:/path/to/corrected-benchmark"
$env:ICU_TRAJECTORY_ROOT = (Get-Location).Path
```

1. Prepare the [bedside and trajectory benchmarks](docs/bedside_benchmark.md#reproduce-the-run), or use the saved artifacts from those runs.
2. Follow the [cohort and medication commands](docs/cohort_admission_reason.md#reproduce-the-experiments) to verify the archived predictions, run the three training folds and compare the hybrid models.
3. For an additional patient extract, follow the [reservation and evaluation procedure](docs/cohort_admission_reason.md#run-with-additional-authorized-data) before choosing a challenger.

Keep raw tables, patient-level features, split manifests, predictions and fitted
models local. This repository contains only code, synthetic test fixtures and
aggregate results.

## Repository layout

```text
src/
  cohort_selection.py, feature_extraction.py, data_preprocessing.py, main.py
  data/            patient split manifests and schemas
  evaluation/      metrics, plots and threshold selection
  experiments/     model-suite and report entry points
  models/          MAFNet, tabular models, XGBoost, random forest, logistic regression
  training/        MAFNet training and callbacks
configs/           feature and training configurations
docs/              experiment reports and protocols
report/            original course report
scripts/, tools/   overnight runners and leakage checks
tests/             regression tests with synthetic fixtures
```

## Acknowledgment

Course: Artificial Intelligence Capstone (人工智慧總整與實作) 2025, National Yang
Ming Chiao Tung University. Instructor: 王才沛.

The [course report](report/REPORT.md#team-acknowledgment) credits my teammates
for the original group assignment.

## References

- MIMIC-IV: https://mimic.mit.edu/
- PhysioNet credentialed health data license: https://physionet.org/
- [Methods bibliography](docs/references.md)

## License

Academic use only. Data access and use are governed by the MIMIC-IV / PhysioNet
credentialed health data license.
