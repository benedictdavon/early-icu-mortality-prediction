# ICU Mortality Prediction

Predicting in-hospital death from the first six hours of an ICU stay, using
MIMIC-IV.

This started as a group assignment for the NYCU Artificial Intelligence Capstone
2025, which provided the research question and a MIMIC-IV extract. The code and
analysis here are my own. After the course I audited the original pipeline for
leakage, rebuilt the cohort and kept working on the models.

> Research use only. The models have not been validated for triage, treatment or
> alarms. MIMIC-IV requires credentialed access, and this repository contains no
> patient-level data. See the [model card](MODEL_CARD.md) for intended use and
> limitations.

## Summary

- An audit of the original pipeline found eight defects, including deaths before
  hour six left in the cohort and test labels seen during feature selection.
  Fixing them dropped test average precision (AP) from 0.63 to 0.48. All later
  results use the corrected cohort ([audit](docs/leakage_audit.md)).
- The corrected cohort has 16,651 first ICU stays and 3,027 in-hospital deaths,
  with one patient-grouped split shared by every model. Features only use records
  available by hour six, preprocessing is fit on training data, and models are
  selected on validation data before the test set is scored.
- Adding structured bedside assessments (neurologic exams, sedation score,
  respiratory support, extra labs) raised test AP from 0.50 to 0.64. The 95%
  confidence interval for the gain is 0.12 to 0.17.
- MAFNet, a custom temporal network for sparse, irregular ICU data, matches
  LightGBM on the same inputs and contributes to the final ensemble.
- Models that depend on a random seed are trained with three seeds, and
  comparisons between models use paired bootstrap intervals on the same patients.
- I reran the whole study from the published code, starting from the raw data,
  and every reported number matched ([record](docs/reproducibility.md)). A synthetic demo runs the same pipeline on
  a CPU in Docker and in CI.

## Results

Test set of the corrected cohort: 3,331 patients, 606 deaths.

| Model | Test AP | Test AUROC |
|---|---:|---:|
| Trajectory hybrid (bedside ensemble + assessment-summary models) | **0.6501** | **0.8631** |
| Bedside ensemble (LightGBM, XGBoost, residual MLP, MAFNet) | 0.6444 | 0.8615 |
| LightGBM on the original measurement channels | 0.4981 | 0.8021 |
| MAFNet-T+S, mean of seeds 1–3 | 0.4857 | 0.7852 |
| LightGBM, corrected benchmark, mean of seeds 1–3 | 0.4829 | 0.7875 |
| *Original course run, LightGBM (16,922-stay cohort before the fixes)* | *0.6289* | *0.8475* |

- The bedside ensemble improves on the LightGBM baseline by 0.146 AP (95% CI
  0.120 to 0.175) and 0.059 AUROC (0.048 to 0.072).
- The trajectory hybrid's gain over the bedside ensemble, 0.0057 AP (−0.0031 to
  0.0154), is not significant.
- Both ensembles are well calibrated. Their Brier scores are 0.0995 and 0.1007,
  against 0.149 for predicting the base rate, with calibration slopes of 1.03 and
  1.10. They slightly under-predict overall: 16.8% mean predicted risk against
  18.2% observed for the hybrid.
- Discrimination holds across age groups, sexes and first ICU units (test AUROC
  0.81 to 0.89). A single alert threshold catches 90% of deaths in patients 80
  and over but 67% under 50 and 46% in the CVICU, because baseline risk differs
  between groups ([subgroup analysis](docs/subgroup_analysis.md)).
- On the original six-hour features, MAFNet-T+S and LightGBM perform about the
  same. The time series adds 0.22 AP over static features alone (0.18 to 0.26).
- Verified medication orders raised validation AP from 0.6572 to 0.6640 (95% CI
  for the gain 0.0020 to 0.0118). This model has not been scored on the test set.

These results are exploratory. Every patient in this extract appeared in a test
split during earlier development, so there is no fully independent holdout. New
patients are needed to confirm the numbers.

### Figures

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/roc_pr_dark.png">
  <img alt="ROC and precision-recall curves on 3,331 test patients for the trajectory hybrid, bedside ensemble, LightGBM baseline and MAFNet-T+S" src="figures/roc_pr_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/calibration_dark.png">
  <img alt="Calibration curves on the test set: observed mortality against mean predicted risk in ten equal-count bins of 333 patients" src="figures/calibration_light.png">
</picture>

`tools/make_figures.py` draws these from aggregate outputs only: curves sampled on
a fixed grid and calibration bins of 333 patients each. The plotted numbers are
in [`figures/figure_data.json`](figures/figure_data.json).

## Approach

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cohort_flow_dark.png">
  <img alt="Cohort selection: 21,347 ICU stays, 17,316 first stays, 16,651 eligible at hour six, split 9,990 / 3,330 / 3,331" src="figures/cohort_flow_light.png">
</picture>

1. Cohort: the first ICU stay of each patient, if the patient is alive and
   still in the ICU at hour six. The label is death during the same hospital
   admission.
2. Features: vital-sign and lab summaries, hourly trajectories, measurement
   counts and timing, missingness indicators, GCS and RASS, structured exam
   findings, admission context and medication orders. A lab result counts only
   after it was stored, and temperatures are converted to Celsius.
3. Models: LightGBM, XGBoost, a residual MLP and MAFNet, combined with fixed
   weights chosen on validation data.
4. Evaluation: average precision as the main metric, plus AUROC and
   calibration, with paired bootstrap intervals on the same patients.

## Documentation

| Document | Contents |
|---|---|
| [Leakage audit](docs/leakage_audit.md) | The eight defects in the original pipeline and what fixing them changed |
| [Corrected benchmark](docs/results_summary.md) | MAFNet, LightGBM and the tabular model suite on the corrected cohort |
| [Bedside and trajectory models](docs/bedside_benchmark.md) | The inputs behind the jump to AP 0.64, test results and calibration |
| [Subgroup analysis](docs/subgroup_analysis.md) | Performance and calibration by age group, sex and first ICU unit |
| [Medication experiment](docs/medication_experiment.md) | Medication orders, the admission-reason check and cohort size |
| [MAFNet](docs/mafnet.md) | Design of the custom temporal model, bugs fixed and results |
| [Reproducibility record](docs/reproducibility.md) | The full rerun and what was compared |
| [Evaluation protocol](docs/evaluation_protocol.md) | Splits, model selection, metrics and uncertainty |
| [Full report](report/REPORT.md) | Methods and results in one document |

Reference: [data contract](docs/data_contract.md), [leakage checklist](docs/leakage_checklist.md),
[MAFNet branch features](docs/mafnet_branch_features.md), [synthetic demo](docs/demo.md),
[original course pipeline](docs/course_pipeline.md), [references](docs/references.md).

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# CPU only: install the CPU build of torch first so pip does not pull CUDA wheels.
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple torch==2.15.0+cpu
python -m pip install -r requirements-demo.txt
python -m pytest -q
```

- `requirements-demo.txt` pins the versions used by the tests, the demo and CI.
- For a GPU run, install a CUDA build of torch and then `requirements.txt`.
- CatBoost and EBM are optional (`pip install -r requirements-optional.txt`). The
  model suite skips them when they are not installed.

The tests only use synthetic data.

## Synthetic demo

The demo generates a small synthetic dataset in the MIMIC-IV layout and runs the
whole pipeline on a CPU. Its scores are meaningless; it only shows that the
pipeline runs end to end.

```bash
python tools/make_synthetic_mimic.py --out data/demo
python -m pipeline run --profile demo --run-dir results/demo_run
```

With Docker: `docker build -t icu-demo . && docker run --rm -v "$PWD/results:/app/results" icu-demo`.
GitHub Actions runs the tests and this demo on every push. See
[docs/demo.md](docs/demo.md).

## Reproducing the results

The real runs need an authorized MIMIC-IV extract in the layout described in the
[data contract](docs/data_contract.md).

**Corrected benchmark.** One command runs cohort selection, feature extraction,
the split, input validation, the tabular model suite, the XGBoost feature
comparison, and MAFNet and LightGBM over three seeds:

```bash
python -m pipeline run --profile full --run-dir results/<run> --set data_dir=/path/to/icu-data
```

Each stage records hashes of its inputs and outputs, so rerunning skips stages
that are already done. `--dry-run` shows what would run, and `--from-stage` or
`--only` rerun part of the pipeline. The stages are listed at the top of
[`pipeline/stages.py`](pipeline/stages.py).

**Bedside, trajectory and medication experiments.** These read the corrected
benchmark's outputs. Set the data directory and point both code roots at this
checkout:

```powershell
$env:ICU_DATA_DIR = "C:/path/to/course-extract"
$env:ICU_CORRECTED_ROOT = (Get-Location).Path
$env:ICU_TRAJECTORY_ROOT = (Get-Location).Path
```

1. Run the [bedside and trajectory benchmarks](docs/bedside_benchmark.md#reproduce).
2. Run the [medication experiment](docs/medication_experiment.md#reproduce).
3. To score a frozen model on new patients, see
   [evaluating on new patients](docs/medication_experiment.md#evaluating-on-new-patients).

**Figures.** After the bedside and trajectory `evaluate` steps:

```bash
python tools/make_figures.py --bedside-metrics results/bedside/test_metrics.json \
  --trajectory-metrics results/trajectory/test_metrics.json \
  --cohort-flow $ICU_DATA_DIR/processed/cohort_flow.json \
  --split-manifest-meta $ICU_DATA_DIR/processed/split_manifest.json --output-dir figures
```

Raw tables, patient-level features, split files, predictions and fitted models
stay on the local machine. This repository only holds code, synthetic test data
and aggregate results.

## Repository layout

```text
pipeline/          one-command orchestrator: python -m pipeline run --profile {demo,full}
src/
  cohort_selection.py   cohort at the six-hour prediction time
  extract_features.py   baseline and expanded feature extraction
  data/            split manifest, schemas, temporal dataset, branch features
  evaluation/      metrics, bootstrap, selection, calibration, curves
  experiments/     model suite, corrected benchmark, bedside, trajectory and medication runners
  feature_extraction/, features/   feature builders and six-hour event windows
  models/          MAFNet, tabular models, residual MLP, XGBoost
  preprocessing/   preprocessing fit on training data
  training/        MAFNet training
configs/           pipeline profiles, feature and model configs
tools/             split manifest, input validation, events, synthetic data, figures, git hooks
docs/              experiment reports and protocols
report/            full report
tests/             pytest suite on synthetic data
```

The original course pipeline (`src/main.py` and `src/data_preprocessing.py`) is
no longer on `main`. It is kept at the git tag `legacy-pipeline`; see
[course_pipeline.md](docs/course_pipeline.md).

## Acknowledgments

Artificial Intelligence Capstone (人工智慧總整與實作) 2025, National Yang Ming
Chiao Tung University. Instructor: 王才沛. The [report](report/REPORT.md#acknowledgments)
credits my teammates on the original assignment.

## References

- MIMIC-IV: https://mimic.mit.edu/
- PhysioNet credentialed health data license: https://physionet.org/
- [Methods bibliography](docs/references.md)

## License

The code is released under the [MIT License](LICENSE). MIMIC-IV data is not
included, and its use is governed by the PhysioNet credentialed health data
license.
