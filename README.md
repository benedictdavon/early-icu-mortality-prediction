# ICU Mortality Prediction

Predicting in-hospital death from the first six hours of an ICU stay, using MIMIC-IV.

This project began as a group assignment for the NYCU Artificial Intelligence
Capstone 2025 course, which supplied the research question and a MIMIC-IV-derived
extract. The implementation and analysis in this repository are my own. After the
course I audited the pipeline for leakage, rebuilt the cohort and kept improving
the models.

> **Research use only.** This retrospective model has not been validated for triage,
> treatment or alarms. MIMIC-IV requires credentialed access, and no patient-level
> data is in this repository. See the [model card](MODEL_CARD.md) for intended use
> and limitations.

## Highlights

- **Leakage audit with a measured cost.** The original cohort let some outcomes
  leak into the six-hour window (for example, deaths before hour six). Fixing
  eligibility, labels and record-availability rules lowered test AP from 0.63 to
  0.48, and every later result is built on the corrected cohort
  ([audit](docs/leakage_audit.md)).
- **Corrected cohort.** 16,651 first ICU stays (3,027 in-hospital deaths), each
  patient in one frozen, hash-verified split. Features use only records available
  by hour six, preprocessing is fit on training rows only, and model selection is
  frozen on validation before the test split is scored.
- **Custom temporal model.** MAFNet is a missingness-aware temporal network with
  GRU-D-style decay, attention and gated fusion of static and aggregate features.
- **Bedside signals.** Structured neurologic exams, RASS, respiratory support and
  extra labs raised test AP from 0.50 to 0.64 (paired 95% CI for the gain 0.12 to
  0.17).
- **Statistics, not single numbers.** The corrected benchmark and the bedside
  model families average three training seeds, and model comparisons report
  1,000-sample paired patient bootstrap intervals.
- **Reproduced exactly.** Rerunning everything from the published code, from raw
  data to the medication experiment, matched every reported number bit for bit
  ([record](docs/reproducibility.md)). A synthetic demo runs the same pipeline
  on a CPU in Docker and in CI.

## Results

All rows below use the corrected cohort and the same 3,331 test patients (606
deaths), except where marked.

| Model | Test AP | Test AUROC |
|---|---:|---:|
| Trajectory hybrid (bedside ensemble + assessment-summary models) | **0.6501** | **0.8631** |
| Bedside ensemble (LightGBM, XGBoost, residual MLP, MAFNet) | 0.6444 | 0.8615 |
| LightGBM on the original measurement channels | 0.4981 | 0.8021 |
| MAFNet-T+S, mean of seeds 1–3 | 0.4857 | 0.7852 |
| LightGBM, corrected benchmark, mean of seeds 1–3 | 0.4829 | 0.7875 |
| *Original course run, LightGBM (16,922-stay cohort before the leakage fixes)* | *0.6289* | *0.8475* |

- The bedside ensemble beats the LightGBM baseline by **+0.146 AP** (95% CI 0.120
  to 0.175) and **+0.059 AUROC** (0.048 to 0.072).
- The trajectory hybrid's gain over the bedside ensemble (+0.0057 AP, −0.0031 to
  0.0154) is not significant.
- Both ensembles are **well calibrated**: Brier 0.0995 and 0.1007 (0.149 for
  predicting the base rate), calibration slopes 1.03 and 1.10, and expected
  calibration error about 0.02. They slightly under-predict overall (16.8%
  mean predicted risk vs 18.2% observed for the hybrid).
- In the corrected benchmark, MAFNet-T+S and LightGBM are a practical tie. Adding
  the six-hour time series to static features raises MAFNet's AP by 0.22 (0.18 to
  0.26). The aggregate branch adds nothing measurable.
- Adding verified medication orders raised **validation** AP from 0.6572 to 0.6640
  (paired 95% CI for the gain 0.0020 to 0.0118). That model has not been scored on
  test patients.

**Evidence status: exploratory.** Every patient in this extract appeared in a test
partition during earlier development, so no fully independent holdout exists. A
fresh patient cohort is needed to confirm these numbers.

### Figures

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/roc_pr_dark.png">
  <img alt="ROC and precision-recall curves on 3,331 test patients for the trajectory hybrid, bedside ensemble, LightGBM baseline and MAFNet-T+S" src="figures/roc_pr_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/calibration_dark.png">
  <img alt="Calibration curves on the test set: observed mortality against mean predicted risk in ten equal-count bins of 333 patients" src="figures/calibration_light.png">
</picture>

The figures are drawn by `tools/make_figures.py` from aggregate outputs only:
curves resampled on a fixed grid and calibration bins of 333 patients each.
Their numbers are in [`figures/figure_data.json`](figures/figure_data.json).

## Approach

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cohort_flow_dark.png">
  <img alt="Cohort selection: 21,347 ICU stays, 17,316 first stays, 16,651 eligible at hour six, split 9,990 / 3,330 / 3,331" src="figures/cohort_flow_light.png">
</picture>

1. **Cohort.** First ICU stay per patient. Patients must be alive and still in the
   ICU at hour six. The label is death during the index hospital admission.
2. **Features.** Vital-sign and lab summaries, hourly trajectories, measurement
   counts and timing, missingness indicators, GCS and RASS, structured exam
   findings, admission context and medication order groups. Lab results count
   only once stored, and temperatures are normalized to Celsius.
3. **Models.** LightGBM, XGBoost, a residual MLP and MAFNet, blended with fixed
   probability weights chosen on validation.
4. **Evaluation.** Average precision (primary) and AUROC on identical patients,
   paired bootstrap intervals, calibration, and thresholds chosen on validation.

## Documentation

| Read this | For |
|---|---|
| [Leakage audit](docs/leakage_audit.md) | The eight defects found in the original pipeline and what fixing them cost |
| [Corrected benchmark](docs/results_summary.md) | MAFNet against LightGBM and the tabular model suite on the corrected cohort |
| [Bedside and trajectory models](docs/bedside_benchmark.md) | The inputs behind the jump to AP 0.64, test results and calibration |
| [Medication experiment](docs/medication_experiment.md) | Medication orders, the admission-reason check and cohort size |
| [MAFNet](docs/mafnet.md) | The custom temporal model: design, bugs fixed and results |
| [Reproducibility record](docs/reproducibility.md) | The exact rerun of every reported number |
| [Evaluation protocol](docs/evaluation_protocol.md) | Splits, selection, metrics and uncertainty |
| [Full report](report/REPORT.md) | Methods and results in one document |

Reference: [data contract](docs/data_contract.md), [leakage checklist](docs/leakage_checklist.md),
[MAFNet branch features](docs/mafnet_branch_features.md), [synthetic demo](docs/demo.md),
[original course pipeline](docs/course_pipeline.md), [references](docs/references.md),
[contributor rules](AGENTS.md).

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

- `requirements-demo.txt` pins the exact versions used by the tests, the demo and
  CI.
- For the full GPU run, install a CUDA build of torch, then use the version
  ranges in `requirements.txt`.
- CatBoost and EBM are optional model-suite backends
  (`pip install -r requirements-optional.txt`). The suite records them as skipped
  when they are missing.

The tests use synthetic fixtures only.

## Synthetic demo

A seeded, synthetic MIMIC-shaped dataset runs the whole pipeline on a CPU, with no
patient data. Its numbers are fabricated and mean nothing. They only show that
the pipeline runs end to end.

```bash
python tools/make_synthetic_mimic.py --out data/demo
python -m pipeline run --profile demo --run-dir results/demo_run
```

With Docker: `docker build -t icu-demo . && docker run --rm -v "$PWD/results:/app/results" icu-demo`.
GitHub Actions runs the test suite and this demo on every push. See
[docs/demo.md](docs/demo.md).

## Reproduce the corrected benchmark

The clinical runs need an authorized MIMIC-IV extract laid out as described in the
[data contract](docs/data_contract.md).

**Corrected benchmark.** One command runs cohort selection, feature extraction,
the split manifest, input validation, the tabular model suite, the XGBoost feature
ablation, and MAFNet and LightGBM over seeds 1–3:

```bash
python -m pipeline run --profile full --run-dir results/<run> --set data_dir=/path/to/icu-data
```

Each stage records the SHA-256 of its inputs and outputs, so a rerun skips
finished stages. Use `--dry-run` to preview the stages, and `--from-stage` or
`--only` to rerun part of the pipeline. The stages and their entry points are
listed at the top of [`pipeline/stages.py`](pipeline/stages.py).

**Bedside, trajectory and medication experiments.** These scripts read the
corrected benchmark outputs. Point all three variables at this checkout and your
data directory:

```powershell
$env:ICU_DATA_DIR = "C:/path/to/course-extract"
$env:ICU_CORRECTED_ROOT = (Get-Location).Path
$env:ICU_TRAJECTORY_ROOT = (Get-Location).Path
```

1. Run the [bedside and trajectory benchmarks](docs/bedside_benchmark.md#reproduce).
2. Run the [medication experiment](docs/medication_experiment.md#reproduce).
3. To score a frozen model on new patients, follow [evaluating on new patients](docs/medication_experiment.md#evaluating-on-new-patients).

**Figures.** After the bedside and trajectory `evaluate` steps, redraw the README
figures from their aggregate outputs:

```bash
python tools/make_figures.py --bedside-metrics results/bedside/test_metrics.json \
  --trajectory-metrics results/trajectory/test_metrics.json \
  --cohort-flow $ICU_DATA_DIR/processed/cohort_flow.json \
  --split-manifest-meta $ICU_DATA_DIR/processed/split_manifest.json --output-dir figures
```

Raw tables, patient-level features, split manifests, predictions and fitted models
stay local. This repository holds only code, synthetic test fixtures and
aggregate results.

## Repository layout

```text
pipeline/          one-command orchestrator: python -m pipeline run --profile {demo,full}
src/
  cohort_selection.py   cohort at the six-hour prediction time
  extract_features.py   baseline and expanded feature extraction
  data/            split manifest, schemas, temporal dataset, branch features
  evaluation/      metrics, bootstrap, selection, calibration, benchmark report
  experiments/     model suite, corrected benchmark, bedside, trajectory and medication runners
  feature_extraction/, features/   feature builders and six-hour event windows
  models/          MAFNet, tabular model suite, residual MLP, XGBoost
  preprocessing/   train-only preprocessing
  training/        MAFNet training and callbacks
configs/           pipeline profiles, feature and model configs
tools/             split manifest, input validation, events, synthetic data, git hooks
docs/              experiment reports and protocols
report/            full methods and results report
tests/             pytest suite on synthetic data
```

The original course pipeline (`src/main.py`, `src/data_preprocessing.py` and its
all-rows preprocessing) is no longer on `main`. It is preserved at git tag
`legacy-pipeline`; see [course_pipeline.md](docs/course_pipeline.md).

## Acknowledgment

Course: Artificial Intelligence Capstone (人工智慧總整與實作) 2025, National Yang
Ming Chiao Tung University. Instructor: 王才沛.

The [report](report/REPORT.md#acknowledgments) credits my teammates on the
original group assignment.

## References

- MIMIC-IV: https://mimic.mit.edu/
- PhysioNet credentialed health data license: https://physionet.org/
- [Methods bibliography](docs/references.md)

## License

The code is released under the [MIT License](LICENSE). The license covers the
code only. MIMIC-IV data is not included, and its access and use are governed
by the PhysioNet credentialed health data license.
