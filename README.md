# Early ICU mortality prediction

[![ci](https://github.com/benedictdavon/early-icu-mortality-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/benedictdavon/early-icu-mortality-prediction/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](requirements-demo.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Six hours after a patient enters intensive care, how likely are they to die
before leaving the hospital? This project predicts that from MIMIC-IV records
available by hour six.

It began as a course project with a plausible score. I audited it, found eight
silent defects, rebuilt the benchmark, and then used a rule fixed in advance to
choose a model for external testing.

- **Audit.** Fixing the eight defects lowered LightGBM's test average precision (AP)
  from 0.629 to 0.483. Each fix has a regression test.
- **Improvement.** An ensemble with richer bedside inputs beat a LightGBM baseline by
  0.146 test AP (95% CI 0.119 to 0.175).
- **Decision.** XGBoost was chosen over my custom neural network, which missed the
  bar I had set before fitting.
- **Engineering.** One command runs the pipeline. CI runs the test suite and a full
  synthetic demo on every push.

> Research use only. This is not a clinical tool, and the repository contains no
> patient-level data. See the [model card](MODEL_CARD.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/roc_pr_dark.png">
  <img alt="ROC and precision-recall curves on 3,331 test patients for the trajectory hybrid, bedside ensemble, LightGBM baseline and MAFNet-T+S" src="figures/roc_pr_light.png">
</picture>

## The audit

None of the [eight defects](docs/reports/leakage_audit.md) raised an error. Two
examples:

| Defect | Fix | Regression test |
|---|---|---|
| **The feature selector saw test labels.** It was fit on all 16,922 rows before the split. | Selection, imputation, scaling and clipping are fit on training rows only ([code](src/preprocessing/train_only.py)). | [Flipping every validation and test label](tests/test_train_only_preprocessing.py#L88) must leave the selected features unchanged. |
| **The cohort kept patients who had already died.** 192 stays ended in death before hour six, when the model would run. | A stay is eligible only if the patient is alive and in the ICU at hour six ([code](src/cohort_selection.py#L109)). | [A death at hour four](tests/test_cohort_eligibility.py#L64) must be excluded. |

| | Course pipeline | Corrected benchmark |
|---|---:|---:|
| ICU stays | 16,922 | 16,651 |
| In-hospital mortality | 20.87% | 18.18% |
| LightGBM test AP | 0.6289 | 0.4829 (mean of 3 seeds) |

The cohort, labels and features all changed, so the drop cannot be pinned on any
one defect.

## What improved the model

Better inputs helped far more than a different model did. With LightGBM held fixed,
adding bedside assessments, admission context, labs and infusions raised validation AP
from 0.526 to 0.643. Complete systems on the test split (3,331 patients, 606 deaths):

| Model | AP | AUROC |
|---|---:|---:|
| Trajectory hybrid: bedside ensemble + models on finer assessments | **0.650** | **0.863** |
| Bedside ensemble: LightGBM, XGBoost, residual MLP, MAFNet | 0.644 | 0.861 |
| LightGBM on the original six-hour channels | 0.498 | 0.802 |

This baseline is a three-seed ensemble on a different feature set, so its 0.498 differs
from the 0.483 above.

- Neurologic assessments mattered most. Shuffling them lowered validation AP by
  0.249 ([ablation](docs/reports/bedside_benchmark.md#which-inputs-helped-validation)).
- The hybrid's extra 0.006 AP is within noise (95% CI −0.003 to 0.015).
- The hybrid's predicted risks are well calibrated: slope 1.03 and expected calibration
  error 0.019. They run slightly low overall, at 16.8% predicted against 18.2% observed
  ([calibration](docs/reports/bedside_benchmark.md#calibration)).
- AUROC is 0.81 to 0.89 across age groups, sexes and ICU units. One alert threshold
  still catches 90% of deaths at age 80 and over but only 67% under 50
  ([subgroups](docs/reports/subgroup_analysis.md)).

**These test scores are exploratory.** Each model was frozen before scoring, but
these patients had already appeared in test splits during earlier development.
Confirming the result needs new patients.

## Choosing a model for external testing

The next test is eICU, a multicenter database. Many bedside inputs cannot be
rebuilt there, so I froze a smaller set of shared inputs and compared three model
families on the same observations and patient folds.

| Model | Out-of-fold AP (95% CI), 9,990 patients |
|---|---:|
| **XGBoost (chosen)** | 0.560 (0.536 to 0.584) |
| MAFNet, my missingness-aware temporal network | 0.560 (0.534 to 0.584) |
| Logistic regression | 0.519 (0.494 to 0.545) |

MAFNet had to beat XGBoost by at least 0.01 AP, with an interval above zero. The
difference was −0.0004 (95% CI −0.014 to 0.014), and MAFNet was slower: 55 ms
against 33 ms per patient on one CPU thread. The interval is too wide to call the
two equivalent, but MAFNet had not earned its complexity
([benchmark](docs/reports/shared_input_benchmark.md)).

These scores are not comparable with the previous section, which uses different
inputs and patients.

**External performance has not been measured.** The runner is frozen and has been
rehearsed on the open eICU demo without reading outcomes. Scoring needs
credentialed access to the full eICU release and verified exclusion of the demo
patients ([status](docs/reports/external_validation_status.md)).

## Run the demo

The demo runs the full pipeline on generated data. It needs no clinical data and
takes about a minute on a laptop CPU after setup. Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# CPU build of torch first, so pip does not pull CUDA wheels
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple torch==2.15.0+cpu
python -m pip install -r requirements-demo.txt

python -m pytest -q
python tools/make_synthetic_mimic.py --out data/demo
python -m pipeline run --profile demo --run-dir results/demo_run
```

Or with Docker:

```bash
docker build -t icu-demo .
docker run --rm -v "$PWD/results:/app/results" icu-demo
```

See a [sample report](docs/guides/sample_demo_report.md) from CI, the
[demo guide](docs/guides/demo.md), or how to
[run on MIMIC-IV](docs/guides/credentialed_data.md) with credentialed access.

## Repository layout

```text
pipeline/    one-command orchestrator: python -m pipeline run --profile {demo,full}
src/         cohort, features, preprocessing, models, evaluation, external validation
configs/     pipeline profiles, model settings, frozen shared-input specs
tools/       synthetic data, input validation, benchmark CLIs, figures, git hooks
tests/       pytest suite, synthetic data only
docs/        reports, methods, guides and frozen protocols
report/      full written report and aggregate subgroup results
```

## Documentation

| Document | Contents |
|---|---|
| [Full report](report/REPORT.md) | Methods and results of the MIMIC-IV work |
| [Leakage audit](docs/reports/leakage_audit.md) | The eight defects and their tests |
| [Evaluation protocol](docs/methods/evaluation_protocol.md) | Splits, selection, metrics and uncertainty |
| [MAFNet](docs/methods/mafnet.md) | Architecture, training and results of the custom network |
| [Reproducibility record](docs/reports/reproducibility.md) | A full rerun from raw data and which results it covers |
| [All documentation](docs/README.md) | Everything else |

## Credits

This started as a group assignment for the Artificial Intelligence Capstone
(人工智慧總整與實作) 2025 at National Yang Ming Chiao Tung University, taught by
王才沛. The course supplied the research question and the MIMIC-IV extract. My
teammates on the original assignment are credited in the
[report](report/REPORT.md#acknowledgments), and the original pipeline is kept at the
git tag `legacy-pipeline`.

The audit and everything after it are my own work, done after the course with Claude
Code as a coding assistant.

The code is under the [MIT License](LICENSE). MIMIC-IV and eICU-CRD are not
included; PhysioNet's credentialed data licenses govern their use.
