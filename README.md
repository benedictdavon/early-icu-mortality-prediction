# Early ICU mortality prediction: audit, rebuild and model selection

[![ci](https://github.com/benedictdavon/early-icu-mortality-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/benedictdavon/early-icu-mortality-prediction/actions/workflows/ci.yml)

**The task.** Six hours after a patient is admitted to an intensive care unit
(ICU), predict whether they will die before leaving the hospital, using only
records available by that hour. Data: MIMIC-IV, first ICU stay per patient,
restricted to patients still alive and in the ICU at hour six.

**Who did what.** This began as a group assignment for the NYCU Artificial
Intelligence Capstone 2025, which supplied the research question and the
MIMIC-IV extract (credits [below](#acknowledgments)). The original pipeline was
built for that assignment. After the course, I did the follow-up work:
- the leakage audit and the fixes, each with a regression test;
- the corrected cohort and benchmark;
- the bedside-input experiments;
- the shared-input benchmark that chose a model for external testing;
- the eICU evaluation runner;
- the CI-tested synthetic demo.

> Research use only. These models are not a clinical tool and have not been
> validated for triage, treatment or alarms. This repository contains no
> patient-level data. See the [model card](MODEL_CARD.md).

| Runnable evidence | |
|---|---|
| Passing CI run | [Run 46339034229](https://github.com/benedictdavon/early-icu-mortality-prediction/actions/runs/46339034229), job `test-and-demo`, on commit `b7aa8ca`. That commit includes the shared-input benchmark and eICU runner. On Linux, 512 tests passed and 1 Windows-only PowerShell test was skipped, then the synthetic demo completed. The badge above shows the latest run on `main`. |
| Sample output | [Synthetic CPU demo report](docs/sample_demo_report.md), the unedited benchmark report from an earlier passing run ([46237580683](https://github.com/benedictdavon/early-icu-mortality-prediction/actions/runs/46237580683), on `fe260b5`). Run 46339034229 produced an identical report. It uses generated data, so its scores are not clinical results. |
| Run it yourself | `python tools/make_synthetic_mimic.py --out data/demo && python -m pipeline run --profile demo --run-dir results/demo_run`, after the [setup](#run-it) below. No clinical data needed. It takes about a minute on a laptop CPU. |

## 1. What was wrong

The course pipeline reported a LightGBM test average precision (AP) of 0.6289,
which looked plausible. Before building on it, I audited it and found
[eight defects](docs/leakage_audit.md). None raised an error. Here are two of
them:

| Defect | Why it matters | Fix | Regression test |
|---|---|---|---|
| **The feature selector saw test labels.** The XGBoost-based selector was fit on all 16,922 rows before the split, test patients' outcomes included. | The features were partly chosen by the answers the test set was meant to check. | Selection, imputation, scaling and clipping are fit on training rows only ([`src/preprocessing/train_only.py`](src/preprocessing/train_only.py)). | [`test_label_changes_outside_training_leave_selection_and_statistics_identical`](tests/test_train_only_preprocessing.py#L88): flipping every validation and test label must leave the selected features and fitted statistics unchanged, while an all-rows fit visibly changes. |
| **The cohort kept patients who had already died.** Eligibility was based on the first charted record, not on ICU admission. 192 stays with death before hour six (about 6% of deaths) stayed in, plus 123 that had already left the ICU. | A model run at hour six could never score these patients, and their outcome was effectively visible in the observation window. | A stay is eligible only if the patient is alive and still in the ICU at `intime + 6h`, one helper shared by every stage ([`filter_eligible_stays`](src/cohort_selection.py#L109)). | [`test_death_at_hour_4_is_excluded_even_with_later_outtime`](tests/test_cohort_eligibility.py#L64) and the boundary cases around it ([test file](tests/test_cohort_eligibility.py)). |

The other six included mortality labels matched by patient instead of admission,
"prior" diagnoses taken from the current admission, labs counted before they
were released, mixed Fahrenheit and Celsius, timestamp one-hot features and
three MAFNet training bugs. Each has a synthetic regression test (the
[audit's test table](docs/leakage_audit.md#safeguards-in-place-now) lists them).

**Why I published the drop.** After all eight fixes, LightGBM's test AP was
**0.4829**, down from **0.6289**. The two numbers describe different setups:

| | Course pipeline | Corrected benchmark |
|---|---|---|
| Cohort | 16,922 stays, 20.87% died | 16,651 stays, 18.18% died |
| Runs | one | mean of seeds 1–3 |
| Test AP | 0.6289 | 0.4829 |

Labels, cohort and features all changed, and AP falls with prevalence. The drop
therefore cannot be attributed to any one defect, and I did not measure them
separately. I published it anyway, for two reasons:
- The corrected number is the honest baseline. Every later gain is measured
  against it.
- Reporting 0.63 would have meant claiming a score that a model running at hour
  six could not achieve.

## 2. What improved the corrected benchmark

**Input ablation (validation).** LightGBM with fixed hyperparameters, mean of
seeds 1–3, scored on the 3,330 validation patients:

| Inputs | Validation AP | Validation AUROC |
|---|---:|---:|
| Original six-hour channels plus four static features | 0.5265 | 0.8091 |
| + admission context (first ICU unit, admission type and source, hours before ICU) | 0.5477 | 0.8234 |
| + bedside measurements (GCS, RASS, respiratory support), labs and infusions | 0.6137 | 0.8455 |
| + both | 0.6259 | 0.8525 |
| + both and structured exams (pupils, reflexes, command following) | **0.6433** | **0.8545** |

Structured bedside observations, neurologic ones most of all, account for most
of the gain. Shuffling the neurologic group alone cost 0.249 validation AP
([details](docs/bedside_benchmark.md#which-inputs-helped-validation)).

**Complete systems (exploratory MIMIC test split, 3,331 patients, 606 deaths).**

| Model | Test AP | Test AUROC |
|---|---:|---:|
| Trajectory hybrid: bedside ensemble + assessment-summary models | 0.6501 | 0.8631 |
| Bedside ensemble: LightGBM, XGBoost, residual MLP, MAFNet | 0.6444 | 0.8615 |
| LightGBM on the original six-hour channels | 0.4981 | 0.8021 |

- The bedside ensemble beats the original-channel LightGBM by **+0.146 AP**
  (paired bootstrap 95% CI 0.120 to 0.175).
- The trajectory hybrid's further +0.0057 AP (−0.0031 to 0.0154) is within
  noise.
- Both ensembles are reasonably calibrated: Brier 0.0995 and 0.1007, against
  0.149 for predicting the base rate.

**Why these test numbers are exploratory.** Every patient in this extract,
including these 3,331, sat in a test split whose scores were inspected during
the course work and earlier development. Each corrected model was frozen on
validation data before the test split was scored, but the patients were not new.
The 0.6501 is an
exploratory MIMIC test result, not a confirmed estimate. Confirming it needs
patients never seen before.

## 3. Choosing a model for external testing

**Why a second benchmark.** The next step was an external test on eICU, a
multicenter ICU database. Mapping the hybrid's inputs onto the open eICU demo
excluded 47 MIMIC inputs that could not be rebuilt faithfully, including several
the hybrid relied on ([spec v1](docs/eicu_shared_inputs_v1.md)). Examples:
- command following has no eICU item;
- pupil response is charted at about 12 of 186 hospitals;
- infusion starts have only one time offset;
- no eICU unit type matches MIMIC's first-ICU-unit levels;
- blood gases differ in specimen type.

Lactate was later dropped too, because its eICU availability time could not be
verified. A shared-input spec with 3 static values, 20 bedside channels and 23
labs was frozen. The comparison protocol, including the decision rule, was
hashed before any model was fitted
([protocol](docs/mimic_benchmark_v2_protocol.md)).

**Same observations, same patients.** Logistic regression, XGBoost and MAFNet,
the custom temporal network, all read one table of eligible events:
- MAFNet as a 15-minute grid with a mask;
- the tabular models as summaries of the same rows.

Each model was scored out-of-fold on the same three patient-grouped folds of the
9,990 training patients. The historical test split was never loaded.

| Shared-input benchmark, primary profile | Value |
|---|---|
| XGBoost out-of-fold AP (n = 9,990, 18.18% died) | **0.560** [0.536, 0.584] |
| MAFNet-T+S out-of-fold AP | 0.560 [0.534, 0.584] |
| Logistic regression out-of-fold AP | 0.519 [0.494, 0.545] |
| MAFNet − XGBoost, paired 95% interval | −0.0004 [−0.014, 0.014] |
| Prespecified bar for choosing MAFNet | ≥ +0.01 AP, with the interval above zero |
| Median latency per patient, end to end, one CPU thread | XGBoost 33 ms, MAFNet 55 ms |
| AP added to XGBoost by the 23 labs | +0.020 [0.011, 0.029] |

**Decision: XGBoost.** MAFNet missed the prespecified bar: its point difference
was −0.0004, far short of +0.01. It also costs more to run, and its recorded
runs trained on a GPU, while each XGBoost fit took seconds on a CPU. This is not a claim that the two are equivalent.
The interval runs from −0.014 to +0.014, so a difference of 0.01 in either
direction is not ruled out. The rule asked whether MAFNet had earned its
complexity, and on this evidence it had not.

The selected recipe was then refit on all 9,990 training patients and scored
once on the 3,330 MIMIC validation patients: **0.572 AP**, consistent with the
0.560 out-of-fold estimate. That refit slightly under-predicts: 17.0% mean
predicted risk against 18.2% observed. Two frozen XGBoost bundles came out of
this: the primary profile and a 20-channel sensitivity profile without the labs
([full report](docs/mimic_benchmark_v2.md)).

These figures are not comparable with section 2. They use fewer inputs and
different patients (training folds and the validation split, not the test
split).

## 4. External validation status

Both frozen XGBoost bundles completed an outcome-free inference rehearsal on the
eICU demo, but external performance remains unmeasured pending credentialed
eICU-CRD v2.0 access and verified exclusion of demo patients. The runner, its
fail-closed gates and the one command still to run are in the
[eICU handoff](docs/eicu_external_v2.md).

## Run it

Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# CPU build of torch first, so pip does not pull CUDA wheels
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple torch==2.15.0+cpu
python -m pip install -r requirements-demo.txt

python -m pytest -q                                    # synthetic data only
python tools/make_synthetic_mimic.py --out data/demo   # generated MIMIC-shaped tree, seed 42
python -m pipeline run --profile demo --run-dir results/demo_run
```

The demo writes `results/demo_run/corrected_benchmark/benchmark_report.md`, the
same file as the [sample](docs/sample_demo_report.md). With Docker:
`docker build -t icu-demo . && docker run --rm -v "$PWD/results:/app/results" icu-demo`.
The [demo guide](docs/demo.md) lists every output.

### With credentialed data

These steps need an authorized MIMIC-IV extract in the layout of the
[data contract](docs/data_contract.md). Raw tables, features, split files,
predictions and fitted models stay on the local machine.

| Experiment | Command or guide |
|---|---|
| Corrected benchmark: cohort, features, split, model suite, MAFNet and LightGBM over three seeds | `python -m pipeline run --profile full --run-dir results/<run> --set data_dir=/path/to/icu-data` |
| Bedside ensemble and trajectory hybrid | [bedside_benchmark.md](docs/bedside_benchmark.md#reproduce) |
| Medication experiment and scoring a frozen model on new patients | [medication_experiment.md](docs/medication_experiment.md#reproduce) |
| Shared-input benchmark and XGBoost bundles | [mimic_benchmark_v2.md](docs/mimic_benchmark_v2.md#reproduce) |
| eICU external evaluation (needs eICU-CRD v2.0) | [eicu_external_v2.md](docs/eicu_external_v2.md) |
| README figures from aggregate outputs | `python tools/make_figures.py --bedside-metrics results/bedside/test_metrics.json --trajectory-metrics results/trajectory/test_metrics.json --cohort-flow $ICU_DATA_DIR/processed/cohort_flow.json --split-manifest-meta $ICU_DATA_DIR/processed/split_manifest.json --output-dir figures` |

Pipeline stages record hashes of their inputs and outputs, so a rerun skips
finished stages. `--dry-run`, `--from-stage` and `--only` control partial runs
([`pipeline/stages.py`](pipeline/stages.py)).

## More results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/roc_pr_dark.png">
  <img alt="ROC and precision-recall curves on 3,331 test patients for the trajectory hybrid, bedside ensemble, LightGBM baseline and MAFNet-T+S" src="figures/roc_pr_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/calibration_dark.png">
  <img alt="Calibration curves on the test set: observed mortality against mean predicted risk in ten equal-count bins of 333 patients" src="figures/calibration_light.png">
</picture>

These figures are from the exploratory MIMIC test split in section 2. They are
drawn from aggregate outputs only ([`figures/figure_data.json`](figures/figure_data.json)).

- **Subgroups.** Test AUROC is 0.81 to 0.89 across age groups, sexes and first
  ICU units. A single alert threshold catches 90% of deaths at age 80 and over,
  but 67% under 50 and 46% in the CVICU
  ([subgroup analysis](docs/subgroup_analysis.md)).
- **MAFNet on the original channels.** It reached 0.4857 test AP, against 0.4829
  for LightGBM (both means of three seeds). The time series adds 0.22 AP over
  static inputs alone ([corrected benchmark](docs/results_summary.md)).
- **Medication orders.** Verified orders raised validation AP from 0.6572 to
  0.6640 (gain 95% CI 0.0020 to 0.0118). This model was not scored on the test
  split ([medication experiment](docs/medication_experiment.md)).
- **Reproducibility.** A full rerun from raw data at commit `52d1982` matched
  every reported number of the corrected, bedside, trajectory and medication
  work ([record](docs/reproducibility.md)). The shared-input benchmark of
  section 3 was run once; its bundles reload to identical probabilities.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cohort_flow_dark.png">
  <img alt="Cohort selection: 21,347 ICU stays, 17,316 first stays, 16,651 eligible at hour six, split 9,990 / 3,330 / 3,331" src="figures/cohort_flow_light.png">
</picture>

## Documentation

The [documentation index](docs/README.md) lists every report. Start with:

| Document | Contents |
|---|---|
| [Leakage audit](docs/leakage_audit.md) | The eight defects, how each was found, and its regression tests |
| [Bedside and trajectory models](docs/bedside_benchmark.md) | Input ablation, ensembles, test results and calibration |
| [Shared-input benchmark](docs/mimic_benchmark_v2.md) | Logistic regression, XGBoost and MAFNet on the same inputs and folds; the selection decision |
| [eICU handoff](docs/eicu_external_v2.md) | External-evaluation status, gates and the command still to run |
| [Evaluation protocol](docs/evaluation_protocol.md) | Splits, selection, metrics and uncertainty |
| [Model card](MODEL_CARD.md) | Intended use, models, performance and limitations |
| [Full report](report/REPORT.md) | Methods and results of the MIMIC work in one document |

## Repository layout

```text
pipeline/          one-command orchestrator: python -m pipeline run --profile {demo,full}
src/
  cohort_selection.py   cohort at the six-hour prediction time
  external/        shared-input spec builders, benchmark v2, eICU adapter and external runner
  feature_extraction/, features/   feature builders and six-hour event windows
  preprocessing/   preprocessing fit on training rows only
  evaluation/      metrics, bootstrap, selection, calibration, curves
  experiments/     corrected benchmark, bedside, trajectory and medication runners
  models/          MAFNet, tabular models, residual MLP, XGBoost
configs/           pipeline profiles, model configs; external/ holds the frozen shared-input specs
tools/             synthetic data, split manifest, input validation, benchmark v2 and eICU CLIs, git hooks
tests/             pytest suite on synthetic data
docs/              reports and protocols
```

The original course pipeline is preserved at the git tag `legacy-pipeline`
([course_pipeline.md](docs/course_pipeline.md)).

## Acknowledgments

Artificial Intelligence Capstone (人工智慧總整與實作) 2025, National Yang Ming
Chiao Tung University. Instructor: 王才沛. The [report](report/REPORT.md#acknowledgments)
credits my teammates on the original assignment.

## License

The code is released under the [MIT License](LICENSE). MIMIC-IV and eICU-CRD are
not included. Their use is governed by the PhysioNet credentialed health data
license.
