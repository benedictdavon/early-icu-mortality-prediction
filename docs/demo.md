# Synthetic CPU demo

The demo runs the whole corrected pipeline on a CPU, using a small synthetic cohort that is
generated at run time. It needs no patient data.

**The numbers are synthetic and meaningless.** The cohort, outcomes and vitals are generated from a
seeded random process with a weak built-in signal. The demo checks that the code runs end to end
and that the reports are written. It does not show how any model performs on ICU patients, and it
must not be cited as a result.

## Run it

From the checkout root, with Python 3.11 or newer:

```bash
# 1. CPU torch first, so pip does not pull the CUDA build. PyPI stays available for other packages.
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.15.0+cpu
# 2. The pinned demo dependencies (requirements-demo.txt).
pip install -r requirements-demo.txt
# 3. Generate the synthetic MIMIC-shaped tree into data/demo (fixed seed 42, 400 subjects).
python tools/make_synthetic_mimic.py --out data/demo
# 4. Run every stage of the demo profile.
python -m pipeline run --profile demo --run-dir results/demo_run
```

With Docker, one command builds the image, generates the data and runs the demo. The report lands
in `results/` on the host:

```bash
docker build -t icu-demo .
docker run --rm -v "$PWD/results:/app/results" icu-demo
```

In PowerShell, use `-v "${PWD}/results:/app/results"`.

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs the test suite, then the same
generator and demo commands, and uploads the report and logs as the `demo-report-and-logs`
artifact. It uses no secrets and no data paths outside the repository.

## What the demo does

1. `tools/make_synthetic_mimic.py` writes a MIMIC-IV-shaped tree under `data/demo`: `hosp/`,
   `icu/` and `label/` (the course death file). The item IDs come from the repository's own
   constants (`VITAL_ITEMIDS` and `LAB_ITEMIDS`). Temperature is charted in Fahrenheit for some
   stays and in Celsius for others. Some lab results are released hours after the draw, some
   measurements are missing, and about 15% of admissions end in hospital death. Some subjects
   have several ICU stays.
2. `python -m pipeline run --profile demo` runs 11 stages in order (see
   `python -m pipeline list-stages --profile demo`): cohort selection, baseline and expanded
   features, the six-hour event table, the storetime report, the split manifest, input validation,
   the tabular model suite (logistic regression and XGBoost), the XGBoost ablation, the corrected
   benchmark (static-only, MAFNet temporal + static, full MAFNet over seeds 1 and 2, and LightGBM),
   the evaluation collection, and the final report.

The profile is `configs/pipeline/demo.yaml`. It sets the CPU device, tiny models (two training
epochs, 20 XGBoost trees), two seeds, and paired bootstrap resamples (20 in the model suite, 50 in
the corrected benchmark).

Wall time on the machine used for the last checks (Windows 11, CPU only): about **75 s** for the
local run (Python 3.11.4, torch 2.15.0 CPU), and about **69 s** for the Docker container on the
same machine. These times exclude the first Docker image build, which downloads about 3.5 GB of
packages, and took about 46 minutes on a slow connection.

LightGBM results vary slightly between platforms and runs (for example, average precision 0.3515
locally and 0.3421 in the container). The MAFNet rows matched.

## Where the output goes

All paths are under the run directory, `results/demo_run` by default.

| What | Where |
| --- | --- |
| **Corrected benchmark report** (primary metrics, paired differences, seed ranges) | `corrected_benchmark/benchmark_report.md`, also `.csv` and `.json` |
| Final summary | `final_summary.md` |
| Tabular model comparison | `model_suite/model_comparison_table.csv`, `model_suite/model_suite_results.csv` |
| XGBoost baseline vs expanded features | `xgboost_expanded_ablation/ablation_threshold_policy_results.csv` |
| Combined per-model results and index | `all_training_results.csv`, `result_csv_index.csv` |
| Run manifest | `overnight_manifest.json`, `pipeline_run.json` |
| Input validation and split | `corrected_input_validation.json`, `split_manifest_record.json` |
| Stage records and logs | `stage_records/<stage>.json`, `logs/<command>.log` |

The corrected benchmark report is the one to read. It reports average precision (primary), AUROC,
Brier score and prevalence per model, then the paired bootstrap differences between models with
the seed-to-seed range. Each difference is flagged "within seed variance" when it is smaller than
that range.

## Running again

- Running into an existing `--run-dir` resumes it. Stages whose outputs exist and validate are
  skipped, so a complete run finishes in a few seconds.
- If the input tree changes, use a new `--run-dir`. The run stops when the split manifest hash
  recorded in the run directory no longer matches.
- `--only`, `--from-stage` and `--dry-run` work as in the other profiles.
- To try another seed for the synthetic tree, run `python tools/make_synthetic_mimic.py --out data/demo --seed N`
  and use a new run directory.

## Limits

- The demo is for checking that the code runs. Tiny models, two training epochs and 50 bootstrap
  resamples are not the benchmark settings. Use `configs/pipeline/full.yaml` for real runs.
- The cohort keeps one ICU stay per subject, so every bootstrap resample is at the stay level.
  The multi-stay subjects in the synthetic tree exercise the first-stay rule, not patient-level
  resampling.
- The test split has only a handful of positive stays, so metric differences are noisy.
- `data/` and `results/` are gitignored. The generator writes only under the directory you pass to
  `--out`. Do not point the demo profile at real restricted data.
