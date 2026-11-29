# Sample report: synthetic CPU demo

> **Synthetic CPU demo. These are not clinical results.** The data were generated
> by `tools/make_synthetic_mimic.py` from a fixed seed. The scores show that the
> pipeline runs and writes its report. They say nothing about how any model
> performs on real ICU patients. Real results are in the
> [README](../README.md#results-at-a-glance) and the reports it links to.

| | |
|---|---|
| Produced by | GitHub Actions [run 46237580683](https://github.com/benedictdavon/early-icu-mortality-prediction/actions/runs/46237580683), job `test-and-demo` (passed), 2026-11-29 |
| Commit | `fe260b5` on `main` |
| Environment | `ubuntu-latest`, Python 3.11, CPU torch 2.15.0, `requirements-demo.txt` |
| Commands | `python tools/make_synthetic_mimic.py --out data/demo`, then `python -m pipeline run --profile demo --run-dir results/demo_run` |
| Profile | [`configs/pipeline/demo.yaml`](../configs/pipeline/demo.yaml): 400 synthetic subjects, 2 seeds, 2 training epochs, 50 paired bootstrap resamples |
| Source file | `results/demo_run/corrected_benchmark/benchmark_report.md` from the run's `demo-report-and-logs` artifact |

How to read it:

- The test split has 61 synthetic stays, so the intervals are very wide and the
  model ranking is noise.
- The "Evidence status: exploratory" line is the report's fixed preamble, written
  for the real MIMIC-IV cohort. It does not describe these synthetic stays.
- Rerunning the two commands gives the same report up to small platform
  differences in LightGBM. See the [demo guide](demo.md).

Everything below the line is the unedited file.

---

# Corrected MAFNet benchmark (aggregate report)

**Evidence status: exploratory.** Every patient in this cohort has already been seen in a test partition whose scores were inspected during development. No independent holdout exists, so these results are exploratory and do not confirm a prior finding.

- Cohort version: `demo_run`
- Split manifest SHA-256: `5a042c9be7e83772a5e91c44887616e653c70b0e7aa698455dbe949ff0c0a969`
- Seeds: 1, 2 (minimum 2)
- Split sizes: {'train': 183, 'validation': 61, 'test': 61}
- Preprocessing scope: imputers, scalers, encoders and feature selection fit on training rows only; checkpoints and calibrators chosen on validation rows only
- Selection: frozen before the test phase; ranking by validation average precision, then validation AUROC; ranked mafnet_t_s_seed2, mafnet_full_seed2, mafnet_s_seed1, mafnet_full_seed1, mafnet_t_s_seed1, lightgbm_seed1, lightgbm_seed2, mafnet_s_seed2
- Resampling: stay-level resampling, because every subject has one stay

## Models (test; mean [min, max] across seeds)

| Model | Seeds | AP (primary) | AUROC | Brier | Prevalence | Test rows |
| --- | --- | --- | --- | --- | --- | --- |
| MAFNet-T+S | 2 | 0.2530 [0.1961, 0.3099] | 0.6079 [0.5897, 0.6261] | 0.1257 [0.1257, 0.1258] | 0.1475 | 61 |
| MAFNet-Full | 2 | 0.2076 [0.1627, 0.2526] | 0.5449 [0.5064, 0.5833] | 0.1258 [0.1258, 0.1258] | 0.1475 | 61 |
| MAFNet-S | 2 | 0.2004 [0.1493, 0.2515] | 0.4551 [0.4380, 0.4722] | 0.1258 [0.1258, 0.1258] | 0.1475 | 61 |
| LightGBM | 2 | 0.3374 [0.3350, 0.3399] | 0.6923 [0.6902, 0.6944] | 0.1473 [0.1452, 0.1494] | 0.1475 | 61 |

## Paired differences (95% paired bootstrap)

| Comparison | Metric | Seed-averaged difference [CI] | Per-seed mean (min, max) | Seed range (A, B) | Flag |
| --- | --- | --- | --- | --- | --- |
| MAFNet-T+S − MAFNet-S | average_precision | 0.2366 [0.0593, 0.4659] | 0.0526 (0.0468, 0.0585) | 0.1138, 0.1022 | within seed variance |
| MAFNet-Full − MAFNet-T+S | average_precision | -0.1906 [-0.4249, 0.1228] | -0.0454 (-0.0574, -0.0334) | 0.0899, 0.1138 | within seed variance |
| MAFNet-T+S − MAFNet-S | auc_roc | 0.1838 [-0.0129, 0.3436] | 0.1528 (0.1517, 0.1538) | 0.0363, 0.0342 | beyond seed variance |
| MAFNet-Full − MAFNet-T+S | auc_roc | -0.0940 [-0.3029, 0.1301] | -0.0630 (-0.0833, -0.0427) | 0.0769, 0.0363 | within seed variance |
| MAFNet-T+S − MAFNet-S | brier_score | -0.0000 [-0.0001, -0.0000] | -0.0000 (-0.0000, -0.0000) | 0.0000, 0.0000 | beyond seed variance |
| MAFNet-Full − MAFNet-T+S | brier_score | 0.0000 [-0.0000, 0.0001] | 0.0000 (0.0000, 0.0000) | 0.0000, 0.0000 | within seed variance |

Seed-variance rule: A paired difference is flagged 'within seed variance' when its absolute value is smaller than the seed-to-seed range (max - min across seeds) of either variant. The difference used is the mean of the per-seed differences.

Only aggregate numbers are written here. Per-stay probabilities stay in the run directories and are not part of this report.
