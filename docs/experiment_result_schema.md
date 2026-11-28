# Experiment Result Schema

The model suite writes aggregate result tables with a stable schema. The final
summary consumes these files directly.

## Files

| File | Description |
|---|---|
| `model_suite_status.json` | Run metadata, split record, feature selection, model status, dropped columns, nested reports |
| `model_suite_results.csv` | Validation and test rows for every model and threshold policy |
| `model_comparison_table.csv` | One comparison row per completed model |
| `selection.json` | Validation-only model ranking, frozen before test scoring |
| `test_stay_ids.csv` | Test stay identifiers and their sha256 (local only) |
| `<model>/threshold_policy_report.json` | Per-model aggregate report and calibration summary |
| `<model>/threshold_policy_results.csv` | Per-model aggregate threshold table |

All model-suite files live under `results/<run>/model_suite/`.

## Corrected Benchmark Files

`src/experiments/run_corrected_benchmark.py` writes under
`results/<run>/corrected_benchmark/`:

| File | Description |
|---|---|
| `selection.json` | Candidates, validation ranking (AP, then AUROC), selected model; its sha256 is checked before test scoring |
| `benchmark_report.json` | Evidence status, cohort version, manifest sha256, seeds, split sizes, preprocessing scope, feature dimensions, per-model results and paired comparisons |
| `benchmark_report.csv` | One row per model (`section=model`) and per paired comparison (`section=paired`) |
| `benchmark_report.md` | Human-readable aggregate report |
| `runs/<model>_seed<n>/` | Per-run metrics, calibration, training history and checkpoints (local only) |

`benchmark_report.csv` columns: `section`, `model`, `split`, `n_seeds`, `ap_mean`,
`ap_min`, `ap_max`, `ap_range` (and the same four for `auroc` and `brier`),
`positive_rate`, `n_rows`, and for paired rows `comparison`, `metric`,
`model_a`, `model_b`, `resampling_unit`, `seed_averaged_difference`,
`seed_averaged_ci_lower`, `seed_averaged_ci_upper`,
`per_seed_difference_mean`, `per_seed_difference_min`,
`per_seed_difference_max`, `seed_range_a`, `seed_range_b`,
`seed_variance_flag`.

Per-run directories hold per-stay probabilities (`test_stay_predictions.csv`)
and checkpoints. They stay in the local run directory and are never committed.

## Result Columns

| Column | Meaning |
|---|---|
| `model_name` | Model registry name |
| `split` | `validation` or `test` |
| `auc_roc` | Threshold-independent discrimination metric |
| `average_precision` | Area under the precision-recall curve |
| `brier_score` | Probability calibration and sharpness metric |
| `threshold_policy` | Validation-selected policy name |
| `threshold` | Probability threshold selected on validation data |
| `accuracy` | Classification accuracy at threshold |
| `precision` | Positive predictive value at threshold |
| `recall` | Sensitivity at threshold |
| `specificity` | True negative rate at threshold |
| `f1` | Harmonic mean of precision and recall |
| `npv` | Negative predictive value at threshold |
| `n` | Number of rows in the evaluated split |
| `positive_rate` | Target prevalence in the evaluated split |

Bootstrap interval columns may be appended to `model_comparison_table.csv` when
bootstrap iterations are enabled.
