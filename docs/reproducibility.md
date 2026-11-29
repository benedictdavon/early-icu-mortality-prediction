# Reproducibility record

To check that the published code produces the reported results, I reran the
whole study from scratch and compared every aggregate output with the original
runs. All of them matched exactly.

## What was rerun

On 2026-11-29 I reran everything from commit `18d3288` on `main`, starting from
the raw course extract with an empty `processed/` directory:

1. `python -m pipeline run --profile full`: cohort, features, events, split
   manifest, input validation, tabular model suite, XGBoost feature comparison,
   and the corrected benchmark (MAFNet and LightGBM over seeds 1, 2 and 3).
2. The [bedside benchmark](bedside_benchmark.md#reproduce): `prepare`, MAFNet
   validation export, `select --neural` and `evaluate`.
3. The [trajectory follow-up](bedside_benchmark.md#follow-up-finer-grained-assessments):
   `prepare`, `cv`, `learning-curve`, `select` and `evaluate`.
4. The [cohort check and medication experiment](medication_experiment.md#reproduce):
   all seven runner commands.

The pipeline took about an hour on one GPU, and the follow-up experiments about
30 minutes.

## What was compared

I compared only aggregate outputs, so no patient-level data was published.

| Output | Compared | Result |
|---|---|---|
| Cohort file and stay list | SHA-256 | Identical (16,651 stays) |
| Split manifest | SHA-256 | Identical |
| Corrected benchmark (`benchmark_report.json`) | Every model, seed and paired bootstrap comparison | Identical |
| Tabular model suite and XGBoost comparison tables | Every numeric cell | Identical |
| Bedside ensemble test metrics | 44 values, including bootstrap intervals | Identical |
| Trajectory hybrid test metrics | 23 values, including bootstrap intervals | Identical |
| Cohort inventory, admission-reason audit, model replay, model selection, landmark check, medication folds, medication hybrid | 394 values | Identical |

The reproduced headline numbers are a test AP of 0.6444 and AUROC of 0.8615 for
the bedside ensemble, a test AP of 0.6501 and AUROC of 0.8631 for the trajectory
hybrid, and a validation AP of 0.6640 and AUROC of 0.8636 for the medication
model.

## Environment

Python 3.10.19, pandas 2.3.3, NumPy 1.26.4, scikit-learn 1.7.2, LightGBM 4.7.0,
XGBoost 3.2.0, PyTorch 2.7.1 with CUDA 11.8, and PyArrow 25.0.1, on an NVIDIA
RTX 3070 Ti Laptop GPU. Exact agreement for the neural models depends on using
the same PyTorch and CUDA versions. Other versions should give very close, but
not identical, results.

CI and the demo use newer package versions on a CPU (`requirements-demo.txt`) and
run on synthetic data only. They check that the code runs, not these numbers.
