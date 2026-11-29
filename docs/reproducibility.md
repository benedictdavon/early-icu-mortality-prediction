# Reproducibility record

Every headline result in this repository was regenerated from the published
code and compared with the original runs. **All of them matched exactly.**

## What was rerun

On 2026-11-29 the whole study was rerun from commit `18d3288` of `main`, starting
from the raw course extract with an empty `processed/` directory:

1. `python -m pipeline run --profile full`: cohort, features, events, split
   manifest, input validation, tabular model suite, XGBoost feature ablation,
   and the corrected benchmark (MAFNet and LightGBM over seeds 1, 2 and 3).
2. The [bedside benchmark](bedside_benchmark.md#reproduce-the-run): `prepare`,
   MAFNet validation export, `select --neural`, `evaluate`.
3. The [trajectory follow-up](bedside_benchmark.md#follow-up-experiment):
   `prepare`, `cv`, `learning-curve`, `select`, `evaluate`.
4. The [cohort audit and medication experiment](cohort_admission_reason.md#reproduce-the-experiments):
   all seven runner commands.

The full pipeline took about an hour and the follow-up experiments about 30
minutes on one GPU.

## What was compared

Only aggregate outputs were compared, and nothing patient-level was published.

| Output | Compared | Result |
|---|---|---|
| Cohort file and stay list | SHA-256 | Identical (16,651 stays) |
| Split manifest | SHA-256 | Identical |
| Corrected benchmark (`benchmark_report.json`) | Every model, seed and paired bootstrap comparison | Identical |
| Tabular model suite and XGBoost ablation tables | Every numeric cell | Identical |
| Bedside ensemble test metrics | 44 values, including bootstrap intervals | Identical |
| Trajectory hybrid test metrics | 23 values, including bootstrap intervals | Identical |
| Cohort inventory, admission-reason audit, incumbent replay, matched selection, landmark sensitivity, medication folds, medication hybrid | 394 values | Identical |

Reproduced headline numbers: bedside ensemble test AP 0.6444 and AUROC 0.8615,
trajectory hybrid test AP 0.6501 and AUROC 0.8631, and medication challenger
validation AP 0.6640 and AUROC 0.8636.

## Environment

Python 3.10.19, pandas 2.3.3, NumPy 1.26.4, scikit-learn 1.7.2, LightGBM 4.7.0,
XGBoost 3.2.0, PyTorch 2.7.1 (CUDA 11.8), PyArrow 25.0.1, on an NVIDIA RTX 3070 Ti
Laptop GPU. Bit-for-bit agreement of the neural models depends on the same
PyTorch and CUDA versions; other versions should agree closely but not exactly.

The CI and demo environment (`requirements-demo.txt`) uses newer versions on a CPU
and runs on synthetic data only, so it checks that the code runs, not these
numbers.
