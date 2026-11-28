# Six-hour ICU mortality prediction

At six hours after a patient's first ICU admission, how well do the records available at that time predict death during the same hospital admission? This retrospective NYCU capstone study uses a course-provided MIMIC-IV extract. The corrected cohort contains 16,651 patients, including 3,027 in-hospital deaths.

## Results

| Model | Evaluation patients | Positive-class average precision | AUROC |
|---|---|---:|---:|
| Archived hybrid | Historical validation (3,330) | 0.6572 | 0.8617 |
| Hybrid with verified medication orders | Same validation patients | **0.6640** | **0.8636** |
| Archived hybrid | Previously examined test set (3,331) | 0.6501 | 0.8631 |

The medication model adds an order count and nine drug-group indicators to the chart models. Its paired gain was **0.0068 AP** (95% CI 0.0020 to 0.0118) and **0.00186 AUROC** (−0.00007 to 0.00379). Validation also determined when to stop neural-network training. Every eligible patient in this extract had appeared in an earlier cohort, so independent evaluation of the medication model remains open.

- [Medication results, cohort audit and reproduction commands](docs/cohort_admission_reason.md)
- [Bedside features, model comparisons and training-size experiment](docs/bedside_benchmark.md)
- [June course results on the earlier 16,922-patient cohort](docs/results_summary.md)

## Reproduce the corrected benchmark

Run commands from the repository root. The experiments use Python 3.10, LightGBM, XGBoost, PyTorch and PyArrow. Install the base dependencies and the experiment packages in a virtual environment. The recorded package versions and CUDA configuration are in the [experiment report](docs/cohort_admission_reason.md#reproduce-the-experiments).

```bash
python -m pip install -r requirements.txt
python -m pip install lightgbm torch pyarrow pytest
python -m pytest -q
```

The clinical runs require an authorized extract, the corrected preprocessing checkout and the saved benchmark models. Configure their locations in PowerShell:

```powershell
$env:ICU_DATA_DIR = "C:/path/to/course-extract"
$env:ICU_CORRECTED_ROOT = "C:/path/to/corrected-benchmark"
$env:ICU_TRAJECTORY_ROOT = (Get-Location).Path
```

1. Check the [source tables and patient identifiers](docs/data_contract.md). Use the corrected preprocessing checkout for this cohort.
2. Prepare the [bedside and trajectory benchmarks](docs/bedside_benchmark.md#reproduce-the-run), or use the saved artifacts from those runs.
3. Follow the [cohort and medication commands](docs/cohort_admission_reason.md#reproduce-the-experiments) to verify the archived predictions, run the three training folds and compare the hybrid models.
4. For an additional patient extract, follow the [reservation and evaluation procedure](docs/cohort_admission_reason.md#run-with-additional-authorized-data) before choosing a challenger.

Keep raw tables, patient-level features, split manifests, predictions and fitted models local. The repository contains code, synthetic test fixtures and aggregate results.

## Original course pipeline

The original pipeline builds the course cohort, extracts vital signs and labs, and fits tabular classifiers. Its cohort, label construction and time filters differ from the corrected benchmark. Set `ICU_DATA_DIR` to a separate working copy of the course extract before running these commands, since they write under `processed/`.

```bash
python src/cohort_selection.py
python src/feature_extraction.py
python src/data_preprocessing.py
python src/main.py --model xgboost --no-tune --no-shap
```

The [course report](report/REPORT.md) describes the original features, thresholds and training options. The [deliverable list](docs/final_deliverables.md) maps each part of the assignment to its code. The [MAFNet specification](docs/icu6h_mafnet_architecture.md) describes the temporal model.

## Scope and attribution

This repository is for academic use. Clinical decisions are outside the evaluated use. See the [model card](MODEL_CARD.md) for the population, inputs and limits, and the [evaluation protocol](docs/evaluation_protocol.md) for the split and metric definitions.

This is Benedict Davon Martono's implementation of a 2025 group project for the Artificial Intelligence Capstone (人工智慧總整與實作) at National Yang Ming Chiao Tung University, taught by 王才沛. The [course report](report/REPORT.md) credits the team. Data access is governed by the [PhysioNet credentialed data agreement](https://physionet.org/). Sources and methodological references are listed in the [bibliography](docs/references.md).
