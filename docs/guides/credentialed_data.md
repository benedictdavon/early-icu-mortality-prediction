# Running on MIMIC-IV

These steps need an authorized MIMIC-IV extract in the layout of the
[data contract](../data_contract.md). Raw tables, features, split files,
predictions and fitted models stay on the local machine. Without data access, use
the [synthetic demo](demo.md).

| Experiment | Command or guide |
|---|---|
| Corrected benchmark: cohort, features, split, model suite, MAFNet and LightGBM over three seeds | `python -m pipeline run --profile full --run-dir results/<run> --set data_dir=/path/to/icu-data` |
| Bedside ensemble and trajectory hybrid | [Bedside report](../reports/bedside_benchmark.md#reproduce) |
| Medication experiment, and scoring a frozen model on new patients | [Medication report](../reports/medication_experiment.md#reproduce) |
| Shared-input benchmark and XGBoost bundles | [Shared-input benchmark](../reports/shared_input_benchmark.md#reproduce) |
| eICU external evaluation (needs eICU-CRD v2.0) | [External validation status](../reports/external_validation_status.md) |

Pipeline stages record hashes of their inputs and outputs, so a rerun skips
finished stages. `--dry-run`, `--from-stage` and `--only` control partial runs
([`pipeline/stages.py`](../../pipeline/stages.py)).

## Figures

The result figures are drawn from aggregate outputs only
([`figures/figure_data.json`](../../figures/figure_data.json)):

```bash
python tools/make_figures.py \
  --bedside-metrics results/bedside/test_metrics.json \
  --trajectory-metrics results/trajectory/test_metrics.json \
  --cohort-flow $ICU_DATA_DIR/processed/cohort_flow.json \
  --split-manifest-meta $ICU_DATA_DIR/processed/split_manifest.json \
  --output-dir figures
```

The script merges calibration bins and drops curve points that would imply a
count of 1–9 patients. To redraw from the published numbers, without any local
results:

```bash
python tools/make_figures.py --figure-data figures/figure_data.json --output-dir figures
```
