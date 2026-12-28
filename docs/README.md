# Documentation

New here? Read the [leakage audit](reports/leakage_audit.md), then the
[shared-input benchmark](reports/shared_input_benchmark.md). The
[full report](../report/REPORT.md) covers the MIMIC-IV work in one document.

## Reports

| Document | What it covers |
|---|---|
| [Leakage audit](reports/leakage_audit.md) | Eight defects in the original pipeline, how each was found, and its regression tests |
| [Corrected benchmark](reports/corrected_benchmark.md) | MAFNet, LightGBM and the tabular suite on the corrected cohort (test AP about 0.48) |
| [Bedside and trajectory models](reports/bedside_benchmark.md) | Input ablation, ensembles and calibration (exploratory test AP 0.64–0.65) |
| [Subgroup analysis](reports/subgroup_analysis.md) | Performance and calibration by age group, sex and first ICU unit |
| [Medication experiment](reports/medication_experiment.md) | A small validation gain from verified medication orders |
| [Shared-input benchmark](reports/shared_input_benchmark.md) | Logistic regression, XGBoost and MAFNet on the same observations and folds; why XGBoost was chosen |
| [External validation status](reports/external_validation_status.md) | What is frozen and rehearsed for eICU, and what blocks the scored run |
| [Reproducibility record](reports/reproducibility.md) | The full rerun that matched the reported MIMIC-IV results through the medication experiment |

## Methods

| Document | What it covers |
|---|---|
| [Evaluation protocol](methods/evaluation_protocol.md) | Splits, what each split is used for, metrics and uncertainty |
| [Leakage checklist](methods/leakage_checklist.md) | Rules every result is checked against |
| [MAFNet](methods/mafnet.md) | The custom missingness-aware temporal network |
| [MAFNet branch features](methods/mafnet_branch_features.md) | Which columns may enter its static and aggregate branches |
| [Shared-input specification](methods/shared_input_spec.md) | MIMIC-IV to eICU input mapping, timing rules and exclusions |
| [Data contract](data_contract.md) | Expected data layout, pipeline outputs and data-safety rules |
| [Feature dictionary](feature_dictionary.csv) | Source, time window and leakage risk of each feature family |
| [References](methods/references.md) | Papers and tools the methods draw on |

## Guides

| Document | What it covers |
|---|---|
| [Synthetic demo](guides/demo.md) | Run the whole pipeline on a CPU with generated data |
| [Sample demo report](guides/sample_demo_report.md) | The demo's output from a passing CI run |
| [Running on MIMIC-IV](guides/credentialed_data.md) | Commands for each experiment, for credentialed users |

## Frozen protocols

Each protocol was hashed before any run it governs, and its tool refuses to run
if the contents change. In December 2026 the files were renamed and one link in
each was updated, so the hashes were re-pinned. The reports list
both hashes.

Some reports cite commits `52d1982`, `fe260b5` and `89b50b6`. They belong to the
full development history, which was condensed into one commit to remove small
patient counts. That history is archived privately, so these commits cannot be
opened here, and the order in which protocols and results were committed cannot
be checked from this repository alone.

| Document | What it fixes |
|---|---|
| [Shared-input benchmark protocol](shared_input_benchmark_protocol.md) | Folds, models, metrics and the decision rule |
| [External validation protocol](external_validation_protocol.md) | Release checks, demo-patient separation, cohort, metrics and disclosure rules |

## Archive

[Original course pipeline](archive/course_pipeline.md): the pre-audit pipeline
and its inflated results, kept for the record.
