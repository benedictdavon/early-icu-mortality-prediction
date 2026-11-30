# Documentation

**Where the project stands.** The audit corrected the MIMIC-IV benchmark. Bedside
inputs then raised exploratory test AP to 0.64–0.65. A shared-input benchmark
then chose XGBoost for external testing: 0.560 out-of-fold AP and 0.572 on the
MIMIC validation check. Both frozen XGBoost bundles completed an outcome-free
inference rehearsal on the eICU demo, but external performance remains
unmeasured pending credentialed eICU-CRD v2.0 access and verified exclusion of
demo patients.

## Results

| Document | Summary |
|---|---|
| [Leakage audit](leakage_audit.md) | Eight defects in the original pipeline, how they were found, how the scores changed, and the regression test for each |
| [Corrected benchmark](results_summary.md) | MAFNet against LightGBM and the tabular suite on the corrected cohort (test AP about 0.48) |
| [Bedside and trajectory models](bedside_benchmark.md) | Validation input ablation; structured bedside assessments raise exploratory test AP to 0.64–0.65; calibration |
| [Subgroup analysis](subgroup_analysis.md) | Performance and calibration by age group, sex and first ICU unit |
| [Medication experiment](medication_experiment.md) | Verified medication orders add a small validation gain; admission reason and cohort size could not be tested |
| [MAFNet](mafnet.md) | The custom missingness-aware temporal model |
| [Shared-input benchmark](mimic_benchmark_v2.md) | Logistic regression, XGBoost and MAFNet on the same observations and folds; why XGBoost was carried forward |
| [eICU external evaluation](eicu_external_v2.md) | Handoff: what is frozen and rehearsed, what blocks the scored run, and the command to run |
| [Reproducibility record](reproducibility.md) | Every reported MIMIC number up to the medication experiment regenerated exactly from the published code |
| [Sample demo report](sample_demo_report.md) | Synthetic CPU demo output from a passing CI run; not clinical results |

## Protocols and specifications

The two protocols are hash-frozen: their runners refuse to start if a protocol
file changes.

| Document | Summary |
|---|---|
| [Evaluation protocol](evaluation_protocol.md) | Splits, what each split is used for, metrics and uncertainty |
| [Shared-input spec v1](eicu_shared_inputs_v1.md) | The MIMIC-IV to eICU input mapping, timing rules, exclusions and demo coverage |
| [Shared-input benchmark protocol](mimic_benchmark_v2_protocol.md) | Folds, models, metrics and the decision rule, fixed before fitting |
| [eICU external protocol](eicu_external_v2_protocol.md) | Release checks, demo-patient separation, cohort, metrics and disclosure rules for the scored run |

## Methods and reference

| Document | Summary |
|---|---|
| [Leakage checklist](leakage_checklist.md) | Rules every result is checked against |
| [Data contract](data_contract.md) | Expected data layout and pipeline outputs |
| [MAFNet branch features](mafnet_branch_features.md) | Which columns may enter MAFNet's static and aggregate branches |
| [Feature dictionary](feature_dictionary.csv) | Source, time window and leakage risk of each feature family |
| [Synthetic demo](demo.md) | Running the pipeline on a CPU with generated data |
| [Original course pipeline](course_pipeline.md) | The pre-audit pipeline and its results, kept for the record |
| [References](references.md) | Papers and tools the methods draw on |
