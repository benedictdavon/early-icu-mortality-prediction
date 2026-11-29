# Documentation

## Results

| Document | Summary |
|---|---|
| [Leakage audit](leakage_audit.md) | Eight defects in the original pipeline, how they were found, and how the scores changed after fixing them |
| [Corrected benchmark](results_summary.md) | MAFNet against LightGBM and the tabular suite on the corrected cohort (AP about 0.48) |
| [Bedside and trajectory models](bedside_benchmark.md) | Structured bedside assessments raise test AP to 0.64–0.65; calibration |
| [Medication experiment](medication_experiment.md) | Verified medication orders add a small gain; admission reason and cohort size could not be tested |
| [MAFNet](mafnet.md) | The custom missingness-aware temporal model |
| [Reproducibility record](reproducibility.md) | Every reported number regenerated exactly from the published code |

## Methods and reference

| Document | Summary |
|---|---|
| [Evaluation protocol](evaluation_protocol.md) | Splits, what each split is used for, metrics and uncertainty |
| [Leakage checklist](leakage_checklist.md) | Rules every result is checked against |
| [Data contract](data_contract.md) | Expected data layout and pipeline outputs |
| [MAFNet branch features](mafnet_branch_features.md) | Which columns may enter MAFNet's static and aggregate branches |
| [Feature dictionary](feature_dictionary.csv) | Source, time window and leakage risk of each feature family |
| [Synthetic demo](demo.md) | Running the pipeline on a CPU with generated data |
| [Original course pipeline](course_pipeline.md) | The pre-audit pipeline and its results, kept for the record |
| [References](references.md) | Papers and tools the methods draw on |
