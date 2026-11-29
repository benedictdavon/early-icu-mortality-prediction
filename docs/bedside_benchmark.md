# Bedside and trajectory models for six-hour ICU mortality

The validation-selected ensemble reached **0.6444 average precision (AP) and 0.8615 AUROC** on the corrected test partition. Among the feature groups tested by permutation, shuffling neurologic findings produced the largest drop in validation AP.

## What was compared

The November 2026 local repair, `corrected_001`, contains 16,651 first ICU stays. Patients were alive and still in the ICU at six hours. The label is death during the index hospital admission. The run reused the corrected 9,990 / 3,330 / 3,331 patient split. AP here means average precision for mortality, the project's single positive class. The older published benchmark used a different cohort, label pipeline and observation rules.

All rows below are from **validation**. The LightGBM ablations use the same hyperparameters and average the same three training seeds.

| Inputs or model | AP | AUROC |
|---|---:|---:|
| Repaired MAFNet-T+S checkpoint with highest validation AP | 0.5052 | 0.7886 |
| LightGBM, original event channels summarized over six hours plus four static features | 0.5265 | 0.8091 |
| Same LightGBM plus admission context | 0.5477 | 0.8234 |
| Same LightGBM plus additional bedside measurements, labs and infusion records | 0.6137 | 0.8455 |
| Same LightGBM with both additions | 0.6259 | 0.8525 |
| Same LightGBM with both additions and structured exams | 0.6433 | 0.8545 |
| XGBoost with all inputs | 0.6417 | 0.8533 |
| Residual MLP with all inputs | 0.6288 | 0.8467 |
| Equal blend of LightGBM and XGBoost | 0.6443 | **0.8547** |
| Boosted trees plus residual MLP | 0.6468 | 0.8545 |
| Boosted trees plus residual MLP and MAFNet-T+S | **0.6479** | 0.8546 |

The final model averages probabilities with fixed weights of 25% LightGBM, 25% XGBoost, 35% residual MLP and 15% MAFNet-T+S. Each new model family averages seeds 1, 2 and 3. The original MAFNet checkpoint is seed 2, selected from the corrected benchmark by validation AP. The replay reproduced its recorded validation AP and AUROC. Candidate selection used AP first and AUROC as a tiebreaker. The tree blend had the highest validation AUROC by 0.00015.

## Which measurements helped

The numeric additions include GCS components, RASS, respiratory support settings, blood gases, additional chemistry and hematology tests, and alternate blood-pressure measurements. The structured exam flags capture explicitly charted pupil responses, reflexes, command following, consciousness and oxygen delivery devices. Admission context includes the first ICU unit, admission type, source and hours from hospital admission to ICU entry.

In a diagnostic on the frozen full-feature LightGBM, jointly shuffling the neurologic inputs across validation patients reduced AP by **0.249** and AUROC by **0.100**. Shuffling admission context reduced AP by **0.050**, additional labs by **0.019**, and respiratory support by **0.012**. These are mean decreases across five permutations. Shuffling breaks relationships between groups, so these declines measure model reliance and cannot be added to predict a gain from training. The controlled feature ablations above directly measure the benefit of adding feature blocks.

The residual MLP encodes each observed number against training-set quantile intervals, adds explicit missingness indicators and passes the resulting vector through two residual blocks. Checkpoints use validation AP. Its individual AP trailed the boosted trees, but combining its predictions with theirs improved validation AP. [Numerical feature encoding method](https://papers.nips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html)

## Frozen test result

The 3,331 test patients included 606 deaths (18.19%). Model selection was written to disk before scoring the winner. The confidence intervals below use 1,000 paired patient bootstrap samples. There is one stay per patient.

| Model | Test AP | Test AUROC | Winner minus comparator, AP (95% interval) | Winner minus comparator, AUROC (95% interval) |
|---|---:|---:|---:|---:|
| Selected ensemble | **0.6444** | **0.8615** | | |
| New LightGBM baseline using original measurement channels | 0.4981 | 0.8021 | +0.1462 [0.1195, 0.1749] | +0.0593 [0.0480, 0.0719] |
| Repaired MAFNet-T+S, validation-selected checkpoint | 0.4738 | 0.7803 | +0.1706 [0.1390, 0.2037] | +0.0812 [0.0675, 0.0955] |

The prior repaired benchmark reported mean test AP 0.4857 and AUROC 0.7852 across its three MAFNet-T+S seeds. The paired comparison above uses the single checkpoint included in the ensemble. Patients in this cohort appeared in test partitions examined during earlier development. These results describe an exploratory within-cohort improvement. Independent patients are needed to estimate generalization.

## Calibration

The same 3,331 test patients. Predicting the overall mortality rate for every
patient would give a Brier score of 0.149.

| Model | Brier score | Expected calibration error | Calibration slope | Mean predicted risk | Observed mortality |
|---|---:|---:|---:|---:|---:|
| Trajectory hybrid | 0.0995 | 0.019 | 1.03 | 16.8% | 18.2% |
| Bedside ensemble | 0.1007 | 0.020 | 1.10 | 17.3% | 18.2% |
| LightGBM on the original measurement channels | 0.1202 | 0.019 | 0.88 | 18.0% | 18.2% |
| MAFNet-T+S (Platt-calibrated) | 0.1233 | 0.015 | 0.96 | 18.5% | 18.2% |

The ensembles are well calibrated. Calibration slopes near 1 mean their risk
estimates are neither too extreme nor too compressed, and the expected
calibration error is about two percentage points. Both ensembles slightly
under-predict overall (16.8% and 17.3% mean predicted risk against 18.2%
observed). The gap is largest for patients predicted at 20-30% risk, where
observed mortality was about 30%. The ensembles average probabilities with fixed
weights and were not recalibrated afterwards.

Slopes come from a logistic regression of the outcome on the logit of the
predicted risk. Expected calibration error uses ten fixed-width risk bins. The
reliability curve in `test_metrics.json` uses ten equal-count bins of 333 patients
each, and no published bin describes fewer than ten patients.

## Reproduce the run

Start with the authorized raw tables and the processed artifacts from the corrected pipeline (`python -m pipeline run --profile full`), including its split manifest and observation rules. `ICU_CORRECTED_ROOT` is this checkout. The MAFNet replay also needs that run's checkpoint, calibrator and config. These results were reproduced exactly from commit `18d3288`; see the [reproducibility record](reproducibility.md). The PowerShell commands use empty output directories. For a completed run, use its existing artifacts or choose new output paths.

```powershell
$raw = $env:ICU_DATA_DIR
$corrected = $env:ICU_CORRECTED_ROOT
$run = Join-Path $corrected "results/corrected_001"
$benchmark = Join-Path $run "corrected_benchmark"
$out = "results/bedside"

python src/experiments/run_bedside_benchmark.py prepare --data-dir $raw --output-dir $out
python tools/export_mafnet_validation.py --corrected-root $corrected --processed-dir "$raw/processed" --benchmark-dir $benchmark --config "$run/configs/mafnet.yaml" --output-dir $out --device cuda
python src/experiments/run_bedside_benchmark.py select --output-dir $out --mafnet-validation "$out/mafnet_validation.csv" --neural --device cuda
python src/experiments/run_bedside_benchmark.py evaluate --output-dir $out --benchmark-dir $benchmark
```

The run used Python 3.10.19, pandas 2.3.3, scikit-learn 1.7.2, LightGBM 4.7.0, XGBoost 3.2.0, PyTorch 2.7.1 and PyArrow 25.0.1. For a standalone tree experiment, run `prepare`, then `select` and `evaluate` with just `--output-dir`. Adding `--neural` to selection includes the residual MLP.

The extractor enforces the corrected six-hour observation and storage-time rules before computing summaries. It reads positive-rate infusion starts with an in-window start and a recorded storage time between the start and the cutoff. Exams use a closed vocabulary. An absent flag means the corresponding state was not documented in the eligible records. Absolute times, identifiers, later care units, discharge fields and eventual infusion totals are excluded from model inputs. The training patients determine the categorical vocabularies, numerical cut points and feature eligibility. [MIMIC-IV chart events](https://mimic.mit.edu/docs/iv/modules/icu/chartevents.html)

The run directory contains the fitted models, frozen `selection.json` and aggregate `test_metrics.json`. Keep the directory private because it also contains the feature matrix and per-patient validation probabilities.

## Follow-up experiment

The next experiment kept the six-hour cutoff, mortality label and patient partitions from the first study. It compared additional clinical assessments with finer timing and a custom recurrent backbone. The extractor maps a fixed list of charted states to indicator columns. The training fold determines which columns vary and can enter the model. The added measurements included limb strength, graded command following, Braden components, additional labs and documented sedative infusion starts. A further block included breathing effort, orientation, rhythm and charted medical history.

| LightGBM feature comparison | Pooled training-fold AP | Pooled training-fold AUROC |
|---|---:|---:|
| Prior bedside inputs | 0.6006 | 0.8541 |
| Prior inputs plus timing of existing numeric bedside channels | 0.5991 | 0.8535 |
| Prior inputs plus summaries of additional assessments, labs and infusion starts | 0.6173 | 0.8612 |
| Additional summaries and timing across channels | 0.6159 | 0.8586 |
| Additional summaries and structured chart indicators | 0.6177 | 0.8609 |

Each row used identical stratified three-fold partitions of the original 9,990 training patients, the same model seed and the same hyperparameters. Each patient contributed one out-of-fold prediction per feature set. With the last row's inputs, increasing the number of training patients per fit from 1,665 to 3,330 to 6,660 raised AP from 0.5675 to 0.5980 to 0.6177 and AUROC from 0.8354 to 0.8532 to 0.8609. Each comparison evaluated the same patients.

On the original validation partition, the GRU combining 12 half-hour bins with static summaries scored 0.6279 AP and 0.8490 AUROC. The selected ensemble gives equal weight to the earlier frozen ensemble and three new predictors trained on assessment summaries and structured chart indicators: LightGBM, XGBoost and the residual MLP. Selection ranked by validation AP among candidates that matched or exceeded both previous validation metrics. The selected candidate scored 0.6572 AP and 0.8617 AUROC on validation.

| Same 3,331 test patients | AP | AUROC |
|---|---:|---:|
| Prior frozen ensemble | 0.6444 | 0.8615 |
| New frozen ensemble | 0.6501 | 0.8631 |
| Paired difference (95% bootstrap interval) | +0.0057 [−0.0031, +0.0154] | +0.0016 [−0.0019, +0.0053] |

Both intervals span zero. The test comparison is exploratory because earlier rounds examined this cohort. A larger authorized training cohort and a fresh patient holdout would test the improvement more directly.

To reproduce this follow-up, use the bedside output and corrected benchmark from the commands above. The bedside directory must contain the original selection, model artifacts and exported MAFNet validation probabilities.

```powershell
$followup = "results/trajectory"
$runner = "src/experiments/run_trajectory_benchmark.py"
python $runner prepare --data-dir $raw --bedside-dir $out --output-dir $followup
python $runner cv --bedside-dir $out --output-dir $followup
python $runner learning-curve --bedside-dir $out --output-dir $followup
python $runner select --bedside-dir $out --output-dir $followup --device cuda
python $runner evaluate --bedside-dir $out --output-dir $followup --benchmark-dir $benchmark
```

The [medication experiment](cohort_admission_reason.md#medication-orders-and-cohort-sensitivity) uses the four-component trajectory hybrid as its comparator.
