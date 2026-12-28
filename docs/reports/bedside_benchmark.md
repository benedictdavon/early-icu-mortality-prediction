# Bedside and trajectory models

An ensemble with structured bedside assessments, admission context and extra labs
reached a test average precision (AP) of 0.64, against 0.50 for LightGBM on the
original six-hour features. Neurologic findings contributed the most. A follow-up with more detailed assessments reached 0.65, but the
additional gain is not statistically significant.

## Setup

- Cohort: the corrected cohort of 16,651 first ICU stays, alive and still in
  the ICU at hour six, with the same 9,990 / 3,330 / 3,331 patient split as the
  [corrected benchmark](corrected_benchmark.md).
- Outcome: death during the index hospital admission. AP is computed for
  that class.
- Selection: every choice of inputs, model and blend weights was made on
  validation patients. The test split was scored once, after the choice was
  written to disk.
- Inputs added:
  - Bedside measurements: GCS components, RASS, respiratory support settings,
    blood gases, extra chemistry and hematology, alternate blood-pressure
    readings, and positive-rate infusion starts.
  - Structured exam flags: pupil response, reflexes, command following,
    consciousness and oxygen delivery device.
  - Admission context: first ICU unit, admission type and source, and hours from
    hospital admission to ICU entry.

Every value must be charted inside the six-hour window and stored before the
cutoff. Identifiers, absolute times, later care units, discharge fields and
eventual infusion totals are never inputs. Vocabularies, cut points and feature
eligibility are learned from training patients only.

## Which inputs helped (validation)

LightGBM with fixed hyperparameters, averaged over seeds 1, 2 and 3, on the 3,330
validation patients:

| Inputs | AP | AUROC |
|---|---:|---:|
| Original six-hour channels plus four static features | 0.5265 | 0.8091 |
| + admission context | 0.5477 | 0.8234 |
| + bedside measurements, labs and infusions | 0.6137 | 0.8455 |
| + both | 0.6259 | 0.8525 |
| + both and structured exams | **0.6433** | **0.8545** |

To see what the final LightGBM relies on, I shuffled each feature group across
the validation patients five times. Shuffling the neurologic inputs
lowered AP by 0.249 and AUROC by 0.100. Shuffling admission context lowered AP
by 0.050, extra labs by 0.019 and respiratory support by 0.012. These numbers
show how much the trained model relies on each group. Because the groups
overlap, they do not add up, and the table above is the better measure of what
each group adds.

## Models and blend (validation)

| Model | AP | AUROC |
|---|---:|---:|
| MAFNet-T+S, best checkpoint from the corrected benchmark | 0.5052 | 0.7886 |
| Residual MLP, all inputs | 0.6288 | 0.8467 |
| XGBoost, all inputs | 0.6417 | 0.8533 |
| LightGBM, all inputs | 0.6433 | 0.8545 |
| LightGBM + XGBoost | 0.6443 | **0.8547** |
| + residual MLP | 0.6468 | 0.8545 |
| + MAFNet-T+S | **0.6479** | 0.8546 |

The residual MLP encodes each number against training-set quantile intervals,
adds missingness indicators and passes the result through two residual blocks
(the piecewise-linear encoding of
[Gorishniy et al., 2022](../methods/references.md#tabular-models)). It scored below the
boosted trees on its own but improved the blend.

The selected bedside ensemble averages probabilities with fixed weights:
25% LightGBM, 25% XGBoost, 35% residual MLP and 15% MAFNet-T+S. Selection ranked
candidates by AP, with AUROC as a tiebreaker.

## Follow-up: finer-grained assessments

The follow-up kept the cutoff, label and split, and tested more assessments and
finer timing. These included limb strength, graded command following, Braden
scale components, more labs, sedative infusion starts, breathing effort,
orientation, rhythm and charted history.

LightGBM, out-of-fold over three folds of the 9,990 training patients:

| Inputs | AP | AUROC |
|---|---:|---:|
| Bedside inputs above | 0.6006 | 0.8541 |
| + timing of existing bedside channels | 0.5991 | 0.8535 |
| + additional assessment, lab and infusion summaries | 0.6173 | 0.8612 |
| + those summaries and timing | 0.6159 | 0.8586 |
| + those summaries and structured chart indicators | **0.6177** | 0.8609 |

The timing features did not improve the model, while the extra assessments did.
With the inputs from the last row, training on 1,665, 3,330 and 6,660 patients
gave an AP of 0.568, 0.598 and 0.618, so more training patients would probably
still help.

A GRU over twelve half-hour bins plus static summaries reached 0.6279 AP on
validation, below the boosted trees. The selected trajectory hybrid gives
equal weight to the bedside ensemble and to new LightGBM, XGBoost and residual
MLP models trained on the extra assessments. It scored 0.6572 AP and 0.8617
AUROC on validation.

## Test results

3,331 test patients, 606 deaths (18.2%). Differences use 1,000 paired patient
bootstrap resamples; each patient has one stay.

| Model | AP | AUROC |
|---|---:|---:|
| Trajectory hybrid | **0.6501** | **0.8631** |
| Bedside ensemble | 0.6444 | 0.8615 |
| LightGBM on the original six-hour channels | 0.4981 | 0.8021 |
| MAFNet-T+S checkpoint | 0.4738 | 0.7803 |

This LightGBM baseline averages the predictions of three seeds on the six-hour
channels plus four static features. It is a different setup from the LightGBM in the
[corrected benchmark](corrected_benchmark.md), which scored 0.4829.

| Comparison | AP difference (95% CI) | AUROC difference (95% CI) |
|---|---|---|
| Bedside ensemble − LightGBM baseline | +0.146 (0.119 to 0.175) | +0.059 (0.048 to 0.072) |
| Bedside ensemble − MAFNet-T+S | +0.171 (0.139 to 0.204) | +0.081 (0.067 to 0.095) |
| Trajectory hybrid − bedside ensemble | +0.006 (−0.003 to 0.015) | +0.002 (−0.002 to 0.005) |

The improvement from bedside inputs is large and its interval is well above
zero. The trajectory hybrid's improvement is within the bootstrap noise.

## Calibration

Same test patients. Predicting the overall mortality rate for everyone would give
a Brier score of 0.149.

| Model | Brier score | Expected calibration error | Calibration slope | Mean predicted risk | Observed mortality |
|---|---:|---:|---:|---:|---:|
| Trajectory hybrid | 0.0995 | 0.019 | 1.03 | 16.8% | 18.2% |
| Bedside ensemble | 0.1007 | 0.020 | 1.10 | 17.3% | 18.2% |
| LightGBM on the original six-hour channels | 0.1202 | 0.019 | 0.88 | 18.0% | 18.2% |
| MAFNet-T+S (Platt-calibrated) | 0.1233 | 0.015 | 0.96 | 18.5% | 18.2% |

Both ensembles are well calibrated. A slope close to 1 means the predicted risks
are not systematically too extreme or too compressed, and the expected
calibration error is about two percentage points. They under-predict slightly overall (16.8% and 17.3% against 18.2%),
most in the 20–30% predicted-risk band, where observed mortality was about 30%.
The blends were not recalibrated after averaging.

The slope comes from a logistic regression of the outcome on the logit of the
predicted risk. Expected calibration error uses ten fixed-width bins. The
reliability curve in the [full report](../../report/REPORT.md#64-calibration) starts from ten equal-count bins
and merges neighbours until each holds at least 10 deaths and 10 survivors.

## Limits

Every patient in this extract was in a test split during earlier development,
so these results are exploratory. They need to be confirmed on new patients.

## Reproduce

These steps need the corrected pipeline's outputs (`python -m pipeline run
--profile full`), including the MAFNet checkpoint, calibrator and config. All
results above were reproduced exactly from commit `52d1982`
([record](reproducibility.md)).

```powershell
$raw = $env:ICU_DATA_DIR
$run = "results/corrected_001"          # the corrected pipeline's run directory
$benchmark = "$run/corrected_benchmark"
$out = "results/bedside"
$followup = "results/trajectory"

# Bedside ensemble
python src/experiments/run_bedside_benchmark.py prepare --data-dir $raw --output-dir $out
python tools/export_mafnet_validation.py --corrected-root . --processed-dir "$raw/processed" `
    --benchmark-dir $benchmark --config "$run/configs/mafnet.yaml" --output-dir $out --device cuda
python src/experiments/run_bedside_benchmark.py select --output-dir $out `
    --mafnet-validation "$out/mafnet_validation.csv" --neural --device cuda
python src/experiments/run_bedside_benchmark.py evaluate --output-dir $out --benchmark-dir $benchmark

# Trajectory follow-up
$runner = "src/experiments/run_trajectory_benchmark.py"
python $runner prepare --data-dir $raw --bedside-dir $out --output-dir $followup
python $runner cv --bedside-dir $out --output-dir $followup
python $runner learning-curve --bedside-dir $out --output-dir $followup
python $runner select --bedside-dir $out --output-dir $followup --device cuda
python $runner evaluate --bedside-dir $out --output-dir $followup --benchmark-dir $benchmark
```

For a trees-only run, skip the MAFNet export and drop `--neural`. Run directories
hold feature matrices and per-patient validation probabilities, so keep them
local.
