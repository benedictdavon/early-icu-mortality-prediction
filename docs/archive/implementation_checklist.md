# ICU Mortality Project: Implementation Roadmap and Coding Checklist

This checklist tracks implementation status against the improvement strategy. The later bedside, trajectory and medication experiments are documented in [`bedside_benchmark.md`](../bedside_benchmark.md) and [`cohort_admission_reason.md`](../cohort_admission_reason.md).

Checkbox key: `[x]` implemented and tested in the repository; `[ ]` not implemented. Notes say when something is implemented but not run by `python -m pipeline run --profile full`. Status reflects the latest full run, `corrected_001`: 16,651 ICU stays, 18.18% mortality, split 9,990 / 3,330 / 3,331.

---

# Global implementation rules

## Data safety

- Do not commit raw MIMIC data.
- Do not commit processed patient-level CSVs.
- Do not commit row-level predictions.
- Do not commit model artifacts containing restricted metadata.
- Do not commit subject identifiers, stay identifiers, or admission identifiers in public artifacts.
- Synthetic fixtures are allowed.
- Aggregate reports and plots are allowed.

## Leakage rules

- All feature values must be available by the 6-hour prediction time (ICU admission + 6 hours).
- Labels come from the index admission's in-hospital death flag.
- Thresholds must be selected on validation data only.
- Calibration must be fit on validation data only.
- Model selection must be frozen on validation data before any test scoring.
- Test data must be used only for final reporting.
- Imputers, scalers, encoders, and feature selectors must be fit on training data only.
- Cross-validation meta-models must use out-of-fold predictions only.

## Coding style

Modular layout in use:

```text
pipeline/
src/
  data/
  features/
  feature_extraction/
  preprocessing/
  models/
  training/
  evaluation/
  experiments/
configs/
tools/
tests/
docs/
```

Every experiment should have:

```text
config file
random seed
input feature set name
split name
model name
validation metrics
test metrics
threshold policy
calibration status
```

---

# Repository structure and configuration

## Goal

Create the project structure needed for reproducible experiments.

## Files

```text
src/config.py
src/utils/io.py
src/utils/seed.py
src/utils/logging.py
src/data/schema.py
configs/base.yaml
configs/paths.example.yaml
configs/pipeline/demo.yaml
configs/pipeline/full.yaml
```

## Implementation checklist

- [x] Create a central config loader.
- [x] Add project root discovery.
- [x] Add controlled random seeding for:
  - [x] Python `random`
  - [x] NumPy
  - [x] PyTorch
  - [x] XGBoost/LightGBM/CatBoost where applicable
- [x] Add output directory naming:
  - [x] date
  - [x] experiment name
  - [x] model name
  - [x] split name
  - [x] seed
- [x] Add a `paths.example.yaml` file with placeholders only.
- [x] Ensure actual local data paths are ignored by git.
- [x] Add `.gitignore` entries for:
  - [x] raw data
  - [x] processed patient-level data
  - [x] model checkpoints
  - [x] prediction files
  - [x] local configs containing restricted paths
- [ ] `docs/reproducibility.md` (not written; reproduction steps live in the README and `docs/demo.md`).

## Done criteria

- The repo can load config without requiring restricted data.
- Running a dry-run experiment creates a structured output directory.
- No restricted paths or files are committed.

---

# Pipeline orchestration

## Goal

Run the whole benchmark from one command, with resumable, hash-checked stages.

## Files

```text
pipeline/
configs/pipeline/demo.yaml
configs/pipeline/full.yaml
scripts/run_overnight_training.sh
scripts/run_overnight_training.ps1
tools/make_synthetic_mimic.py
Dockerfile
.github/workflows/ci.yml
tests/test_pipeline_orchestrator.py
tests/test_synthetic_demo.py
```

## Implementation checklist

- [x] `python -m pipeline run --profile {demo,full}` with `--run-dir`, `--from-stage`, `--only`, `--set`, `--dry-run`.
- [x] 11 stages: cohort, features, events, storetime_report, split_manifest, validate_inputs, train_suite, train_xgboost, train_benchmark, evaluate, report.
- [x] Each stage runs as a fresh subprocess and writes a record with input and output sha256 hashes.
- [x] A changed input or parameter reruns that stage and every stage after it.
- [x] CUDA check and pytest preflight in the full profile.
- [x] Overnight scripts are thin wrappers over the orchestrator.
- [x] Seeded synthetic MIMIC-shaped generator for a CPU demo.
- [x] Docker image that runs the demo.
- [x] CI workflow that runs pytest, the generator and the demo (not yet run on GitHub).

## Done criteria

- The full profile completes on restricted data (done: `corrected_001`, all 11 stages).
- The demo profile completes on synthetic data locally and in Docker (done).

---

# Leakage-safe split and baseline rerun

## Goal

Run the baseline with a leakage-safe split and fixed threshold selection.

## Files

```text
src/data/splitting.py
src/data/split_manifest.py
tools/make_split_manifest.py
tools/validate_corrected_inputs.py
src/evaluation/metrics.py
src/evaluation/thresholds.py
src/evaluation/bootstrap.py
src/experiments/run_model_suite.py
tests/test_data_splitting.py
tests/test_split_manifest.py
tests/test_threshold_selection.py
tests/test_metrics_bootstrap.py
tests/test_validate_corrected_inputs.py
```

## Required implementation details

### Split function

Implemented:

```python
make_train_valid_test_split(
    labels,
    patient_ids=None,
    test_size=0.20,
    valid_size=0.20,
    stratify=True,
    group_by_patient=True,
    random_state=42,
)
```

Behavior:

- If `patient_ids` is provided, no patient can appear in more than one split.
- Stratification preserves mortality rate as closely as possible.
- Return row indices or internal keys; do not write identifiers to public reports.

`tools/make_split_manifest.py` writes this split once as a manifest keyed by `stay_id`, shared by every model, and every stage checks its sha256.

### Threshold function

Implemented:

```python
select_thresholds(y_valid, p_valid) -> dict
```

Policies: `high_sensitivity`, `balanced_f1`, `high_precision`, each with its rule and fallback flag.

### Metric function

Implemented:

```python
compute_binary_metrics(y_true, p_pred, threshold) -> dict
```

Return:

```text
auc_roc
average_precision
brier_score
accuracy
precision
recall
f1
specificity
npv
tn
fp
fn
tp
threshold
```

### Bootstrap confidence intervals

Implemented:

```python
bootstrap_metric_ci(y_true, p_pred, metric_fn, n_boot=1000, seed=42)
paired_bootstrap_metric_difference(y_true, p_a, p_b, metric_name=..., n_boot=..., seed=...)
```

Rules:

- Sample rows with replacement (by subject when a subject has more than one stay).
- Skip bootstrap samples containing only one class for AUC.
- Report 2.5th and 97.5th percentiles.

## Implementation checklist

- [x] Build stratified, patient-grouped split.
- [x] Write one shared split manifest and verify its hash at every stage.
- [x] Verify no overlap between split IDs.
- [x] Validate cohort, features, events and manifest against each other before training.
- [x] Train baseline logistic regression.
- [x] Train baseline random forest.
- [x] Train baseline XGBoost.
- [x] Select thresholds on validation.
- [x] Apply fixed thresholds to test.
- [x] Compute all metrics.
- [x] ROC and PR curve helpers (`src/evaluation/plots.py`; not generated by the pipeline).
- [x] Generate calibration plot (per model in the suite).
- [x] Save aggregate JSON/CSV reports.
- [x] Do not save row-level predictions to public folder.

## Tests

- [x] `test_no_patient_overlap_between_splits`
- [x] `test_threshold_selection_uses_validation_not_test`
- [x] `test_selected_thresholds_are_applied_unchanged_to_test`
- [x] `test_metrics_confusion_matrix_consistency`
- [x] `test_bootstrap_ci_shape`
- [x] `test_paired_bootstrap_metric_difference_schema`

## Done criteria

- Baseline report generated (`model_suite/model_comparison_table.csv`).
- Leakage-fixed XGBoost: test AUROC 0.7950, AP 0.4857.
- Threshold leakage is fixed.
- All split and baseline tests pass.

---

# Cohort, label and availability fixes

## Goal

Anchor the cohort, labels and every feature to what is known at the 6-hour prediction time.

## Files

```text
src/cohort_selection.py
src/feature_extraction/labels.py
src/feature_extraction/observation_eligibility.py
src/feature_extraction/labs.py
src/temperature_units.py
tools/build_first6h_events.py
tools/report_storetime_availability.py
tests/test_cohort_eligibility.py
tests/test_mortality_labels.py
tests/test_observation_availability.py
tests/test_temporal_events_availability.py
tests/test_prior_history.py
tests/test_temperature_units.py
```

## Implementation checklist

- [x] Choose the first ICU stay per patient before eligibility filtering.
- [x] Keep only stays alive and in the ICU at the 6-hour prediction time.
- [x] Take the label from the index admission's in-hospital death flag.
- [x] Count lab results only once stored (`storetime`).
- [x] Convert temperatures to Celsius.
- [x] Build diagnosis history from earlier admissions only.
- [x] Report result availability per run (`storetime_availability/`).

## Done criteria

- Cohort flow: 21,347 ICU stays loaded; 4,031 repeat stays, 5 without charted records, 512 discharged before 6 h and 148 deaths before 6 h excluded; 16,651 stays remain.
- All label rows reconcile to the index admission flag.

---

# Feature provenance and leakage fixtures

## Goal

Create transparent documentation for every feature and automated tests proving that feature generation respects the first-6-hour window.

## Files

```text
src/features/provenance.py
docs/feature_dictionary.csv
docs/leakage_checklist.md
tests/fixtures/
tests/test_temporal_window.py
tests/test_feature_provenance.py
tests/test_leakage_guards.py
```

## Feature dictionary schema

Columns:

```text
feature_name
feature_group
source_table
source_variable
time_window_start
time_window_end
aggregation
clinical_rationale
missingness_handling
is_binary
is_missingness_indicator
leakage_risk
allowed_for_model
notes
```

## Implementation checklist

- [x] Create a feature registry table (`src/features/provenance.py`).
- [x] Register existing demographic features.
- [x] Register existing vital features.
- [x] Register existing lab features.
- [x] Register prior diagnosis features.
- [x] Register derived clinical features.
- [x] Add leakage-risk labels:
  - [x] low
  - [x] medium
  - [x] high
  - [x] excluded
- [x] Write feature dictionary export function.
- [x] Create synthetic patient with events before 6h and after 6h.
- [x] Test that post-6h events are excluded.
- [x] Test that boundary timestamp at exactly 6h follows the chosen rule consistently.
- [x] Test that death/discharge proxy columns are excluded.

## Done criteria

- Feature dictionary exists and is automatically checked.
- Synthetic fixture tests pass.
- No feature lacks provenance metadata.

---

# Expanded feature engineering

## Goal

Add stronger first-6-hour feature signal for tabular models and MAFNet aggregate branch.

## Files

```text
src/features/time_bins.py
src/features/trajectory.py
src/features/measurement_process.py
src/features/organ_dysfunction.py
src/features/interactions.py
src/feature_extraction/expanded_features.py
configs/features_expanded.yaml
tests/test_expanded_feature_builders.py
tests/test_expanded_feature_pipeline.py
```

## Required feature additions

### Time-bin features

- [x] Hourly features for tabular models:
  - [x] mean
  - [x] min
  - [x] max
  - [x] last
  - [x] observed flag
  - [x] measurement count
- [x] 15-minute tensor features for MAFNet:
  - [x] last
  - [x] min
  - [x] max
  - [x] mask
  - [x] delta
  - [x] count

### Trajectory features

- [x] first observed value
- [x] last observed value
- [x] last minus first
- [x] percent change
- [x] first 2h mean
- [x] last 2h mean
- [x] last 2h minus first 2h
- [x] slope over observed values
- [x] deterioration flag
- [x] recovery flag

### Instability features

- [x] range
- [x] standard deviation
- [x] coefficient of variation
- [x] number of abnormal bins
- [x] longest consecutive abnormal run
- [x] worst recent value

### Measurement-process features

- [x] measured flag
- [x] measurement count
- [x] time to first measurement
- [x] time since last measurement at 6h
- [x] panel missing count
- [x] total lab count
- [x] total vital count
- [x] total chart event count if available

### Organ dysfunction proxy features

- [x] cardiovascular dysfunction proxy
- [x] respiratory dysfunction proxy
- [x] renal dysfunction proxy
- [x] hepatic/coagulation dysfunction proxy
- [x] inflammation/sepsis proxy
- [x] comorbidity burden proxy

### Interaction features

- [x] age × diagnosis burden
- [x] age × shock index
- [x] lactate × hypotension
- [x] RR × SpO2
- [x] creatinine × urine output if urine output exists
- [x] bilirubin × INR
- [x] platelets × INR
- [x] SIRS × lactate
- [x] critical value count × missing lab count

## Done criteria

- [x] Expanded features can be generated from the same cohort.
- [x] Feature dictionary includes all new features.
- [x] XGBoost can train on expanded features.
- [x] Baseline vs expanded ablation: no gain (test AP 0.4590 expanded vs 0.4673 baseline).
- [ ] Per-feature-group ablation report.

---

# Stronger tabular model suite

## Goal

Establish a stronger non-neural comparison set.

## Files

```text
src/models/base/
src/models/tabular/logistic.py
src/models/tabular/random_forest.py
src/models/tabular/extra_trees.py
src/models/tabular/xgboost_model.py
src/models/tabular/lightgbm_model.py
src/models/tabular/catboost_model.py
src/models/tabular/ebm_model.py
src/experiments/run_model_suite.py
configs/models/logistic.yaml
configs/models/random_forest.yaml
configs/models/extra_trees.yaml
configs/models/xgboost.yaml
configs/models/lightgbm.yaml
configs/models/catboost.yaml
configs/models/ebm.yaml
tests/test_model_suite.py
```

## Common model interface

Implemented:

```python
class BaseRiskModel:
    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        ...

    def predict_proba(self, X):
        ...

    def save(self, path):
        ...

    @classmethod
    def load(cls, path):
        ...
```

## Implementation checklist

- [x] Wrap logistic regression.
- [x] Wrap random forest.
- [x] Wrap ExtraTrees.
- [x] Wrap XGBoost.
- [x] Wrap LightGBM.
- [x] Wrap CatBoost (optional backend; skipped in `corrected_001` because `catboost` was not installed).
- [x] Add EBM if dependency is available (skipped in `corrected_001` because `interpret` was not installed).
- [x] Add randomized hyperparameter search (disabled in the full profile).
- [x] Train-only feature selection (`none`, `xgboost`, `logistic`; full profile uses XGBoost, at most 150).
- [x] Use validation set for early stopping where applicable.
- [x] Compute identical metrics for every model.
- [x] Save aggregate comparison table.

## Done criteria

- Model suite runs from one command (`train_suite` stage).
- All models use the same split manifest.
- Output table includes AUC, AP, Brier, threshold metrics, and bootstrap CIs (200 resamples).
- Latest run: 5 completed, 2 skipped, 0 failed; tree models within 0.015 AP (XGBoost 0.4857, random forest 0.4740, ExtraTrees 0.4716, LightGBM 0.4714); logistic regression 0.4355.

---

# MAFNet temporal tensors

## Goal

Create the data tensors needed by ICU6H-MAFNet.

## Files

```text
src/data/temporal_dataset.py
src/data/branch_features.py
src/features/temporal_tensor_builder.py
src/features/temporal_channels.py
configs/mafnet.yaml
tests/test_temporal_tensor_builder.py
tests/test_temporal_dataset.py
tests/test_mafnet_branch_features.py
```

## Tensor specification

```text
x_temporal:     [B, 24, 43]
mask_temporal:  [B, 24, 43]
delta_temporal: [B, 24, 43]
count_temporal: [B, 24, 43]
x_static:       [B, S]
x_aggregate:    [B, A]
y:              [B]
```

## Temporal channel list

### Vitals: 21 channels

```text
heart_rate_last
heart_rate_min
heart_rate_max
respiratory_rate_last
respiratory_rate_min
respiratory_rate_max
sbp_last
sbp_min
sbp_max
dbp_last
dbp_min
dbp_max
map_last
map_min
map_max
temperature_last
temperature_min
temperature_max
spo2_last
spo2_min
spo2_max
```

### Labs: 17 channels

```text
wbc_last
hemoglobin_last
hematocrit_last
platelets_last
sodium_last
potassium_last
creatinine_last
bun_last
glucose_last
bilirubin_last
alkaline_phosphatase_last
alt_last
ast_last
inr_last
lactate_last
bicarbonate_last
anion_gap_last
```

### Derived: 5 channels

```text
shock_index_bin
hypotension_flag_bin
hypoxemia_flag_bin
sirs_count_bin
critical_value_count_bin
```

## Implementation checklist

- [x] Build 15-minute bins.
- [x] Compute per-bin values.
- [x] Compute masks.
- [x] Compute deltas per channel.
- [x] Compute counts per channel.
- [x] Fit temporal normalizer on training observed values only.
- [x] Apply same normalizer to validation/test.
- [x] Clip standardized values to [-5, 5].
- [x] Store missing standardized values as 0.0.
- [x] Log-transform deltas and counts.
- [x] Exclude raw timestamp columns from the aggregate branch.
- [x] Add tests for a tiny synthetic patient with known expected tensor values.

## Done criteria

- Dataset returns PyTorch-ready tensors.
- Validation/test normalizers are not fit on validation/test.
- Unit tests verify mask, delta, and count logic.

---

# ICU6H-MAFNet implementation

## Goal

Build the custom missingness-aware temporal fusion model.

## Files

```text
src/models/mafnet/model.py
src/training/losses.py
src/training/train_mafnet.py
src/training/callbacks.py
src/evaluation/mafnet_eval.py
configs/mafnet.yaml
tests/test_mafnet_forward.py
tests/test_mafnet_loss.py
tests/test_mafnet_input_decay.py
tests/test_mafnet_causal_forecast.py
tests/test_mafnet_training.py
```

## Architecture modules

- [x] `MissingnessAwareTemporalEncoder`
- [x] `StaticEncoder`
- [x] `AggregateEncoder`
- [x] `GatedFusion`
- [x] `MortalityClassifier`
- [x] `TemporalReconstructionHead`
- [x] `MeasurementForecastHead`

## Forward pass output

Return:

```python
{
    "mortality_logit": mortality_logit,
    "x_recon": x_recon,
    "mask_next_logit": mask_next_logit,
    "gate_weights": gate_weights,
    "temporal_attention": temporal_attention
}
```

## Training stages

### Stage 1: pretraining

- [x] Train temporal encoder and auxiliary heads.
- [x] Randomly hide 15% of observed values.
- [x] Use reconstruction + mask forecast loss.
- [x] Use training split only.
- [x] Save checkpoint locally, not in public repo.

### Stage 2: supervised fine-tuning

- [x] Load pretrained temporal encoder.
- [x] Train full model.
- [x] Use weighted BCE for mortality (`pos_weight = sqrt(n_neg / n_pos)` from the training split, ≈ 2.12 for `corrected_001`).
- [x] Keep auxiliary losses active with small weights.
- [x] Early stop on validation average precision.
- [x] Save aggregate training curves.

## Done criteria

- One batch forward pass works.
- One epoch over synthetic data works.
- Full training runs without NaNs.
- Validation predictions are produced.
- Test predictions are produced only after selection is frozen.

---

# Calibration and threshold policy

## Goal

Turn model logits into usable calibrated risk scores and validation-selected threshold policies.

## Files

```text
src/evaluation/calibration.py
src/evaluation/thresholds.py
src/evaluation/plots.py
tests/test_calibration.py
tests/test_evaluation_plots.py
```

## Implementation checklist

- [x] Fit Platt scaling on validation logits only.
- [x] Optionally add isotonic calibration as ablation.
- [x] Apply calibration to validation and test probabilities.
- [x] Select three thresholds using validation probabilities:
  - [x] high sensitivity
  - [x] balanced F1
  - [x] high precision
- [x] Apply fixed thresholds to test.
- [x] Plot calibration curve.
- [x] Compute Brier score.
- [x] Compute ECE.
- [x] Save per-model threshold reports (`<model>/threshold_policy_report.json`).
- [ ] Standalone calibration and threshold-policy reports (`reports/` is not created).

## Done criteria

- Calibration code does not access test labels during fitting.
- Threshold code does not access test labels during selection.
- Calibration and threshold tests pass.

---

# Corrected benchmark, ablations and ensembling

## Goal

Prove which parts of MAFNet matter, compare it fairly with boosted trees, and test whether it adds complementary signal.

## Files

```text
src/experiments/run_corrected_benchmark.py
src/evaluation/selection.py
src/evaluation/benchmark.py
src/experiments/run_mafnet_ablations.py
src/models/stacking.py
src/experiments/run_stacking.py
tests/test_corrected_benchmark.py
tests/test_selection_protocol.py
tests/test_mafnet_ablations.py
tests/test_stacking_oof.py
tests/test_ensembles.py
```

## Corrected benchmark

- [x] MAFNet-S, MAFNet-T+S, MAFNet-Full and LightGBM over seeds 1, 2, 3.
- [x] Validation-only selection by AP, then AUROC, frozen in `selection.json` before test scoring.
- [x] sha256 check of `selection.json` between the two phases.
- [x] Paired bootstrap (1,000 resamples) on AP, AUROC and Brier, with a seed-variance flag.
- [x] Report labelled `exploratory`.

Result (test, mean across seeds): MAFNet-T+S AP 0.4857, LightGBM 0.4829, MAFNet-Full 0.4816, MAFNet-S 0.2733. MAFNet-T+S − MAFNet-S = +0.222 AP (95% CI 0.184 to 0.262); MAFNet-Full − MAFNet-T+S = −0.005 AP, within seed variance.

## MAFNet component ablations

- [x] `MAFNet-T+S`: temporal + static (in the benchmark).
- [x] `MAFNet-T+S+A`: full model (in the benchmark).
- [x] `MAFNet-S`: static only (in the benchmark).
- [x] `MAFNet-T`: temporal branch only (in `run_mafnet_ablations.py`; not run on `corrected_001`).
- [x] `NoDecay`, `NoTransformer`, `NoAux`, `NoGate`, `NoPretrain` (in `run_mafnet_ablations.py`; not run on `corrected_001`).
- [x] `XGB+MAFNet`: average calibrated probabilities (in `src/models/stacking.py`; not run on `corrected_001`).
- [x] `Stacked`: OOF logistic meta-learner (in `src/models/stacking.py`; not run on `corrected_001`).

## Done criteria

- [x] Variant table generated with seed ranges.
- [x] Best single model identified on validation (MAFNet-T+S seed 2).
- [ ] Best ensemble identified.
- [x] Stacking uses out-of-fold predictions only.
- [x] Test set remains locked until selection is frozen.

---

# Subgroup and robustness reports

## Goal

Evaluate whether performance is stable across clinically meaningful subgroups and random seeds.

## Files

```text
src/evaluation/subgroups.py
src/evaluation/robustness.py
tests/test_subgroups.py
```

## Subgroups (implemented in `subgroups.py`)

- [x] Age: `<50`, `50-64`, `65-79`, `80+`
- [x] Sex
- [x] Major diagnosis group
- [x] Lactate measured vs not measured
- [x] High vs low missingness
- [x] Measurement intensity quartile
- [x] ICU unit type if available
- [x] Ventilation status if available

## Metrics per subgroup (implemented)

- [x] n
- [x] mortality rate
- [x] AUC-ROC
- [x] average precision
- [x] Brier score
- [x] calibration slope
- [x] calibration intercept
- [x] recall at screening threshold
- [x] precision at screening threshold
- [x] specificity at screening threshold

## Done criteria

- [x] Small subgroups are flagged.
- [ ] Subgroup report generated for the current models (the pipeline does not run it).
- [x] Seed stability: 3 seeds in the corrected benchmark.

---

# Final documentation and portfolio polish

## Goal

Make the repository understandable to recruiters, engineers, and ML researchers without exposing restricted data.

## Files

```text
README.md
MODEL_CARD.md
docs/results_summary.md
docs/evaluation_protocol.md
docs/leakage_checklist.md
docs/feature_dictionary.csv
docs/demo.md
report/REPORT.md
```

Not written: `docs/datasheet.md`, `docs/threshold_policy.md`, `docs/tripod_ai_checklist.md`, `docs/probast_ai_notes.md`, `reports/final_model_report.md`.

## README structure

- [x] Project summary.
- [x] Prediction time, patient population and mortality outcome.
- [x] Data privacy note.
- [x] Cohort definition.
- [x] First-6-hour observation window.
- [x] Models compared.
- [x] Custom MAFNet architecture summary.
- [x] Evaluation protocol.
- [x] Main results.
- [x] Calibration and threshold policy.
- [x] Subgroup analysis (utilities described; no results).
- [x] Leakage prevention.
- [x] Reproducibility instructions.
- [x] Limitations.
- [x] Non-clinical-deployment disclaimer.

## Final report plots

Plot helpers exist in `src/evaluation/plots.py` and are tested. The full run writes calibration curves and MAFNet training curves; the others are not generated by the pipeline.

- [x] ROC curve (helper).
- [x] PR curve (helper).
- [x] Calibration curve (generated per model).
- [x] Threshold tradeoff curve (helper).
- [x] Confusion matrix at three thresholds (helper).
- [x] Feature importance bar chart (helper).
- [x] MAFNet temporal attention plot (helper; synthetic example only).
- [x] Subgroup performance plot (helper).
- [x] Ablation bar chart (helper).

## Done criteria

- Final public repo contains only safe artifacts.
- Documentation explains the project clearly.
- Results are not overclaimed and are labelled exploratory.
- The project reads as an applied clinical ML engineering project.
- Each reported experiment identifies its cohort, feature set and evaluation partition.

---

# Suggested implementation order summary

```text
0. Repo/config safety                         done
1. Split + baseline metrics + threshold fix   done
2. Cohort, label and availability fixes       done
3. Feature provenance + leakage tests         done
4. Expanded feature engineering               done (no gain over baseline)
5. Stronger tabular model suite               done (CatBoost/EBM optional)
6. MAFNet tensor builder                      done
7. MAFNet model implementation                done
8. Calibration + threshold policy             done
9. Corrected benchmark                        done
10. Component ablations + ensembling          code done, not run
11. Subgroup + robustness analysis            code done, not run
12. Pipeline orchestration, demo, Docker, CI  done (CI not yet run on GitHub)
13. Final docs and reports                    partly done
```
