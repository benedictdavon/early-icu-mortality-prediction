# MIMIC-only benchmark under shared-input spec v2: comparison protocol

Written and hashed on 2026-11-29, before any model in this benchmark was fitted
or scored. The runner records this file's SHA-256 (LF-normalized) in every result
file and refuses to run if the file changes. Results are reported in
[`shared_input_benchmark.md`](reports/shared_input_benchmark.md).

## Inputs

- **Spec:** [`configs/external/eicu_shared_inputs_v2.yaml`](../configs/external/eicu_shared_inputs_v2.yaml).
  v2 is v1 with lactate removed from both sources (owner decision, reason recorded
  in the spec). The turnaround table and every other rule are unchanged.
- **Profiles:**

  | Profile | Static | Temporal channels | Tabular columns | Temporal grid |
  |---|---|---|---|---|
  | `primary` | 3 | 20 Tier 1 + 23 labs | 264 | 24 × 43 |
  | `tier1_sensitivity` | 3 | 20 Tier 1 | 126 | 24 × 20 |

  The runner checks channel names and order against the spec, as well as shapes.
  The legacy MAFNet also had 43 channels, with different meanings.
- **One event table.** All three models read the same eligible-event table, built
  by `external.shared_inputs.mimic_events` (charted rows at charttime, labs at
  storetime, each available by minute 360), and the same static values from
  `mimic_static`.

## Populations and split roles

| Role | Patients | Use |
|---|---|---|
| Model comparison | 9,990 `train`-split patients of the frozen split manifest (`2c325b2d…`) | Three outer folds, out-of-fold (OOF) predictions |
| Final development check | 3,330 `validation`-split patients | Scored once, for the selected recipe only, after selection |
| Historical test split | 3,331 patients | Not loaded. The runner asserts no test stay enters any frame |
| eICU demo | — | Outcome-free schema check only: column names, order and shapes |

Labels are `admissions.hospital_expire_flag` of the index admission. The runner
reconciles them with the manifest's counts: 1,816 of 9,990 training deaths and
605 of 3,330 validation deaths.

## Folds

- **Outer folds.** `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=20261129)`
  over the 9,990 training patients, grouped by `subject_id` and stratified by label.
  All six model/profile comparisons use the same three folds.
- **Inner split.** Within each outer fold's training side, one inner split is made
  with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261129 + fold)`.
  The first inner test part (about 20%) is the **early-stopping and calibration set**.
  The remaining 80% is the **fit set**. Every model and every seed uses the same fit
  and calibration patients within a fold.
- **Fitting rule.** Preprocessing, imputation, scaling, feature selection, tuning,
  early stopping and calibration all use only the fold's training side. No model
  trains or calibrates on a patient it later predicts. The runner asserts that, per
  fold, the fit, calibration and held-out patients are disjoint, and that each
  patient gets exactly one OOF prediction per model and seed.

## Models

| Model | Features | Preprocessing (fit set only) | Tuning | Early stopping | Calibration |
|---|---|---|---|---|---|
| Logistic regression (L2) | Tabular summaries and observed indicators | Median imputation, standardization | C ∈ {0.001, 0.01, 0.1, 1, 10} by 3-fold grouped CV AP on the fit set | — | Platt scaling on the calibration set |
| XGBoost | Same tabular columns, NaN kept | None | None: repo defaults (`configs/models/xgboost.yaml`) | Calibration set, AUCPR, 50 rounds | Platt scaling on the calibration set (raw margin) |
| MAFNet-T+S | Ordered grid, observation mask, elapsed time from the mask, static inputs | Per-channel normalizer on observed fit-set values; static median imputation and standardization | None: repo recipe (`configs/mafnet.yaml`, aggregate branch off) | Calibration set, AP, patience 20 | Platt scaling on the calibration set |

- **Logistic regression:** `class_weight=balanced`, `lbfgs`, `max_iter=5000`.
- **XGBoost:** `scale_pos_weight` = negatives/positives in the fit set; `tree_method=hist` on CPU.
- **MAFNet-T+S:**
  - **Pretraining:** 20 self-supervised epochs on the fit set.
  - **Fine-tuning:** up to 150 epochs, early stopping as in the table.
  - **Weights:** fresh for every fit; no checkpoint from earlier work is loaded.
  - **Static branch:** the profile's three static values and their three observed indicators, the same columns as the tabular models.
  - **Elapsed time:** rebuilt from the shared mask with the trainer's own recurrence: 0 at an observed step, +0.25 h per unobserved step, 6 h before the first observation, then log-scaled with the 6 h clip.
  - **Count input:** set to zero, because spec v2 excludes measurement counts. The architecture is unchanged, so the input stays in place.
  - **Aggregate branch:** off.
  - **Cached tensors:** none are read.

**Tuning budget.** Logistic regression gets a 5-value C grid. XGBoost and MAFNet
get no search: their settings are inherited from earlier work on this same MIMIC
cohort, which is a known asymmetry.

**Seeds.**
- **Seeded runs:** XGBoost and MAFNet use seeds 1, 2 and 3, the repo convention.
- **Logistic regression:** deterministic, so it is fitted once and its seed variation is zero by construction.
- **Seed averaging:** per patient, the three seeds' calibrated probabilities are averaged. The averaged 3-seed ensemble is the object that is compared, timed and frozen.
- **Seed variation:** reported separately as the mean, SD, minimum and maximum of each single seed's pooled OOF AP.

## Metrics

**Primary metric.** Pooled OOF average precision over all 9,990 training patients
(seed-averaged predictions). Each fold has its own calibrator, so the pooled
ranking mixes three calibration maps; this is noted in the report.

**Secondary metrics.**
- AUROC
- Brier score
- Calibration intercept and slope
- Expected calibration error over 10 equal-count bins
- Patient count and mortality prevalence

Calibration bins are not published if any bin holds fewer than 10 patients. The
report gives no per-patient output.

**Intervals.** 1,000 paired bootstrap resamples of patients (`subject_id`; seed
20261129), with percentile 95% intervals. The same resample indices are used for
every comparison.

**Comparisons.**

1. **Lab gain.** For each model, AP(primary) − AP(tier1_sensitivity).
2. **Within each profile:** MAFNet − XGBoost, MAFNet − logistic regression and
   XGBoost − logistic regression.

**CPU latency.**
- **Hardware and threads:** the same machine, and one thread in every library. `OMP`, `MKL` and `OPENBLAS` are set before import, with `torch.set_num_threads(1)`, XGBoost `nthread=1`, and MAFNet in eval mode on CPU.
- **Patients:** 20 warm-up patients, then 300 timed patients drawn deterministically from the training split. No labels are used.
- **Measured path:** from a patient's prepared observations (eligible event rows plus raw static values) through feature construction and preprocessing to the calibrated ensemble probability.
- **Reported figures:** median and p95 end-to-end, with feature-building time and model time also reported separately.
- **Fitted objects:** outer fold 1's.

## Decision rule (fixed before any result was seen)

1. **Strongest tabular comparator.** T* is whichever of logistic regression and
   XGBoost has the higher primary-profile OOF AP.
2. **MAFNet is carried forward only if** both of these hold on the primary profile:
   - AP(MAFNet) − AP(T*) ≥ 0.01;
   - the paired 95% interval excludes zero (lower bound > 0).

   Even then, two guards must also pass:
   - (a) the pooled OOF calibration slope is within [0.8, 1.2];
   - (b) the p95 end-to-end CPU latency is at most 1,000 ms per patient.

   This is a portfolio engineering criterion, not a clinical one. If MAFNet passes
   the AP rule but fails a guard, the report says so and T* is carried forward.
3. **Otherwise a tabular model is carried forward.** It is T*, except when the
   primary-profile XGBoost − logistic-regression interval includes zero. In that
   case the model with the lower OOF Brier score is carried forward. If the Brier
   scores differ by less than 0.001, the one with the lower p95 latency is chosen.
   Calibration and latency never rescue a model that fails the AP rule.
4. **Profiles.** The selected model is frozen for both profiles:
   - `primary` is the main analysis;
   - `tier1_sensitivity` is the prespecified sensitivity analysis whose eICU inputs do not rely on the lab-turnaround proxy.

   The lab-gain result is reported but does not change which profiles are frozen.
5. **Background only.** The historical trajectory hybrid's test AP of 0.6501 used
   richer inputs and a different evaluation partition. It is background, not a
   comparator.

## Final refit and handoff

1. **Refit.** For each frozen profile, the selected recipe is refit on the 9,990
   training patients:
   - the fit set and the early-stopping/calibration set are chosen with
     `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261229)`, taking the first test part;
   - all three seeds are refit if the model is stochastic.
2. **Development check.** The refit ensemble is scored once on the 3,330 validation
   patients. Metrics on the calibration set are labelled as calibration-set metrics.
3. **Bundle.** Each profile's local bundle under `results/mimic_benchmark_v2/bundles/`
   (gitignored) holds:
   - preprocessing;
   - channel and column order;
   - the calibrators;
   - the weights;
   - the spec hash, the split manifest hash and the hash of the fit/calibration assignment;
   - the bundle's own validation probabilities.
4. **Reload check.** A fresh process reloads each bundle, rebuilds features from the
   event table and must reproduce the saved probabilities within an absolute
   tolerance of 1e-5 (MAFNet runs in float32).
