# Shared-input benchmark

MIMIC-only comparison under shared-input spec v2, run on 2026-11-29. The
[protocol](../shared_input_benchmark_protocol.md) was hashed
before any model was fitted (`9c3eb216…`). Every figure here is an aggregate over at
least 10 patients. Patient-level files stay in the gitignored `results/` directory.
This is academic research, not a clinical tool.

## Decision

**XGBoost is carried forward for both profiles.**

- **Rule:** MAFNet is carried forward only if its primary-profile AP beats the
  strongest tabular model by at least 0.01, with a paired 95% interval above zero.
- **Result:** MAFNet-T+S scored **−0.0004 AP [−0.014, 0.014]** against XGBoost on the
  primary profile, so it failed the rule.
- **Tabular choice:** XGBoost beat logistic regression by +0.041 [0.026, 0.054].
  That interval excludes zero, so the protocol's Brier and latency tie-breaks
  were not needed.
- **CPU cost:** single-thread end-to-end latency is 33 ms median and 41 ms p95 per
  patient on the primary profile. About 30 ms of that is building features from
  the patient's observations; the three-seed model itself takes 3 ms.
- **Lab gain:** the 23 labs help every model. XGBoost gains +0.020 AP [0.010, 0.029].

## Setup

- **Spec:** [`configs/external/eicu_shared_inputs_v2.yaml`](../../configs/external/eicu_shared_inputs_v2.yaml),
  `37e687a9…`. It is v1 with lactate removed from MIMIC and eICU alike (owner
  decision). MIMIC's only usable lactate item is a blood-gas analyzer result, and the
  eICU lactate pathway is unverified. All other rules, including the turnaround table
  `053bd896…`, are unchanged. v1 and its files are byte-identical to their recorded
  hashes.
- **Inputs:** checked against the spec by name, order and shape, not only by count.

  | Profile | Tabular columns | Grid (steps × channels) | Lactate anywhere in inputs |
  |---|---|---|---|
  | `primary` | 264 | 24 × 43 | no |
  | `tier1_sensitivity` | 126 | 24 × 20 | no |

  The primary grid's 43 channels are the spec's (channel-order hash `1e82be04…`),
  not the legacy MAFNet's 43. Tier 1's tabular column order is identical to v1's
  (`c2afe421…`).
- **Population:** the 9,990 `train`-split patients of the frozen split manifest
  (`2c325b2d…`), with 1,816 deaths (18.18%). Labels reconcile exactly with the
  manifest. No stay from the historical test split enters any frame.
- **One event table:** 857,187 eligible observations, all available by minute 360.
  Per-channel coverage matches the v1 validation exactly. Every model reads these
  same rows through the spec builders.
- **Folds:** 3 patient-grouped, stratified outer folds, the same for all six fits
  (assignment hash `4b2dfa6a…`). Each fold's training side is split once, with:
  - 5,328 patients in the fit set;
  - 1,332 in the early-stopping/calibration set;
  - 3,330 held out.

  The runner asserts that these sets share no patient and that each patient gets
  exactly one out-of-fold (OOF) prediction per model and seed.
- **Seeds:** XGBoost and MAFNet use seeds 1–3, and the three seeds' calibrated
  probabilities are averaged per patient. Logistic regression is deterministic and
  fitted once.

## Results: six model/profile fits (pooled OOF, n = 9,990, prevalence 18.18%)

| Model | Profile | AP [95% CI] | AUROC | Brier | Cal. intercept | Cal. slope | ECE (10 equal-count bins) |
|---|---|---|---|---|---|---|---|
| Logistic regression | primary | 0.519 [0.494, 0.545] | 0.821 | 0.1156 | 0.013 | 0.987 | 0.015 |
| Logistic regression | tier1 | 0.498 [0.474, 0.525] | 0.798 | 0.1190 | 0.008 | 0.995 | 0.010 |
| XGBoost | primary | **0.560** [0.536, 0.584] | 0.838 | 0.1105 | 0.013 | 0.991 | 0.011 |
| XGBoost | tier1 | 0.540 [0.516, 0.564] | 0.825 | 0.1135 | 0.016 | 0.997 | 0.010 |
| MAFNet-T+S | primary | 0.560 [0.534, 0.584] | 0.839 | 0.1098 | 0.008 | 0.976 | 0.009 |
| MAFNet-T+S | tier1 | 0.546 [0.520, 0.571] | 0.825 | 0.1127 | 0.031 | 1.011 | 0.010 |

- **Intervals:** 1,000 paired bootstrap resamples of patients, with the same
  resamples used for every comparison.
- **Calibration:** each fold has its own Platt calibrator, so the pooled ranking
  mixes three calibration maps. Every calibration bin holds 999 patients.

### Seed variation (each seed's pooled OOF AP)

| Model | Profile | Seed 1 | Seed 2 | Seed 3 | SD | Seed-averaged ensemble |
|---|---|---|---|---|---|---|
| XGBoost | primary | 0.5575 | 0.5571 | 0.5592 | 0.0011 | 0.5600 |
| XGBoost | tier1 | 0.5376 | 0.5389 | 0.5382 | 0.0006 | 0.5402 |
| MAFNet-T+S | primary | 0.5532 | 0.5494 | 0.5496 | 0.0021 | 0.5596 |
| MAFNet-T+S | tier1 | 0.5357 | 0.5357 | 0.5359 | 0.0001 | 0.5458 |

Logistic regression has no seed variation, since it is deterministic. Averaging the
three seeds helps MAFNet more than XGBoost: +0.009 AP over the mean single seed on the
primary profile, against +0.002.

## Research question 1: what the 23 labs add

| Model | AP primary − AP tier1 [95% CI] |
|---|---|
| Logistic regression | +0.021 [0.010, 0.033] |
| XGBoost | +0.020 [0.010, 0.029] |
| MAFNet-T+S | +0.014 [0.002, 0.026] |

All three intervals exclude zero.

## Research question 2: MAFNet against the tabular models

| Comparison | Primary | Tier 1 |
|---|---|---|
| MAFNet − XGBoost | −0.0004 [−0.014, 0.014] | +0.006 [−0.008, 0.020] |
| MAFNet − logistic regression | +0.040 [0.025, 0.056] | +0.048 [0.032, 0.063] |
| XGBoost − logistic regression | +0.041 [0.026, 0.054] | +0.042 [0.028, 0.055] |

Neither profile shows a difference between MAFNet and XGBoost. The intervals
include zero, but they are also too wide to rule out a difference of about 0.01 AP
in either direction, so this is not evidence that the two are equivalent. Both
beat logistic regression by about 0.04 AP.

## CPU latency (one patient, one thread)

**Setup:**
- **Machine:** AMD64 Family 25 laptop CPU.
- **Threads:** one thread in every library. `OMP`, `MKL` and `OPENBLAS` were set to 1
  before import, torch used 1 thread, and XGBoost `n_jobs` was 1.
- **Patients:** 20 warm-up patients, then 300 timed training patients.
- **Fitted objects:** outer fold 1's three-seed ensembles.
- **Measured path:** a patient's eligible event rows and raw static values, through
  the spec builders and preprocessing, to the calibrated ensemble probability.
- **Consistency check:** single-patient outputs equal batch outputs to within 1e-7.

| Model | Profile | End-to-end median (ms) | End-to-end p95 (ms) | Feature build median (ms) | Model median (ms) |
|---|---|---|---|---|---|
| Logistic regression | primary | 30.2 | 34.6 | 29.1 | 1.1 |
| Logistic regression | tier1 | 19.3 | 22.5 | 18.2 | 1.0 |
| XGBoost | primary | 33.0 | 41.0 | 29.8 | 3.2 |
| XGBoost | tier1 | 21.8 | 26.0 | 18.7 | 3.0 |
| MAFNet-T+S | primary | 55.4 | 68.0 | 29.7 | 25.6 |
| MAFNet-T+S | tier1 | 44.3 | 50.6 | 18.9 | 25.4 |

The shared pandas feature builders dominate for the tabular models. MAFNet's three
seeds add about 25 ms. Every model is far inside the 1,000 ms guard.

## Applying the prespecified rule

1. **Strongest tabular comparator:** T* = XGBoost, with a primary AP of 0.5600
   against 0.5191 for logistic regression.
2. **MAFNet − XGBoost on the primary profile:** −0.0004 [−0.014, 0.014]. The rule
   needs a gain of at least 0.01 with an interval above zero, so MAFNet fails.
   Its guards would have passed (calibration slope 0.976, p95 latency 68 ms), but
   guards cannot rescue a model that fails the AP rule.
3. **Tabular choice:** the XGBoost − logistic-regression interval
   [0.026, 0.054] excludes zero, so T* = XGBoost is carried forward. The Brier and
   latency tie-breaks were not used.
4. **Profiles:** both are frozen:
   - `primary` for the main external analysis;
   - `tier1_sensitivity` for the prespecified sensitivity analysis, whose eICU
     inputs do not depend on the lab-turnaround proxy.

MAFNet showed no measured AP advantage, and XGBoost is cheaper to run: 33 ms
against 55 ms median end to end on the primary profile. Counting model time only,
after features are built, that is 3 ms against 26 ms, about 8× less. XGBoost also
has no GPU training dependency.

**Background only:** the historical trajectory hybrid scored 0.6501 test AP. It used
richer MIMIC-only inputs than the shared spec allows and a different evaluation partition, so it is not
comparable to these OOF figures.

## Final refit and development check (XGBoost, seeds 1–3)

| Role | Patients | Source |
|---|---|---|
| Fit | 7,992 | `train` split minus the calibration set |
| Early stopping and Platt calibration | 1,998 | `StratifiedGroupKFold(5, shuffle, random_state=20261229)`, first test part of the `train` split |
| Development check (scored once) | 3,330 | `validation` split, 605 deaths |
| Not used | 3,331 | historical `test` split |

The role-assignment hash is `c04aad1f…`. Each local bundle holds the exact
`(stay_id, role)` list in `split_roles.csv`, and `verify-bundles` re-hashes it against
`c04aad1f…`. Deaths by role: 1,467 in the fit set, 349 in the calibration set and
605 in the development check.

| Profile | Set | AP | AUROC | Brier | Cal. intercept | Cal. slope | Mean predicted / observed |
|---|---|---|---|---|---|---|---|
| primary | Development check (validation) | **0.572** | 0.840 | 0.1086 | 0.186 | 1.065 | 0.170 / 0.182 |
| tier1 | Development check (validation) | 0.544 | 0.820 | 0.1127 | 0.239 | 1.107 | 0.170 / 0.182 |
| primary | Calibration set (early-stopping patients, optimistic) | 0.529 | 0.840 | 0.1084 | 0.014 | 1.012 | 0.175 / 0.175 |
| tier1 | Calibration set (early-stopping patients, optimistic) | 0.490 | 0.810 | 0.1144 | 0.012 | 1.010 | 0.175 / 0.175 |

The development check agrees with the OOF estimates: 0.572 against 0.560 for primary,
and 0.544 against 0.540 for Tier 1. On the validation split the refit slightly
under-predicts, with a mean predicted risk of 0.170 against 0.182 observed
(intercept +0.19 for primary, +0.24 for Tier 1). The bundles were not recalibrated on
validation: that would spend the development-check patients. An external evaluation
should report calibration-in-the-large as is. Because the
calibration-set rows were used for early stopping and Platt scaling, their metrics
are labelled optimistic. Early stopping chose 455, 589 and 583 trees for the three
primary seeds, and 303, 260 and 434 for Tier 1.

## Handoff bundles (local, gitignored)

`results/mimic_benchmark_v2/bundles/xgboost_primary/` and `…/xgboost_tier1_sensitivity/`
each hold:

- **Weights:** three XGBoost models, saved as JSON, with each one's best iteration.
- **Calibration:** a Platt calibrator for each seed, fit on the calibration set.
- **Preprocessing and column order:** XGBoost keeps NaN, so there is no other
  preprocessing. The bundle stores the tabular column order and the temporal
  channel order.
- **Combination:** the seed-combination rule.
- **Provenance:** the spec hash, the split manifest hash, the protocol hash and the
  role-assignment hash.
- **Saved outputs:** the development-check probabilities, used for the reload check.
- **Split roles:** `split_roles.csv`, giving the role of every stay used: fit,
  early stopping/calibration, or development check.

**Reload check.** `verify-bundles` ran in a fresh interpreter. It rebuilt features
from the event table, reloaded each bundle and reproduced the saved probabilities
with a maximum absolute difference of **0.0** (tolerance 1e-5) for both bundles. The
spec hash, split hash, column order and split-role hash all matched.

The refit was run twice: the second run added the role files. Training is
deterministic (CPU XGBoost, fixed seeds, fixed roles), and the second run gave
identical development-check metrics and the same role hash. It was a rerun of the
same recipe, not a second look used to change anything.

**eICU demo (outcome-free schema check).** The unambiguous first stays with at least
360 minutes in the unit (about 1,500) were built through the spec v2 eICU builders
without reading any outcome column.
- Both profiles produce exactly the bundle's columns and channel order: 264
  columns on a 24 × 43 grid, and 126 columns on a 24 × 20 grid.
- Lactate and the other excluded inputs are absent.
- The tabular and temporal inputs mark the same channels as observed.
- Both bundles accept the inputs and return values strictly between 0 and 1.

The probabilities were not saved and not compared with outcomes.

## MAFNet input audit

- **Channels:** the spec grid and its observation mask from `shared_inputs.temporal_steps`.
  Channel names and order are asserted against the spec. No legacy
  `TEMPORAL_CHANNELS`, `prepare_mafnet_datasets` or cached tensors are used.
- **Elapsed time:** rebuilt from the mask with the trainer's own recurrence: 0 at an
  observed step, +0.25 h per unobserved step, 6 h before the first observation, then
  log-scaled with the 6 h clip. A test checks it against `training.losses._delta_hours`.
- **Count input:** zero, because the spec excludes measurement counts.
- **Aggregate branch:** off (MAFNet-T+S).
- **Static branch:** the same six static columns the tabular models use: three
  values and three observed indicators.
- **Weights:** fresh for every fit. Each fit pretrained for 20 epochs on its own fit
  set, then fine-tuned with patience 20.
- **Training length:** the best epochs fell between 4 and 18, so runs stopped after
  24–38 epochs.

## Tuning budget

- **Logistic regression:** a 5-value C grid chosen by inner 3-fold CV on each fit
  set. It chose C = 0.01 in every fold and profile, an interior value of the grid.
- **XGBoost and MAFNet:** no search. They used the repo's defaults
  (`configs/models/xgboost.yaml`, `configs/mafnet.yaml`), which were developed
  earlier on this same MIMIC cohort. This asymmetry is known and was recorded in
  advance. MAFNet's early best epochs suggest its inherited recipe may not suit the
  smaller shared inputs; no attempt was made to tune it.

## Reproduce

These commands need the credentialed MIMIC-IV extract under `data/` (see the
[data contract](../data_contract.md)). They write only to the gitignored
`results/mimic_benchmark_v2/`.

```bash
PY=python                               # the environment from the README setup
T=tools/mimic_benchmark_v2.py
$PY $T check-spec --config configs/external/eicu_shared_inputs_v2.yaml
$PY $T build-inputs                     # ~2 min: train + validation events, no test stays
for m in logistic xgboost mafnet; do for p in primary tier1_sensitivity; do
  $PY $T run-oof --model $m --profile $p        # MAFNet on CUDA by default (--device)
done; done
$PY $T latency                          # one thread everywhere; run on an otherwise idle machine
$PY $T analyze                          # metrics, paired bootstrap, decision
$PY $T refit --model xgboost            # selected recipe; development check on validation
$PY $T verify-bundles                   # fresh-process reload check
$PY $T eicu-schema                      # outcome-free eICU demo schema check
$PY -m pytest -q tests                  # synthetic only; add -p no:cacheprovider if .pytest_cache is not writable
```

**Runtimes on this machine** (laptop CPU, RTX 3070 Ti Laptop GPU for MAFNet):

| Step | Time |
|---|---|
| `build-inputs` | 125 s |
| Logistic regression, per fold, including the C grid | 3–6 s |
| XGBoost, per fit | 1–4 s |
| MAFNet, per fit | 84–125 s; about 14 min per profile for 9 fits |
| XGBoost refit, both profiles | 10 s, run twice with identical results |

**Tests:** `python -m pytest -q tests` passed 495 tests. That includes 18 new
synthetic tests in `tests/test_mimic_benchmark_v2.py`:
- the v2 diff against v1;
- lactate absent;
- shapes and spec order against the legacy channels;
- the elapsed-time recurrence;
- zero counts;
- patient-grouped folds;
- fit, save and reload for all three recipes, including the zero-width aggregate branch;
- shared bootstrap resamples;
- six decision-rule cases;
- publishable calibration bins.

## Files and hashes (SHA-256 after LF normalization)

| File | SHA-256 | In the public repository |
|---|---|---|
| `configs/external/eicu_shared_inputs_v2.yaml` | `37e687a91a4dbbc53a610a53a73e426205b33cfe9b4d838d5584cb882a8c26b3` | yes |
| `configs/external/mimic_lab_turnaround_v1.json` (reused) | `053bd896717969faf7427625dd4b0125faeb72334adab115680c2fa520b56fd8` | yes |
| `docs/shared_input_benchmark_protocol.md`, as frozen | `9c3eb216b6c02678496bf53f5177f83966cfd67a71dc89d4746fdfa53f728509` | no, archived at `89b50b6` under its old name |
| `src/external/benchmark_v2.py` | `939a0db471a1ff5a5cb1aae58d52b2ff59ef7105a2659d10d333284b4818bfa7` | yes |
| `tools/mimic_benchmark_v2.py` | `3c1518c990286d7b57f827ec7ade7de5aa8522a2addd8d6ab58c5daebbdd0b0b` | yes |
| `tests/test_mimic_benchmark_v2.py` | `774406c7ebe89e12abee631156cd2f66ff5fef1070ca850675e0a14fe5faaf4e` | yes |
| `docs/reports/shared_input_benchmark.md` (this report) | — | yes |
| `results/mimic_benchmark_v2/` (event cache, OOF probabilities, fold-1 models, bundles, JSON summaries, logs) | — | no, local and gitignored |

These v1 files are unchanged:
- `eicu_shared_inputs_v1.yaml`: `6841dc36…`
- `shared_inputs.py`: `5d3c11bc…`
- `eicu_adapter.py`: `974d9971…`
- the v1 tests.

Source revision: the run used `fe260b5` plus the files above, which were then
uncommitted. They were committed unchanged, with these hashes, in `89b50b6`.

**Later link and path edits.** The documents were renamed in December 2026. `benchmark_v2.py` and
`tools/mimic_benchmark_v2.py` now point to
the new names, so their hashes differ from the ones recorded here. Only document
paths in comments, messages, the protocol location and its pinned hash changed.
In the protocol itself, only the link to this report changed. Its hash is now
`ede856ddf45dba04c5ad3c0b6779e720d15936e466e4f04b9a65acc0f2286986`.
Result files record the hash as frozen.

## Next blocker for an external score

Two things are still needed:
- credentialed access to the full eICU-CRD v2.0 release;
- a verified, patient-level (`uniquepid`) exclusion of the demo patients.

The frozen bundles, spec v2 and the eICU builders are ready for that run. It should
score both bundles once, with the S1 coincident-entry sensitivity rule from the spec.
