# ICU benchmark audit and repair plan

The next revision should deliver one corrected, reproducible comparison of LightGBM and MAFNet, followed by a small synthetic CPU demo. Label correction comes first. The local audit found **302 extra death labels**, confirmed that the tabular selector had already seen the held-out outcomes, and found that **50,750 of 52,506 MAFNet aggregate inputs were one-hot timestamp indicators**.

The audit reviewed [`a6a0479`](https://github.com/benedictdavon/early-icu-mortality-prediction/tree/a6a0479), reproduced the code defects with synthetic inputs, and checked the retained artifacts from `overnight_20260618_111652`. The full test suite passed with **83 tests** in a local CPU run using PyTorch. The audit measured label disagreements and checked the saved artifacts. The effect of the fixes on model scores remains unmeasured.

## Revision notes (plan review, 2026-11-25)

A review against `a6a0479` confirmed the code defects in sections 1–8. It added the items below. The changes are marked **[rev]** where they appear.

- **New section 0 (blocking):** cohort eligibility is anchored to the wrong time. It runs before label correction because it changes the cohort and positive counts that section 1 checks.
- **Section 0b:** flag the published historical results as known-defective now, instead of waiting for the rerun.
- **Section 1:** name a single source of truth for the label.
- **Section 2:** rename the metastatic feature to match its new meaning.
- **Section 3:** make pre-ICU lookback an explicit design decision. Extend the availability rules to charted events, and measure how often `storetime` is missing before deciding on exclusion.
- **Section 5:** make the cohort-selection step part of the manifest.
- **Section 8:** require several training seeds, and state unconditionally that the corrected run is exploratory.
- **Section 9:** replace the duplicated Bash and PowerShell runner logic with one Python orchestrator that has `demo` and `full` profiles. The Docker demo runs the `demo` profile, and a GitHub Actions workflow runs the tests plus the demo on every push.

## 0. Anchor cohort eligibility to the prediction time [rev]

**Evidence.** `filter_first_stays` and `check_record_duration` keep a stay when `outtime - earliest_record >= 6h`. Here `earliest_record` is the first `chartevents` row, which precedes `intime` for 16,566 of the 16,922 stays. All feature windows are anchored to `intime`, and the prediction time is `intime + 6h`. On the audited snapshot (aggregate counts only):

- 123 retained stays left the ICU before `intime + 6h`, and 54 of those patients died in hospital.
- 192 retained stays have an admission `deathtime` before `intime + 6h`. That is about 6% of positives, and for these patients the outcome is effectively observed inside the window. Truncated measurement patterns act as an outcome proxy.

Eligibility also reads `outtime` directly. That is acceptable only in the form "still in the ICU at the prediction time", which is known when the prediction is made. [Cohort selection](../../src/cohort_selection.py)

**Implementation**

- Define one prediction time, `prediction_time = intime + 6h`, in a shared helper. The cohort, the feature windows and the temporal builder all use it.
- Retain a stay only if `outtime >= prediction_time` and the admission has no `deathtime` (and the patient has no `dod`, where available) before `prediction_time`. Keep the first ICU stay per subject, and decide it *before* the eligibility filter, so that a patient's later stay cannot replace an excluded first stay.
- Stop using `earliest_record` for eligibility. Keep it only as a descriptive column if needed, and never as a model input.
- Record each exclusion count (no records, left ICU before prediction time, died before prediction time) in the cohort metadata.

**Acceptance check.** Synthetic fixtures cover these cases:

- a stay that leaves the ICU at hour 5 is excluded;
- a stay whose patient dies at hour 4 is excluded, even when `outtime` is later;
- a stay with charted events starting 3h before `intime` and `outtime` at `intime + 4h` is excluded;
- a stay with `outtime` exactly at `intime + 6h` is retained;
- a patient whose first stay is excluded does not contribute a later stay.

The corrected cohort size and positive count replace the 16,922 / 3,229 figures in the checks for sections 1 and 5.

## 0b. Flag the historical results now [rev]

Add a short notice at the top of `docs/results_summary.md` and the README results section. It should state that the June 2026 figures come from a run with known label, cohort-eligibility, feature-timing and preprocessing defects, and that they will be replaced by the corrected benchmark. Keep the figures themselves, identified by their run.

## 1. Correct the mortality labels

**Evidence.** The loader starts with `mortality=0` for every row and matches deaths by `subject_id`. A synthetic stay stayed at zero when the file was missing and when the CSV lacked the required subject column. The local course death file contains `subject_id`, `hadm_id`, and `stay_id`, so an admission-level match is possible. [Label loader at the audited revision](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/feature_extraction/labels.py#L4-L43)

| Check on the same 16,922 stays | Death labels | Disagreements with the index admission flag |
| --- | ---: | ---: |
| Index admission `hospital_expire_flag` | 3,229 | 0 |
| Course death file matched by subject and admission | 3,229 | 0 |
| Course death file matched by subject, admission, and stay | 3,229 | 0 |
| Subject-only lookup and saved extracted labels | 3,531 | 302 |

The audit joined every cohort row to its index admission and compared the four label assignments row by row. The subject-only lookup marked 302 index-admission survivors as deaths. The implied cohort prevalence changes from 20.87% to 19.08% for this snapshot. [MIMIC admissions documentation](https://mimic.mit.edu/docs/iv/modules/hosp/admissions.html)

**Implementation**

- Match on `(subject_id, hadm_id)` and retain `stay_id` for downstream alignment. Apply the death-list membership rule only after validating the source file and keys.
- **[rev]** The label is in-hospital mortality for the index admission. Treat the course death file, matched on `(subject_id, hadm_id)`, as the source of truth. When admissions data is available, assert that it agrees with the index admission's `hospital_expire_flag`, and fail on any disagreement rather than silently preferring one source.
- Fail extraction for a missing or unreadable file, missing key columns, invalid keys, or contradictory or ambiguous outcome rows. Make the cause actionable in the CLI error.
- Regenerate labels and record the cohort size, positive count, and disagreement count against the index admission flag. Start a new run directory for corrected artifacts.

**Acceptance check.** A patient who survives the index hospitalization and dies during a later admission gets label 0 for the index stay. A patient who dies in the index admission gets label 1. Missing and malformed fixtures raise errors. On the audited cohort snapshot, all 16,922 rows reconcile to the admission flag and yield 3,229 deaths. **[rev]** After section 0, re-derive these counts on the corrected cohort, where every row must still reconcile.

## 2. Restrict diagnosis features to completed prior admissions

**Evidence.** The prior-diagnosis extractor filters on hospital admission time relative to ICU admission. The index hospital stay can pass that check because it often starts before ICU admission. The metastatic lookup searches diagnoses across the subject's admissions without a time cutoff. With one index diagnosis and a metastatic code on a later admission, the extractors returned `prev_dx_count_total=1` and `has_metastatic_cancer=1`. Both features were present in the saved MAFNet static inputs. MIMIC describes these ICD diagnoses as billing codes assigned for the hospitalization. [Prior diagnosis filter](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/feature_extraction/demographics.py#L213-L230) · [Metastatic lookup](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/feature_extraction/demographics.py#L316-L356) · [MIMIC diagnosis documentation](https://mimic.mit.edu/docs/iv/modules/hosp/diagnoses_icd.html)

**Implementation**

- Reuse one eligibility rule for both extractors. Match admissions by subject, require a valid discharge time earlier than the index ICU admission, and exclude the index `hadm_id` explicitly.
- Join eligible diagnoses using the subject and admission keys. Return features keyed by the index stay so the history remains correct if the cohort later allows multiple stays per patient.
- Rebuild the baseline and expanded feature tables from the corrected history. Keep a record of the feature definitions used for the static baseline and MAFNet.
- **[rev]** Rename `has_metastatic_cancer` to `prior_metastatic_cancer` (and update the feature dictionary and static-candidate lists), because it now means "documented in a completed prior admission" rather than "present during this stay".

**Acceptance check.** A completed prior hospitalization contributes its diagnoses. An index hospitalization that began before ICU admission, a later hospitalization, and an admission with unknown discharge time contribute zero. A metastatic code affects only stays whose eligible history contains it.

## 3. Enforce the six-hour observation and availability rules

**Evidence.** The tabular hour-zero path accepted any offset at or below one hour. A lactate collected 72 hours before ICU admission populated `lactate_hour_0`. The temporal event reader used `charttime` alone. In a synthetic case, a specimen collected at hour three with a result available at hour seven entered the six-hour event file. The local course lab CSV contains `storetime`. MIMIC defines it as the time the result became available in the lab system. [Hour-zero selection](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/feature_extraction/time_windows.py#L144-L176) · [Lab event reader](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/tools/build_first6h_events.py#L62-L102) · [MIMIC lab timestamps](https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html#storetime)

**Implementation**

- Use the existing observation-window helper as the common boundary rule. Filter measurements to `intime <= measurement_time <= intime + 6h` before selecting the nearest observation for each tabular hour.
- Apply the same lab eligibility rules to baseline summaries, INR, expanded features, and the temporal event builder. Require a specimen collected within the window and a valid `storetime` between collection and the cutoff. Use `storetime` for timed lab features and temporal bin placement.
- Exclude labs with unknown availability from the corrected benchmark and record exclusions. Use the hospital admission key where it is supplied, and document the treatment of labs without an admission key before the run. Preserve a common cutoff and timestamp convention in the feature dictionary.
- **[rev] Pre-ICU lookback is a design choice, not a leakage fix.** Data recorded before `intime` (ED and ward labs, for example) is genuinely available at the prediction time. The 72-hour lactate is a staleness problem. Make the lower bound one configurable parameter, `lookback_hours`, that every path shares. Use `0` for the corrected benchmark so it stays comparable with the six-hour temporal tensor. Record the choice in the run metadata. Never let hour-zero selection be unbounded below.
- **[rev] Charted events get the same availability rule.** `chartevents` also has `storetime`. Apply the rule "value available at or before the cutoff" to vitals and other charted items as well as labs, using the same helper.
- **[rev] Measure before excluding.** Before the corrected run, report the share of in-window lab and chart rows with a missing or invalid `storetime`, per variable. If it is material, document the fallback (for example, `charttime` plus a conservative per-source delay) instead of silently dropping the rows.

**Acceptance check.** The 72-hour-old sample and the hour-seven result are excluded from the relevant outputs. A result available exactly at hour six is retained and lands in the final temporal bin. A result drawn at hour three and released at hour four appears at hour four. Tabular and temporal paths agree on which synthetic lab results are eligible.

## 4. Normalize temperature before deriving features

**Evidence.** The event builders map the Fahrenheit and Celsius item IDs to the same temperature variable and carry the value through unchanged. A synthetic 98.6°F reading became about `98.6` in the raw temporal tensor and increased both the temperature-based SIRS count and the critical-value count. The MIMIC reference converts Fahrenheit item `223761` and keeps Celsius item `223762` in Celsius. [Project item mapping](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/feature_extraction/expanded_features.py#L25-L33) · [Derived tensor channels](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/features/temporal_tensor_builder.py#L153-L192) · [MIMIC reference SQL](https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/measurement/vitalsign.sql)

**Implementation.** Convert using the source item ID at ingestion, before combining observations or computing thresholds. Use the conversion in the tabular vital summaries, hour-window extractor, expanded event path, and temporal event builder. Retire the downstream temperature conversion heuristics on inputs now defined as Celsius.

**Acceptance check.** 98.6°F and 37°C at the same time produce equivalent summaries, tensor values, and flags within a numerical tolerance. Test both units in the same fixture and include a temperature that should trigger the flags.

## 5. Split once and fit preprocessing on training data

**Evidence.** The saved June run reused cached baseline and expanded XGBoost CSVs. The generating logs show XGBoost feature selection on all 16,922 rows. In the source, the selector fits against `mortality` before the suite loads the CSV and makes its splits. The suite's own preprocessor fits on training rows, but it receives an already-selected feature set. The saved suite status records `patient_id_col: null`. The cohort contained one stay per subject, so row-level splitting alone does not establish patient overlap. Historical test membership across the tabular and temporal runs remains unverified. [Preprocessing entry point](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/data_preprocessing.py#L121-L146) · [Supervised selector](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/preprocessing/selection.py#L208-L258) · [Suite split and train-only transform](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/experiments/run_model_suite.py#L129-L174)

**Implementation**

- Generate a private manifest from the corrected cohort (section 0) and labels using the existing patient-grouped stratified split utility. Store `subject_id`, `stay_id`, and split membership. Record the seed, cohort version, split sizes, and prevalence in the run metadata.
- Have the tabular suite, XGBoost feature expansion ablation, and MAFNet join the same manifest by stay ID. Validate coverage, uniqueness, and patient isolation. Keep IDs as join keys and exclude them from model inputs.
- Pass extracted features into the benchmark. Split before learning imputation values, clipping thresholds, scaling statistics, category vocabularies, or selected columns. Fit the selector using training labels only. If tuning uses cross-validation inside training, fit learned preprocessing within each training fold.
- Update both overnight runners so corrected runs use this path. Keep historical CSVs with the historical run. Require the corrected inputs and manifest when resuming the new run, so a stale CSV cannot silently re-enter the benchmark.

**Acceptance check.** Shuffle input row order and confirm identical stay membership across runners. Change only validation and test labels with the manifest fixed, then confirm that the fitted selector and preprocessing statistics are identical. Every model must evaluate the same test stays in a verifiable order.

## 6. Use a documented aggregate feature list and fix entry points

**Evidence.** MAFNet assigns every remaining permitted column to the aggregate branch after choosing static inputs. On eight synthetic training stays, two timestamp fields produced 16 one-hot columns, and unseen timestamps encoded as zeros. The full-model checkpoint contained 52,506 aggregate inputs, of which 50,750 came from timestamp categories in `intime`, `admittime`, `earliest_record`, `window_end`, and `window_end_bmi`. The README and Bash runner pointed MAFNet at a preprocessed CSV that lacked the trainer's required `stay_id`. The saved June run used the extracted features, which is also the PowerShell default. [Aggregate preprocessing](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/training/train_mafnet.py#L197-L224) · [Trainer input requirement](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/training/train_mafnet.py#L247-L266) · [README commands](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/README.md#L164-L179) · [Bash default](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/scripts/run_overnight_training.sh#L172-L179) · [PowerShell default](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/scripts/run_overnight_training.ps1#L575-L582)

**Implementation.** Define the aggregate list from reviewed, documented six-hour summaries. Keep the same corrected static inputs for the static-only baseline and both MAFNet comparisons. Make the trainer validate the expected schema and record the resolved feature lists and dimensions. Update the README and Bash defaults to use the ID-bearing extracted feature CSV and the shared manifest.

**Acceptance check.** Raw timestamps and IDs never appear in the fitted branch feature names. Adding or changing an extra metadata timestamp leaves the branch dimensions and values identical. The documented commands reach training on synthetic inputs with matching cohort, event, feature, and split files.

## 7. Repair the two MAFNet model defects

### 7a. Make input decay learn

**Evidence.** Both input-decay parameters start at zero in `exp(-ReLU(w * delta + b))`. Decay starts at one and ReLU supplies zero gradient at that initialization. A synthetic backward pass gave gradient norms of `0.0` for both input-decay parameters and about `0.3332` for the hidden-decay weights. All 86 input-decay parameters in the historical full-model checkpoint were still zero. [Initialization](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/models/mafnet/model.py#L36-L38) · [Decay computation](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/models/mafnet/model.py#L95-L119)

**Implementation.** Use a positive learnable rate per channel, for example `exp(-softplus(raw_rate) * delta)`, initialized to a modest rate on the existing delta scale. Retrain the corrected model from scratch because the parameterization changes. **[rev]** `x_last` starts at zero, so decay pulls values toward zero. Confirm that temporal inputs are standardized on training data, so that zero means the training mean, as GRU-D intends. If they are not, decay toward a stored training mean per channel.

**Acceptance check.** With an observed value followed by a missing step, the input-decay rate receives a finite nonzero gradient and changes after an optimizer step. Decay equals one at zero elapsed time and decreases as the gap grows. The explicit no-decay ablation still bypasses decay.

### 7b. Make next-bin measurement forecasting causal

**Evidence.** The next-bin head receives states from the unmasked Transformer. In evaluation mode, changing the measurement pattern in bin 2 changed a bin 0 forecast logit by about `0.15` in the synthetic check. The issue is within-window look-ahead in the auxiliary loss. [Transformer output](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/models/mafnet/model.py#L119-L135) · [Forecast input](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/models/mafnet/model.py#L336-L369) · [Losses](../../src/training/losses.py)

**Implementation.** Feed the next-bin head from the pre-Transformer GRU states and keep the target at `mask[:, 1:, :]` in both pretraining and supervised training. Keep full-window attention for the hour-six mortality prediction and keep the masked reconstruction objective on its intended input.

**Acceptance check.** In evaluation mode, changing bins after time `t` leaves the forecast emitted at `t` identical within tolerance. Check the existing `[batch, time - 1, channels]` forecast shape and run both training objectives on a synthetic batch.

### 7c. Keep delta and count consistent with the corruption mask [rev]

**Evidence.** `corrupt_observed_values` hides observed values for the masked-reconstruction objective by zeroing `x` and `mask`. Both training steps still pass the original `delta_temporal` and `count_temporal`. A hidden bin therefore keeps a non-zero count, and the following bins keep the delta reset caused by the hidden observation. Both reveal the hidden positions that the reconstruction loss is scored on.

**Implementation.** Recompute `count` (zero at hidden positions) and `delta` (the builder's recurrence on the corrupted mask, then the same normalization) whenever values are corrupted. Use the result in pretraining and supervised training.

**Acceptance check.** Hiding every observation yields the delta and count of a stay with no observations. Hiding a single observation zeroes its count, and delta keeps growing through that bin. With a mask rate of zero, the inputs are unchanged.

## 8. Run and report one corrected benchmark

**Historical reference.** The saved test AP was **0.6289** for LightGBM, **0.5896** for MAFNet temporal + static, and **0.5610** for full MAFNet. The ablation runner sorts by test AP first when it is present. Temporal + static also had the highest validation AP in that run, about **0.5718**. The scores document the old run. Their interpretation is limited by incorrect labels, the feature pipeline defects, and unverified split alignment. [Historical metrics](../results_summary.md) · [Ablation ordering](https://github.com/benedictdavon/early-icu-mortality-prediction/blob/a6a0479/src/experiments/run_mafnet_ablations.py#L133-L141)

Run this step once labels, features, split alignment, and synthetic training have passed their checks.

| Model | Purpose |
| --- | --- |
| LightGBM on corrected tabular features | Benchmark the strongest historical tabular model under the corrected protocol. |
| Static-only baseline | Measure performance with the same corrected static inputs used by MAFNet. Use a matched static encoder and classifier where practical so the temporal comparison isolates the added inputs more closely. |
| MAFNet temporal + static | Estimate the value of temporal data over the static-only baseline. |
| Full MAFNet | Measure the added value of the documented six-hour summaries over temporal + static. |

1. Freeze the candidate configurations, seed, common cohort, split manifest, and primary metric before the test run. Rank candidates by validation AP. Fit any calibration and choose any operating thresholds using validation data. Update the ablation runner so test AP cannot determine selection.
2. Evaluate the frozen candidates once on the shared test partition. Save aligned stay keys, labels, and probabilities privately. Assert a one-to-one match and identical labels before computing any paired comparison.
3. Report AP as the primary metric, with positive prevalence, AUROC, and Brier score for context. Use the existing paired bootstrap implementation for 95% intervals on **temporal + static minus static-only** and **full minus temporal + static**. Use patient-level resampling if a later cohort includes multiple stays per patient. [Paired bootstrap implementation](../../src/evaluation/bootstrap.py)
4. Report cohort exclusions, split sizes, preprocessing scope, and the resolved feature dimensions alongside the metrics. **[rev]** Label the corrected results exploratory. Every patient in this cohort has already been seen in a test partition whose scores were inspected during development, so no independent holdout exists. Keep the historical figures identified by their original run.
6. **[rev] Training-seed variance.** Train each neural configuration (static-only, temporal + static, full MAFNet) with at least three seeds on the fixed manifest, and LightGBM with the same number of seeds where it is stochastic. Report the mean and the range across seeds next to the paired bootstrap intervals. Do not claim a difference between MAFNet variants smaller than the seed-to-seed spread.
5. If the report keeps the claim that expanded features improve XGBoost, rerun baseline versus expanded XGBoost with the same manifest and train-only selection for each input set. Otherwise retain the original gain as an observation from the historical run.

**Acceptance check.** A reader can reproduce the corrected run from documented inputs and configuration, trace all metrics to the common test cohort, and answer how much temporal data adds beyond corrected patient history with a paired estimate. The corrected pipeline and targeted regression tests pass before any score is used to update the project summary.

## 9. One pipeline entry point, a synthetic CPU demo, and CI [rev]

### 9a. Single orchestrator [rev]

**Rationale.** The Bash and PowerShell overnight runners duplicate the stage logic in two languages, and every protocol change has to be made twice. The demo should exercise the same code path as the benchmark.

**Implementation.**

- Add one Python orchestrator, for example `python -m pipeline run --profile {demo,full} [--run-dir ...] [--from-stage ...] [--only ...]`. It runs fixed, named stages in order: cohort, features (baseline and expanded), events, storetime report, split manifest, input validation, train (suite, XGBoost ablation, static-only baseline, MAFNet configurations × seeds), evaluate, report.
- Each stage declares its inputs and outputs and writes a small stage record (status, timestamps, parameters, input/output hashes) into the run directory.
- Resume rule: a stage is skipped only if its outputs exist and `validate_corrected_inputs` (or the stage's own check) passes. The run stops if the manifest hash recorded in the run directory changes.
- Profiles are YAML files under `configs/pipeline/`. They set data paths, device, seeds, model sizes, epochs, feature-selection budget, and which stages run. `full` uses the GPU and three or more seeds. `demo` uses the CPU, tiny models, and one or two seeds.
- `scripts/run_overnight_training.sh` and `.ps1` become thin wrappers around the orchestrator. Existing environment-variable knobs map onto profile overrides.

**Acceptance check.** Both wrappers and the orchestrator produce the same stage sequence. Interrupting and resuming a run skips completed, validated stages and refuses a changed manifest. A stale input (for example, an events file without `event_time`) is rebuilt or stops the run, and is never reused.

### 9b. Synthetic CPU demo

**Implementation.** Use a small, seeded synthetic cohort with both outcomes, mixed temperature units, delayed lab results, and missing measurements. The synthetic files mimic the MIMIC-IV file layout the pipeline reads. Have one Docker command run `pipeline run --profile demo` to exercise extraction, tensor building, a small CPU model comparison, and aggregate report generation. Use the same pipeline entry points as the benchmark. Document the command, expected output location, and where to find the metrics.

**Acceptance check.** The demo runs from a clean checkout on CPU using only synthetic inputs. A reviewer can find the generated report and reproduce the results using the documented command. Docker and the report are the final deliverables for this revision. A dashboard can follow if it makes the timeline, precision–recall, or calibration easier to understand.

### 9c. Continuous integration [rev]

**Implementation.** Add a GitHub Actions workflow that runs on push and pull request. It installs the CPU dependencies, runs the test suite, runs `pipeline run --profile demo`, and uploads the demo report as a build artifact. CI never has access to MIMIC data, and the workflow must not reference local data paths. Heavier orchestration frameworks (Airflow, Prefect, DVC, MLflow) are out of scope for this revision.

**Acceptance check.** A clean push runs green CI. A deliberately broken stage (for example, removing the temperature conversion) fails either the tests or the demo stage.

## Evidence locations for a local recheck

The following paths are relative to the original local project checkout that contains the June run. The audit read aggregate counts, run metadata, and checkpoint statistics. Keep the underlying data, checkpoints, manifests, and predictions local, consistent with the [data contract](../data_contract.md).

| Evidence | Local artifact or check |
| --- | --- |
| Label reconciliation | Join `data/processed/final_cohort.csv` to `data/hosp/_admissions.csv` by subject and admission. Compare `hospital_expire_flag` with membership in `data/label/_label_death.csv` and the `mortality` column in `data/processed/extracted_features_expanded.csv`. |
| Baseline selector fit | `results/overnight_20260618_021429/logs/preprocess_baseline_all_repair.log` records the 16,922-row input and XGBoost feature selection. |
| Expanded selector fit | `results/overnight_20260618_104859/logs/preprocess_expanded_xgboost_repair.log` records the 16,922-row input and XGBoost feature selection. |
| Historical inputs and split | `results/overnight_20260618_111652/log.txt` records the cached preprocessing stages and MAFNet input path. The run's `model_suite/model_suite_status.json` records the preprocessed input and patient-ID setting. |
| MAFNet dimensions and decay | The run's `mafnet_full/run_summary.json` records branch dimensions. Its local `mafnet_full/best_model.pt` contains the trained input-decay tensors and feature names used to count timestamp indicators. |
| Historical scores and ranking | The run's `model_suite/model_comparison_table.csv`, `mafnet_full/test_metrics.json`, and `mafnet_ablations/mafnet_ablation_results.csv` contain the aggregate results. |
