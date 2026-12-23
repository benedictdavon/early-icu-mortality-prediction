# Medication orders, admission reason and cohort size

This experiment looked at three possible improvements to the trajectory hybrid
(test AP 0.650):

1. Early medication orders. Adding verified orders gave a small improvement:
   validation AP rose from 0.6572 to 0.6640 (95% CI for the gain 0.0020 to
   0.0118).
2. The reason for ICU admission. This could not be tested, because no source in
   the extract records an admission reason that was available by hour six.
3. More training patients. This could not be tested either, because every
   eligible patient in the extract was already in the cohort.

## Cohort check

Rebuilding the cohort from the raw tables gave the same 16,651 patients and
3,027 deaths, with no disagreement against the admission's in-hospital death
flag.

| Step | Count |
|---|---:|
| ICU stays | 21,347 |
| First ICU stay per patient | 17,316 |
| Excluded: no charted records | fewer than 10 |
| Excluded: left the ICU before hour six | 512 |
| Excluded: died before hour six | 148 |
| Eligible | 16,651 |
| Eligible and not seen in earlier cohorts | 0 |

All 16,651 matched the earlier cohort on patient, admission and stay
identifiers. The 394 patients in the raw data but outside the earlier cohort
all fail the six-hour eligibility rule, so there are no new patients to train or
test on.

## Admission reason

An admission-reason feature is only valid if the value was documented and stored
by hour six. I checked every candidate source in the extract against that rule on
the 13,320 development patients:

| Source | Usable at hour six | Reason |
|---|---|---|
| APACHE admission-diagnosis items | No | No records in this extract |
| Problem list | No | In-window entries have no storage time, so availability cannot be shown |
| Past medical history, assessment checkbox, secondary-diagnosis flag | No | They record history or a yes/no flag rather than a reason for admission |
| Admission type, admission location, first care unit | Already used | They describe how the patient was admitted, not the clinical reason |
| ICD diagnoses and DRG codes | No | Assigned for billing after discharge |
| Triage, presenting-complaint and admission notes | No | Not in the extract |

No patient had a usable value (0 of 13,320), so the feature was not built. The code
supports a structured source if one becomes available. It uses the earliest
eligible entry and its latest stored version at the cutoff, and treats
conflicting entries at the same time as missing.

## Medication orders

Pharmacy orders were joined to the patient's index admission. An order counts
only if it was entered at or after ICU admission and verified by hour six. Each stay gets the number of distinct orders and nine indicators for
prespecified drug groups; drugs outside those groups still add to the count.
Orders show what was prescribed, which is not always what was given. 9,795 of the
9,990 training patients had at least one qualifying order.

I first compared input sets with LightGBM, out-of-fold over three folds of the
training patients:

| Inputs | AP | AUROC |
|---|---:|---:|
| Existing assessments and chart indicators | 0.6177 | 0.8609 |
| + order count | 0.6195 | 0.8614 |
| + order count and drug groups | 0.6254 | 0.8626 |

The count and drug groups together added 0.0077 AP (95% CI 0.0021 to 0.0130).
Most of that came from the drug groups, which added 0.0058 AP (0.0009 to 0.0111)
on top of the count.

Then I refit the trajectory hybrid with and without the medication inputs, using
the same seeds, hyperparameters and equal weights and keeping its bedside
ensemble fixed, and scored both on the 3,330 validation patients (605 deaths):

| Model | AP | AUROC |
|---|---:|---:|
| Trajectory hybrid, refit without medications | 0.6572 | 0.8617 |
| Trajectory hybrid with medication orders | **0.6640** | **0.8636** |

The gain is 0.0068 AP (0.0020 to 0.0118) and 0.0019 AUROC (−0.0001 to 0.0038).
The refit without medications matched the archived model's scores.

These are validation results, and the same validation patients were used for the
neural networks' early stopping, so the gain may be slightly optimistic. The
medication model is saved unchanged so that it can be scored once on new
patients.

## Reproduce

All results above were reproduced exactly from commit `52d1982`
([record](reproducibility.md)). The commands need the bedside and trajectory
outputs from the [bedside and trajectory report](bedside_benchmark.md#reproduce) and the
corrected benchmark run.

```powershell
$raw = $env:ICU_DATA_DIR
$run = "results/corrected_001"
$out = "results/cohort_admission_reason_replay"
$runner = "src/experiments/run_cohort_admission_reason.py"
$common = @("--corrected-root", ".", "--trajectory-root", ".", "--data-dir", $raw, "--output-dir", $out)
$archive = @("--bedside-dir", "results/bedside", "--trajectory-dir", "results/trajectory",
             "--benchmark-dir", "$run/corrected_benchmark",
             "--mafnet-config", "$run/configs/mafnet.yaml", "--device", "cuda")

python $runner @common inventory                      # cohort check
python $runner @common audit-admission-reason         # admission-reason sources
python $runner @common verify-incumbent @archive      # replay the archived hybrid
python $runner @common select @archive
python $runner @common landmark-sensitivity
python $runner @common medication-folds --bedside-dir results/bedside --trajectory-dir results/trajectory
python $runner @common medication-hybrid @archive
```

## Evaluating on new patients

If a new extract with unseen patients becomes available, the runner can retrain
with the larger cohort and score the saved medication model on those patients:

1. `inventory --new-data-dir <extract>` finds eligible patients who are not in
   any earlier cohort. Identifiers must be consistent across extracts (pass
   `--identity-evidence` to record how they were matched).
2. `prepare-new` reserves a stratified holdout of those patients and records its
   hash before anything is fitted.
3. `select ... --medication-challenger-dir <medication run>` chooses among the
   candidate models using development data only.
4. `evaluate-fresh` checks the reserved patients and model hashes, then scores
   the holdout once.

`python src/experiments/run_cohort_admission_reason.py --help` lists every option.
