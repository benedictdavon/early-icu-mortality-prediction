# Six-hour ICU benchmark: cohort expansion, admission reason and medication orders

Adding verified medication orders to the archived hybrid raised average precision from 0.6572 to 0.6640 on the same 3,330 validation patients. All 16,651 eligible patients had appeared in earlier cohorts. The audited admission-reason fields had no usable records. Cohort expansion and the value of admission reason therefore remain unmeasured.

## Cohort and identity audit

The authorized clinical input was one course MIMIC-IV extract. Its `processed` and `processed_pre_repair` directories represent two derivations of that extract. The local demo data and pytest fixtures are synthetic. No separate patient extract or chart/ED note archive was identified in the local project and data locations examined.

| Cohort step | Count |
|---|---:|
| Raw ICU stays | 21,347 |
| Patients with a first ICU stay | 17,316 |
| Repeat stays removed | 4,031 |
| First stays with no charted record | 5 |
| First stays that ended before hour six | 512 |
| First stays with death before hour six | 148 |
| Eligible first stays | 16,651 |
| Eligible patients already present historically | 16,651 |
| Genuinely new eligible patients | 0 |

The rebuilt cohort reused the corrected first-stay and six-hour eligibility functions. Exclusions in the table are mutually exclusive. The corrected label builder found 3,027 index-admission deaths with zero disagreements against `hospital_expire_flag`. All 16,651 eligible patients matched both the corrected manifest and the 16,922-patient pre-repair cohort on subject, hospital admission, and ICU stay. Across all raw stays, all 16,922 pre-repair stay keys also matched those identities. The 394 raw patients absent from the pre-repair cohort all failed corrected eligibility.

| Split | Patients | Deaths | Prevalence |
|---|---:|---:|---:|
| Original train | 9,990 | 1,816 | 18.18% |
| Common development validation | 3,330 | 605 | 18.17% |
| Previously examined test | 3,331 | 606 | 18.19% |
| New training expansion | 0 | 0 | — |
| Fresh holdout | 0 | 0 | — |

The corrected historical manifest SHA-256 was `2c325b2d53fb301112b5a9a5ad2ddfe3b56bffded1b7bb5942e3b80085b41763`. The fresh manifest hash is absent because there were no patients to reserve.

## Admission-reason audit

The audit used all 13,320 development patients and the actual `_admissions.csv`, `_diagnoses_icd.csv`, `_drgcodes.csv`, `_d_items.csv`, and `_chartevents.csv` schemas. Chart events link through `stay_id` and are checked against the subject and index hospital admission. `charttime` records the observation. The model can use an observation once its `storetime` is known and lies between `charttime` and hour six, inclusive. The corrected window begins at ICU entry.

| Candidate source | Timely nonempty records, train / validation patients | Decision |
|---|---:|---|
| APACHE admission-diagnosis fields in `_chartevents` (226985–226987, 228106–228110) | 0 / 0 | The ICU scoring dictionary has candidate diagnosis categories, including operative and nonoperative classes. The development extract has zero matching observations. The related diagnostic weighting fields (226740–226742) also have zero rows. |
| Problem List (220001) | 0 / 0 | 89,512 rows. Of those, 72,956 were outside the observation window and all 16,556 in-window rows lacked `storetime`. Earliest availability and version history could not be established. |
| Past medical history (225059) | 2,841 / 944 | Prior history. Its categories are already represented in the trajectory predictors. |
| See chart for initial patient assessment (225175) | 1,394 / 428 | Checkbox referring to an assessment. The assessment contents are absent. |
| Secondary diagnosis (227342) | 6,970 / 2,315 | Binary entry under Restraint/Support Systems. It supplies no diagnosis value or primary reason. |
| Pastoral Care Reason for visit, MD Progress Note admission type, and MD Progress Note Billing Diagnosis (228327, 228685, 228718) | 0 / 0 | Pastoral care and admission type have different meanings. Billing diagnosis is retrospective and excluded by design. |
| `_admissions.admission_type`, `admission_location`, and `_icustays.first_careunit` | Existing admission context | These identify the admission process, source, and initial care unit. The tables lack a presenting complaint or clinical reason field. |
| `_diagnoses_icd` and `_drgcodes` | Excluded by design | Admission-keyed coding and billing tables. Neither has a six-hour documentation timestamp or reconstructible early version. |
| Presenting-complaint, ED triage, and ICU admission notes | Source absent locally | No versioned note source was available. Discharge summaries are excluded by design. |

A fixed-seed local review sampled 20 rows per populated candidate. All 20 in-window Problem List records lacked storage times. The assessment pointer and secondary-diagnosis samples contained 20 checkbox or binary values each. The past-history sample was interpreted against the dictionary and the existing chart-history categories. Only aggregate counts were exported. Admission-reason coverage for the model was **0 of 13,320 development patients**.

For a future populated, audited structured field, the optional block uses the earliest eligible assessment and its latest stored version at the cutoff. Contradictory values at the same timestamp remain missing. The encoder fits levels and a separate missingness indicator on the fitting partition. Every patient remains in the comparison. The implementation accepts structured chart values only. A versioned text source would need its own timestamp and revision checks before feature extraction.

## Original three-model comparison and archived replay

The first comparison used the 3,330 historical validation patients. Condition A averaged LightGBM, XGBoost and the residual MLP, with seeds 1, 2 and 3. The MLP used validation AP for early stopping. The archived comparator included a fourth component, the earlier bedside ensemble. The later medication experiment uses that same four-component recipe for both arms.

| Condition | Training patients | AP | AUROC | Status |
|---|---:|---:|---:|---|
| A · Original, existing inputs | 9,990 | 0.6554 | 0.8618 | Measured on development validation |
| B · Expanded, existing inputs | — | — | — | No eligible expansion patients |
| C · Original, plus admission reason | — | — | — | No qualifying source |
| D · Expanded, plus admission reason | — | — | — | Both inputs unavailable |
| Archived incumbent | 9,990 | 0.6572 | 0.8617 | Measured on the same validation patients |

The paired A minus incumbent difference was **−0.00182 AP** (95% CI **−0.00456 to +0.00109**) and **+0.00009 AUROC** (95% CI **−0.00132 to +0.00147**). The 1,000 percentile bootstrap draws resampled patients in pairs. Each patient contributed one stay. These development intervals describe the fixed predictions. B−A, C−A, D−B, and D−A are unavailable. The frozen decision recorded no eligible challenger. The admission-reason development-fold contrast also requires a qualifying source.

Checkpoint-only replay loaded the saved temporal normalizer, branch preprocessor, model checkpoint, Platt calibrator, tabular estimators, and nested weights. It reproduced AP and AUROC exactly on both archived partitions. The maximum absolute difference from cached MAFNet probabilities was 3.89 × 10⁻⁸ on validation and 2.14 × 10⁻⁸ on historical test. The historical test replay was **0.6501037318 AP and 0.8631404608 AUROC**. A four-row inference smoke test remapped stay keys and reversed input order. The largest ensemble probability difference was 8.6 × 10⁻¹⁰. The historical test patients supplied no outcome estimate for conditions A–D.

## Medication orders and cohort sensitivity

Rebuilding eligibility directly from ICU entry, exit, and death times admitted the same 16,651 patients with 3,027 index-admission deaths. Two validation patients had their first chart after the cutoff. Both belonged to the risk set at six hours. Removing the requirement for an eventual chart changed zero patients, so the fixed model's evaluation population and scores are identical.

The medication experiment joined pharmacy entries by patient and index admission, requiring ICU entry ≤ entry time ≤ verification time ≤ ICU entry + six hours. It counted distinct provider orders per stay, using the pharmacy record ID when the provider order ID was absent. Nine prespecified indicators captured selected medication groups. The count included unmapped medications. This measures documented prescribing decisions. Administration and eventual prescription status were outside the feature definition. The training set had at least one qualifying order for 9,795 of 9,990 patients.

| LightGBM inputs on the same three training folds | Pooled positive-class AP | Pooled AUROC |
|---|---:|---:|
| Existing assessments and chart | 0.61767 | 0.86090 |
| Add verified order count | 0.61954 | 0.86144 |
| Add count and drug groups | 0.62538 | 0.86260 |

The count and drug groups gained 0.00770 AP (paired 95% CI 0.00208 to 0.01297) and 0.00170 AUROC (−0.00038 to 0.00384) over existing inputs. Compared with count alone, the group indicators added 0.00583 AP (0.00089 to 0.01105) and 0.00115 AUROC (−0.00077 to 0.00308).

| Hybrid on 3,330 historical validation patients, including 605 deaths | Positive-class AP | AUROC |
|---|---:|---:|
| Matched refit, existing inputs | 0.65722 | 0.86173 |
| Archived incumbent | 0.65722 | 0.86173 |
| Matched refit, verified count and drug groups | 0.66402 | 0.86360 |

The hybrid kept the archived bedside branch and refitted the chart LightGBM, XGBoost and residual MLP with the same seeds, hyperparameters and four weights of 0.25. The medication hybrid gained 0.00680 AP (0.00199 to 0.01178) and 0.00186 AUROC (−0.00007 to 0.00379). The 1,000 paired bootstrap draws describe fixed predictions on the development partition, which also supplied neural early stopping. The medication candidate is saved for independent evaluation.

## Reproduce the experiments

The runner imports cohort, label and trajectory code from this repository, so `--corrected-root` and `--trajectory-root` both point at this checkout. Set the three environment variables described in the [README](../README.md#reproduce-the-corrected-benchmark). Every result in this report was reproduced exactly from commit `18d3288`; see the [reproducibility record](reproducibility.md). The run used Python 3.10.19, pandas 2.3.3, scikit-learn 1.7.2, LightGBM 4.7.0, XGBoost 3.2.0, PyTorch 2.7.1, and PyArrow 25.0.1.

```powershell
$raw = $env:ICU_DATA_DIR
$corrected = $env:ICU_CORRECTED_ROOT
$trajectory = $env:ICU_TRAJECTORY_ROOT
$out = "results/cohort_admission_reason_replay"
$runner = "src/experiments/run_cohort_admission_reason.py"
$common = @("--corrected-root", $corrected, "--trajectory-root", $trajectory,
            "--data-dir", $raw, "--output-dir", $out)
$archive = @("--bedside-dir", "$trajectory/results/bedside",
             "--trajectory-dir", "$trajectory/results/trajectory",
             "--benchmark-dir", "$corrected/results/corrected_001/corrected_benchmark",
             "--mafnet-config", "$corrected/results/corrected_001/configs/mafnet.yaml",
             "--device", "cuda")

python $runner @common inventory
python $runner @common audit-admission-reason
python $runner @common verify-incumbent @archive
python $runner @common select @archive
python $runner @common landmark-sensitivity
python $runner @common medication-folds --bedside-dir "$trajectory/results/bedside" --trajectory-dir "$trajectory/results/trajectory"
python $runner @common medication-hybrid @archive
python -m pytest -q tests/test_cohort_admission_reason.py
```

The original three-family selection SHA-256 was `600fc03a65d05c6bfff8fc3652e77c2171098970a4e83b0c78543beb1c94f4e8`. The current select command fits the archived hybrid recipe for A through D. Save the medication run directory as `$medRun` to include the frozen candidate in a subsequent fresh evaluation. The fitted models and patient-level data belong in ignored local run directories.

## Run with additional authorized data

Use a consolidated extract with complete ICU history, index-admission outcomes, and stable subject, admission, and stay identifiers. Provide the corrected source tables, including timed chart, lab, and infusion records, demographics and prior-admission diagnosis history, and the index-admission label export. If the extracts were recoded independently, obtain a validated local crosswalk before running. Apply it consistently across the raw and historical files. Pass any additional prior partition or cohort exports with repeatable `--historical-cohort` arguments. Each export must carry all three identifier columns.

The commands below use the variables from the preceding run. Set `$candidate` to the new extract and `$identityEvidence` to the provenance of its identifier mapping. Use `$reason = @()` for the cohort-only experiment. The deterministic stratified reservation writes the private manifest and hash before fitting. The following example includes frozen medication candidate M and requires the candidate pharmacy extract. For a cohort-only run, omit both medication flags.

```powershell
$medRun = $out
$out = "results/cohort_expansion"
$common = @("--corrected-root", $corrected, "--trajectory-root", $trajectory,
            "--data-dir", $raw, "--output-dir", $out)
$reason = @()  # Add --reason-item and its item ID for each usable, audited field.

python $runner @common inventory --new-data-dir $candidate --identity-evidence $identityEvidence
python $runner @common audit-admission-reason --new-data-dir $candidate
python $runner @common verify-incumbent @archive

$env:ICU_DATA_DIR = $candidate
python "$corrected/src/cohort_selection.py"
python "$corrected/src/extract_features.py" --enable-expanded-features
python "$corrected/tools/build_first6h_events.py" `
    --cohort-path "$candidate/processed/final_cohort.csv" `
    --icu-dir "$candidate/icu" --hosp-dir "$candidate/hosp" `
    --output-path "$candidate/processed/first6h_events.csv"
$env:ICU_DATA_DIR = $raw

python $runner @common prepare-new --new-data-dir $candidate --medication-orders @reason
python $runner @common select @archive --new-data-dir $candidate --medication-challenger-dir $medRun @reason
python $runner @common evaluate-fresh @archive --new-data-dir $candidate
```

Preparation freezes feature and source hashes. For a reason documented only in expansion, selection holds out a deterministic stratified quarter of the expansion patients (at least two) when both development subsets support the contrast. All feasible conditions are compared on those same patients. Historical validation supplies early stopping. Without adequate reason coverage the cohort-size comparison can still proceed. Selection ranks feasible challengers by AP with AUROC as tiebreaker. Fresh evaluation verifies the reserved patients, model artifacts and inputs. After interruption, rerun the same command with the same device. An OS lock serializes scoring, the receipt binds recovery to the frozen run, and a completed metrics file is published once. The fresh workflow has synthetic integration coverage. Independent clinical performance remains unmeasured.

If an audited reason is available and the inventory finds no unseen eligible patients, run the three-fold development analysis. It fits all feature transformations inside each training fold and scores each held-out training patient once. The historical validation partition supplies the same MLP early-stopping policy in all folds.

```powershell
python $runner @common development-folds --bedside-dir "$trajectory/results/bedside" `
    --trajectory-dir "$trajectory/results/trajectory" --device cuda @reason
```
