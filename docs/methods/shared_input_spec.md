# Shared-input specification (MIMIC-IV → eICU)

This document describes spec v1.

This step sits between the feasibility check and model training. It freezes the cohort, label,
input profiles and timing rules for a MAFNet / XGBoost / regularized logistic regression
comparison. The models are trained on MIMIC only and tested later on eICU. No model was fitted
and no eICU outcome was scored. Every number below is aggregate. Counts of 1–9 patients appear
as `<10`, and so does any figure from which such a count could be derived.

## Readiness decisions

| Profile | MIMIC-only training | Exact missing evidence |
|---|---|---|
| `tier1_sensitivity` (3 static + 20 Tier 1 channels) | **Ready** | None. The spec validates, and both MIMIC training and the eICU demo build 126 columns and a 24 × 20 grid in the same order (column-order SHA-256 `c2afe421…`). |
| `primary` (Tier 1 + 24 Tier 2 labs) | **Blocked** | No defensible eICU availability estimate for **lactate**. The frozen pathway rule rejects a MIMIC median taken from a faster pathway than the eICU source. The only MIMIC lactate item with training data, 50813, is in the Blood Gas category (analyzer results; median 3 min). Items 53154 (chemistry) and 52442 have no training rows. The eICU `lactate` pathway is undocumented, and its revised entry lags the draw by a median 26 min on the demo. Under the frozen rule, eICU lactate is always excluded, while MIMIC training would use it. Unblocking needs one of two things: (a) evidence of the eICU lactate pathway, or a turnaround from a matching pathway; or (b) an owner decision recorded as a new spec version, for example v2 without lactate. The other 23 labs are resolved. |

**Superseded for the primary profile.** The lactate block was resolved by option (b):
spec v2 ([`eicu_shared_inputs_v2.yaml`](../../configs/external/eicu_shared_inputs_v2.yaml))
drops lactate from both sources and leaves every other rule unchanged. The models were then
compared and frozen under v2 ([shared-input benchmark](../reports/shared_input_benchmark.md)). This report
is kept as the v1 record.

**External-test readiness (separate): not ready.** Two prerequisites remain: credentialed
eICU-CRD v2.0 access, and verified exclusion of demo patients at patient (`uniquepid`) level.
Neither is needed to finish this spec. Demo `hospitalid` values serve only as grouping keys of
uncertain meaning until their provenance is verified.

## Cohort and label (frozen)

eICU uses the repository's `filter_eligible_stays` through `external.eicu_adapter`:

- A stay is kept when its unit discharge is at or after minute 360. Exactly 360 is kept.
- A stay is excluded when death occurs before minute 360. Death is placed at
  `hospitaldischargeoffset` when the discharge status is `Expired`.
- Only `Expired` (1) and `Alive` (0) become labels. Any other value, including NULL, is an unknown
  outcome and is excluded. It never becomes a survivor.
- After those rules, a stay with a recorded age under 18 is excluded, because the MIMIC training
  population is adult (minimum age 19). A stay with missing age is kept, with age set to missing.

| eICU demo v2.0.1 step | Count |
|---|---:|
| First ICU stays (one per patient) | 1,841 |
| Excluded: ambiguous first stay (two or more hospitalizations in the earliest discharge year, or no unit visit 1) | 226 |
| Unambiguous first stays | 1,615 |
| Excluded before hour six (left the ICU, died, or no charted records) | 95 |
| **Eligible** | **1,520** |
| Excluded: unknown outcome | 20 |
| **Labeled** | **1,500 (131 deaths, 8.7%)** |
| Excluded: recorded age under 18 | <10 |
| **Final labeled adult denominator** | 1,500 minus <10 (exact count kept local in `validation.json`) |

**Reconciliation.** This matches the local feasibility report's (`docs/eicu_feasibility/`, not published) 1,500 stays and 131 deaths exactly.
That report's 22 unknown outcomes belong to the broader cohort (1,738 eligible → 1,716 labeled).
The `stepdown/other` sensitivity cohort uses the same rules.

**MIMIC cohort.** MIMIC uses the existing corrected cohort. The split manifest's content hash
(`2c325b2d…`) equals the frozen value. All 16,651 manifest stays are in the cohort, subjects
agree, and there is one stay per subject. The training split has 9,990 stays.

## Profiles and channels

[`configs/external/eicu_shared_inputs_v1.yaml`](../../configs/external/eicu_shared_inputs_v1.yaml)
lists 47 inputs in a fixed order: 3 static, 20 Tier 1 and 24 Tier 2. For each input it records:

- the unit or scale,
- the MIMIC item IDs,
- the eICU table and label,
- the conversion and valid range,
- the observation and availability times,
- the missing-value behavior.

It also carries forward 47 exclusions. A profile that names any of them is invalid.

**Model inputs.**

- **Tabular models:** for each channel, first, last, min, max and mean over distinct placement
  minutes (median at tied minutes), plus a binary `__observed` flag.
- **MAFNet:** 24 steps of 15 minutes holding the last value per step, with a mask. Minute 360
  joins step 23.
- **Shared source:** both are built from one eligible-event table per stay, so the three model
  families see the same observations.
- **Sizes:** primary has 270 tabular columns and a 24 × 44 grid. Tier 1 has 126 columns and a
  24 × 20 grid.

**Specific rules.**

- **GCS:** eye, verbal and motor stay separate and are never summed. Non-numeric text becomes
  missing.
- **GCS verbal in MIMIC:** rows keep their recorded valuenum. Training data confirm that
  "No Response-ETT" maps only to valuenum 1, so intubated patients score 1 in both sources.
- **RASS on eICU:** kept only where the same time charts `Sedation Scale = RASS`. Conflicting
  scale rows drop that time.
- **FiO2:** values between 0.2 and 1 are multiplied by 100 in both sources. Values outside 20–100
  are then dropped.
- **Temperature:** MIMIC item 223761 is converted from °F. eICU uses only the °C row.
- **Age:** eICU `'> 89'` becomes 90, matching the MIMIC cap.

**Counts and missingness.**

- Measurement-count features are **excluded**, because charting frequency differs across
  sources.
- The `__observed` flags are **included**, so all three model families get the same information.
  This is a known shift: GCS is observed in 88–89% of MIMIC training stays but about 40% of eICU
  demo stays, and RASS in 68% vs 14%. Read any eICU result with that shift in view.

eICU percentages below use the final labeled adult demo denominator.

| Order | Channel | Group | Unit | MIMIC item(s) | eICU source | MIMIC train % | eICU demo % | MIMIC median of stay means |
|---:|---|---|---|---|---|---:|---:|---:|
| 1 | age | static | years | see config | patient | ≥99 | ≥99 | |
| 2 | sex_male | static | binary | see config | patient | ≥99 | ≥99 | |
| 3 | hours_in_hospital_before_icu | static | hours | see config | patient | ≥99 | ≥99 | |
| 4 | heart_rate | vital | bpm | 220045 | nurseCharting: Heart Rate | 96.2 | 84.2 | 83.7 |
| 5 | resp_rate | vital | breaths/min | 220210 | nurseCharting: Respiratory Rate | 95.6 | 80.4 | 18.3 |
| 6 | nibp_systolic | vital | mmHg | 220179 | nurseCharting: Non-Invasive BP Systolic | 78.4 | 79.7 | 119.4 |
| 7 | nibp_diastolic | vital | mmHg | 220180 | nurseCharting: Non-Invasive BP Diastolic | 78.4 | 79.7 | 66.5 |
| 8 | nibp_mean | vital | mmHg | 220181 | nurseCharting: Non-Invasive BP Mean | 78.3 | 74.1 | 79.4 |
| 9 | spo2 | vital | % | 220277 | nurseCharting: O2 Saturation | 95.9 | 71.2 | 97.7 |
| 10 | temperature_c | vital | Celsius | 223762, 223761 | nurseCharting: Temperature (C) | 88.2 | 79.8 | 36.7 |
| 11 | abp_systolic | arterial | mmHg | 220050 | nurseCharting: Invasive BP Systolic | 28.4 | 13.3 | 116.3 |
| 12 | abp_diastolic | arterial | mmHg | 220051 | nurseCharting: Invasive BP Diastolic | 28.4 | 13.3 | 60.5 |
| 13 | abp_mean | arterial | mmHg | 220052 | nurseCharting: Invasive BP Mean | 28.5 | 12.6 | 79.8 |
| 14 | gcs_eye | neuro | score 1-4 | 220739 | nurseCharting: Eyes | 88.7 | 40.7 | 4.0 |
| 15 | gcs_verbal | neuro | score 1-5 | 223900 | nurseCharting: Verbal | 88.4 | 40.3 | 5.0 |
| 16 | gcs_motor | neuro | score 1-6 | 223901 | nurseCharting: Motor | 88.1 | 40.7 | 6.0 |
| 17 | rass | neuro | score -5..4 | 228096 | nurseCharting: Sedation Score | 68.0 | 14.2 | 0.0 |
| 18 | fio2_percent | respiratory | % | 223835 | respiratoryCharting: FiO2 | 39.0 | 23.4 | 56.0 |
| 19 | o2_flow | respiratory | L/min | 223834 | respiratoryCharting: LPM O2 | 36.5 | 12.4 | 3.0 |
| 20 | tidal_volume_set | respiratory | mL | 224684 | respiratoryCharting: Tidal Volume (set) | 28.7 | 11.2 | 480.0 |
| 21 | peak_inspiratory_pressure | respiratory | cmH2O | 224695 | respiratoryCharting: Peak Insp. Pressure | 32.5 | 5.5 | 20.0 |
| 22 | plateau_pressure | respiratory | cmH2O | 224696 | respiratoryCharting: Plateau Pressure | 23.2 | 4.7 | 17.0 |
| 23 | resp_rate_total | respiratory | breaths/min | 224690 | respiratoryCharting: Total RR | 31.4 | 9.5 | 17.5 |

| Order | Lab | MIMIC item | Valid pairs | Patients | Median (IQR) min | Status | MIMIC train % | eICU revised-only % | eICU two-term % |
|---:|---|---|---:|---:|---|---|---:|---:|---:|

**MIMIC-side checks.**

- Training coverage matches the feasibility figures: heart rate 96%, GCS 89%, RASS 68%,
  creatinine 56%.
- Lab rows on training patients carry the expected unit 100% of the time.
- Every MIMIC item ID resolves in the local dictionaries.

## Lab timing

**MIMIC.** Recorded availability is enforced. The draw must fall in the window, with
`charttime <= storetime <= cutoff`. Labs are placed at storetime.

**eICU.** The available minute is
`max(labresultrevisedoffset, labresultoffset + frozen MIMIC median)`. A row is used only if the
draw falls in minutes 0–360 and the available minute is at or before 360. Rows are excluded,
with no fallback, in these cases:

- the draw time is missing,
- the revised time is missing,
- the revised time comes before the draw,
- the unit is not accepted,
- the value is out of range,
- the lab's turnaround is unresolved.

**This is an assumption.** A MIMIC median cannot show when an individual eICU result became
available. The second term only stops a result being used at its draw time where the revised
offset merely repeats the draw time.

**Turnaround table.**
[`configs/external/mimic_lab_turnaround_v1.json`](../../configs/external/mimic_lab_turnaround_v1.json)
holds the median of `storetime − charttime` minutes for training-split index stays.

- **Population:** draws in the first six ICU hours, with `hadm_id` either the index admission or
  null.
- **Values:** valuenum inside the channel's valid range.
- **Storetime is not restricted to the cutoff.** Restricting it would have lowered the medians
  by 1–4 minutes. The table records both figures.
- **Duplicates and revisions:** exact duplicates are dropped, and the earliest storetime is kept
  per `(specimen_id, itemid)`. The training data contain no revisions, no missing storetimes and
  no negative lags.
- **Resolved when:** at least 100 valid pairs, at least 50 patients, and no pathway objection.

**Table columns.**

- **MIMIC train %:** coverage among MIMIC training stays.
- **eICU revised-only %:** coverage using the revised-entry time alone. It is withheld ("—") when
  it differs from two-term coverage by fewer than 10 stays.
- **eICU two-term %:** coverage under the frozen rule.

| 25 | creatinine | 50912 | 7,161 | 6,505 | 65 (53–83) | resolved | 56.1 | 32.6 | 30.8 |
| 26 | glucose | 50931 | 6,099 | 5,483 | 67 (55–84.5) | resolved | 47.8 | 33.3 | 31.5 |
| 27 | sodium | 50983 | 6,835 | 6,114 | 66 (54–84) | resolved | 52.8 | 33.9 | 32.1 |
| 28 | potassium | 50971 | 6,859 | 6,140 | 66 (54–84) | resolved | 52.9 | 34.3 | 32.3 |
| 29 | chloride | 50902 | 7,255 | 6,546 | 65 (53–83) | resolved | 56.4 | 31.5 | 29.7 |
| 30 | bicarbonate | 50882 | 7,121 | 6,475 | 66 (53–84) | resolved | 55.8 | 29.9 | 28.1 |
| 31 | anion_gap | 50868 | 6,968 | 6,336 | 66 (54–85) | resolved | 54.6 | 25.7 | 24.3 |
| 32 | wbc | 51301 | 7,969 | 6,377 | 31 (20–47) | resolved | 59.6 | — | 27.1 |
| 33 | hemoglobin | 51222 | 8,003 | 6,387 | 31 (20–46) | resolved | 59.8 | — | 31.1 |
| 34 | hematocrit | 51221 | 8,458 | 6,612 | 31 (20–46) | resolved | 62.0 | — | 31.1 |
| 35 | platelets | 51265 | 8,098 | 6,422 | 32 (20–48) | resolved | 59.9 | — | 26.4 |
| 36 | bilirubin_total | 50885 | 2,365 | 2,242 | 72 (58–97) | resolved | 18.5 | — | 12.4 |
| 37 | alkaline_phosphatase | 50863 | 2,386 | 2,261 | 72 (58–97) | resolved | 18.8 | — | 11.4 |
| 38 | inr | 51237, 51675 | 6,953 | 5,485 | 48 (36–65) | resolved | 50.0 | — | 12.7 |
| 39 | **lactate** | 50813 | 7,052 | 4,238 | 3 (2–5), not used | **unresolved** | 42.3 | 13.2 | 0.0 |
| 40 | alt | 50861 | 2,404 | 2,278 | 73 (59–98) | resolved | 18.9 | — | 11.6 |
| 41 | ast | 50878 | 2,417 | 2,289 | 73 (59–98) | resolved | 19.0 | — | 12.1 |
| 42 | albumin | 50862 | 1,437 | 1,380 | 75 (59–108) | resolved | 11.0 | 14.3 | 13.6 |
| 43 | calcium_total | 50893 | 5,800 | 5,259 | 67 (55–85) | resolved | 45.8 | 30.4 | 28.6 |
| 44 | magnesium | 50960 | 5,921 | 5,370 | 67 (55–85) | resolved | 46.4 | 18.5 | 17.7 |
| 45 | phosphate | 50970 | 5,794 | 5,254 | 67 (55–85) | resolved | 45.7 | — | 11.2 |
| 46 | ptt | 51275 | 6,944 | 5,484 | 48 (36–66) | resolved | 49.9 | — | 9.7 |
| 47 | rdw | 51277 | 7,959 | 6,370 | 31 (20–46) | resolved | 59.6 | — | 23.8 |

max crosswalk diff 0.29999999999999893 two-term cost range 0.09999999999999964 2.1000000000000014
{'rule': 'stay-level', 'stays_kept_in_S1': 700, 'pct_of_labeled_kept': 46.8, 'stays_dropped_vital_feed': 463, 'stays_dropped_arterial_feed': 145, 'stays_dropped_neuro_feed': 271, 'stays_dropped_respiratory_feed': 375, 'rejected_alternative_hospital_level_kept': 213}

**Reconciliation with the earlier crosswalk.** On the crosswalk's own broader cohort of 1,716
stays, the spec's revised-only rule reproduces each lab's crosswalk coverage to within 0.3
points. The small drops come from the new valid ranges. The two-term rule then costs 0.1–2.1
points per resolved lab. The labeled adult cohort differs from the 1,716-stay cohort by
removing ambiguous first stays, unknown outcomes and recorded ages under 18.

## Coincident-entry sensitivity rule (S1)

This rule covers charted Tier 1 feeds only. For labs, the two-term rule is the treatment. S1 is
frozen in the config and uses timestamps only, never outcomes.

**Flagging.** For each `(hospitalid, channel group)` pair, where the groups are vital, arterial,
neuro and respiratory, the pair is flagged when either:

- every in-window entry offset equals its observation offset, or
- it has fewer than 20 rows, so its entry times can't be checked.

**S1 cohort.** S1 drops a stay when any of its own eligible Tier 1 observations comes from a
flagged pair, and scores the rest.

| Channel group | Hospitals with rows | Flagged: entry always equals observation | Flagged: fewer than 20 rows |
|---|---:|---:|---:|
| Vital | 185 | 55 | 14 |
| Arterial | 96 | 47 | 26 |
| Neuro | 142 | 47 | 33 |
| Respiratory | 143 | 77 | 40 |

**Demo result.** S1 keeps 700 stays, about 47% of the labeled adult demo cohort. That share is
specific to the demo, where each `hospitalid` has only about 10–14 stays, so the full release
will differ.

**Rejected alternatives:**

- Pooling by table flags only 52 hospitals for `nurseCharting`. A hospital with interfaced vitals
  but hand-entered GCS would escape the flag.
- Dropping whole flagged hospitals would keep only 213 stays.

## Validation actually run

**`tools/eicu_shared_spec.py validate`** ran on the frozen config, with the eICU demo and MIMIC
training data:

- The spec has no structural problems.
- An injected excluded input is rejected.
- Channel order is deterministic for both profiles.
- On both MIMIC training (9,990 stays) and the eICU demo:
  - the tabular columns equal the spec order;
  - shuffled rows give identical features;
  - tabular and temporal features mark the same channels as observed;
  - no excluded input is present.
- MIMIC builds 9,990 × 270 and 9,990 × 24 × 44 for primary, and 9,990 × 126 and 9,990 × 24 × 20
  for Tier 1. The column-order hashes match eICU (primary `76001fa6…`, Tier 1 `c2afe421…`).

**Tests:** `tests/test_shared_inputs.py` (16) and `tests/test_eicu_adapter.py` (17) pass, and so
does the full suite. The tests cover:

- unit discharge at minutes 359, 360 and 361, and death at minutes 359 and 360;
- unknown and non-standard outcomes, which are never coded as survivors;
- the adult rule and missing age;
- a chart entry at minute 300 entered at minute 420;
- a lab drawn at minute 340 that becomes available after the cutoff;
- missing and inconsistent lab timestamps;
- no fallback for an unresolved lab, and the pathway rule;
- MIMIC labs placed at storetime, and the MIMIC static builder;
- paired, unpaired, conflicting and duplicate RASS scales;
- °F→°C, FiO2 fraction→%, the wrong-unit rule, GCS integer and range checks, and age `'> 89'`;
- exclusion rejection and profile nesting and order;
- config values matching the code.

**Feasibility regression:** rerunning `tools/eicu_demo_feasibility.py` into scratch reproduced
the preserved crosswalk value for value (`DataFrame.equals`). It also left every preserved
aggregate unchanged, adding only the new `eligible_before_outcome` key.

## Reproduce

```bash
PY=python   # the environment from the README setup; the recorded run used Python 3.10.19
CFG=configs/external/eicu_shared_inputs_v1.yaml
$PY tools/eicu_shared_spec.py turnaround --config $CFG --mimic-dir data --output configs/external/mimic_lab_turnaround_v1.json
$PY tools/eicu_shared_spec.py validate --config $CFG --demo-dir data/eicu-crd-demo-2.0.1 --mimic-dir data \
    --output-dir docs/eicu_feasibility/spec_v1
$PY -m pytest -q tests/test_shared_inputs.py tests/test_eicu_adapter.py
```

Rerunning `turnaround` must reproduce the pinned table hash. If it doesn't, `validate` refuses to
load the spec.

## Revision and hashes

The source revision is `fe260b5`, plus the files listed below, which were then
uncommitted. They were committed unchanged, with these hashes, in `89b50b6`. Hashes are SHA-256
after normalizing line endings to LF, which is what the loader checks. A raw `sha256sum` on a
CRLF checkout will differ.

| File | SHA-256 (LF-normalized) | In the public repository |
|---|---|---|
| `configs/external/eicu_shared_inputs_v1.yaml` | `6841dc36233aee73e17f95cc80f645d9a81550f0fd41e5cf295ff1cb0efee2e5` | yes |
| `configs/external/mimic_lab_turnaround_v1.json` | `053bd896717969faf7427625dd4b0125faeb72334adab115680c2fa520b56fd8` | yes (aggregate) |
| `src/external/shared_inputs.py` | `5d3c11bc98d9f2a8a6d93a4995ecdd0c086b0c833d01ae837421e89564322e61` | yes |
| `src/external/eicu_adapter.py` | `974d99716e53ed33013f2e79ab7a8d39d8b750ab2699f96cd7bee0e254e8ab59` | yes |
| `tools/eicu_shared_spec.py` | `a7e9e22e10b252a31915a58b1841fd5f81e537713d24c6b09aaa4edaa8cd5810` | yes |
| `tests/test_shared_inputs.py` | `235f3f154af4fb7046ca8b165cbbd273651fe3387eb01eecb713c2f8c5fd500c` | yes |
| `tests/test_eicu_adapter.py` | `9f515de6f3948a8a45e65eb35c639027616e0eacd3ef1a0b57698686e9442c4e` | yes |
| `src/external/__init__.py`, `tools/eicu_demo_feasibility.py`, `tools/eicu_importance_by_status.py` | — | yes |
| `docs/methods/shared_input_spec.md` (this report) | — | yes |
| `docs/eicu_feasibility/` (incl. `spec_v1/validation.json`) | — | no, local (`docs/*` ignored); regenerate with `tools/eicu_demo_feasibility.py` and the `validate` command above |
| `data/eicu-crd-demo-2.0.1/`, MIMIC `data/` | — | no, local (`data/` ignored) |

These files were committed together, because the tests load the config and the table and
fail without them. The pre-push hook blocks `data/`
paths, `.csv`, `.gz` and model files, but not `.yaml` or `.json` under `configs/`.

**Adapter changes since the feasibility run:**

- `eligible_cohort` also reports `eligible_before_outcome`.
- `paired_sedation_scores` now keeps agreeing duplicate scale rows at one time. Conflicting rows
  are still dropped.

Neither change altered a preserved feasibility number.
