# External evaluation protocol: frozen MIMIC XGBoost bundles on eICU-CRD v2.0

Frozen on 2026-11-29, before any full-release eICU data was available on this machine
or inspected. The machine-readable version is
[`configs/external/eicu_external_v2.yaml`](../configs/external/eicu_external_v2.yaml).
`tools/eicu_external_v2.py` stores the hashes of this file and of that config. It
refuses to score if either one changes.

## Question

How well do the two frozen MIMIC-trained models rank eICU patients by six-hour
mortality risk, and how well do they estimate absolute risk? The modeling decision
is closed ([`shared_input_benchmark.md`](reports/shared_input_benchmark.md)):

| Bundle | Role | Inputs |
|---|---|---|
| `xgboost_primary` | Primary analysis | 3 static + 20 Tier 1 + 23 labs (264 tabular columns) |
| `xgboost_tier1_sensitivity` | Prespecified sensitivity | 3 static + 20 Tier 1 (126 columns) |

Weights, preprocessing and the original MIMIC Platt calibrators are used exactly as
saved. Each bundle's inference files are pinned by SHA-256 in the config. Nothing is
refit, tuned or recalibrated. Any recalibration would be a separate study.

## Data and release identity

- **Dataset:** eICU-CRD **v2.0** (PhysioNet, credentialed access). Required tables:
  `patient`, `nurseCharting`, `respiratoryCharting`, `lab`, `vitalPeriodic` and
  `vitalAperiodic`, as `.csv.gz` or `.csv`.
- **Integrity:** every required table must match the release's own `SHA256SUMS.txt`.
  This proves the files are intact copies, not that they are v2.0. The runner
  records the hash of `SHA256SUMS.txt`.
- **Identity:** the release must match what PhysioNet's v2.0 page states:
  - exactly 208 hospitals;
  - more than 200,000 unit stays;
  - more than 139,000 patients;
  - every non-null `hospitaldischargeyear` within 2014–2015.

  Exact counts are not public, so identity also rests on the demo audit below.
- **Demo:** eICU-CRD Demo **v2.0.1** at `data/eicu-crd-demo-2.0.1`. Its
  `SHA256SUMS.txt` (`eadde92e…`) verifies all 32 table files. The optional SQLite
  file is absent.

## Patient separation (gate: fail closed)

PhysioNet says the demo was "derived from" v2.0 and that "hospital and unit
identifiers have also been removed". It does not say whether patient and stay
identifiers are shared, so the runner checks it. No discharge-status or
discharge-location column is read during this check.

1. Every demo `patientunitstayid` must exist in the full release.
2. On every matched stay, 16 identity fields must agree exactly, and a missing value
   must match a missing value. The fields are `uniquepid`, the hospitalization ID,
   demographics, height and weight, the admission and discharge offsets, the year,
   the unit type, the visit number and the stay type. `hospitalid` and `wardid` are
   compared and reported but not required, because the demo removed or altered site
   identifiers.
3. Every demo hospitalization must map to exactly one full-release `uniquepid`, and
   it must be the demo's own.
4. Every demo `uniquepid` must map to exactly one full-release `uniquepid`.

If any check fails, the runner stops before reading any full-release outcome and
reports which check failed, with aggregate counts. Matching ID formats alone never
pass. When all checks pass, **every full-release stay of every demo patient is
removed**, including stays that are not in the demo.

## Cohort and denominators

The runner applies the spec v2 eICU cohort rules, through `shared_inputs.eicu_cohort`,
to the full release minus demo patients:

| Step | Rule |
|---|---|
| A0 | All unit stays in the full release |
| A1 | Remove every stay of every demo patient |
| A2 | First qualifying ICU unit stay per patient, ordered by discharge year, then within the hospitalization |
| A3 | Drop patients with an ambiguous first stay: more than one hospitalization in the earliest year, or no unit visit 1 |
| A4 | Keep stays with records in `nurseCharting`, `vitalPeriodic` or `vitalAperiodic` |
| A5 | Keep stays with a unit discharge at or after minute 360 (exactly 360 kept) |
| A6 | Drop deaths before minute 360 |
| A7 | Keep known outcomes only: `Expired` → 1, `Alive` → 0. Anything else is excluded and never coded as a survivor |
| A8 | Adult rule: drop recorded age < 18, applied after the outcome step; a missing age is kept |

**The primary denominator is A8.** Both bundles score every A8 stay. No stay is
dropped for missing inputs; XGBoost reads NaN natively.

**Inputs** are built with the spec v2 builders and the v2 lab-availability proxy:
- **Lab availability:** a result counts as available at `max(revised offset, draw + frozen MIMIC median)`.
- **Unresolved labs:** excluded, with no fallback.
- **Read window:** rows observed outside minutes 0–360 are dropped while reading, because they can never be eligible.

**Pre-inference checks.** Before any prediction the runner checks:
- the bundle file hashes;
- that each bundle's spec hash equals spec v2;
- tabular column names and order;
- temporal channel order;
- that lactate and every other excluded input are absent.

## Analyses

| Analysis | Population | Notes |
|---|---|---|
| **Primary** | A8 | Both bundles on the same patients |
| **S1, coincident-entry feeds** | Subset of A8, outcome-free | Spec v2 stay-level rule: flag a (hospitalid, channel group) pair whose in-window Tier 1 rows all have entry offset equal to observation offset, or that has fewer than 20 rows. Drop stays with an eligible observation from a flagged pair |
| **Stepdown removed** | A0–A8 rerun with `stepdown/other` stays removed before the first-stay choice | A different population with its own denominator |

**Profile vs population.** A profile difference (primary bundle − Tier 1 bundle) is
always computed on the same patients of one cohort. S1 and stepdown results carry
their own n and deaths and are never subtracted from the primary cohort's results.

## Metrics

**Primary metric:** AP of the primary bundle on the A8 cohort. For each cohort and
bundle the runner also reports:
- n, deaths and prevalence;
- AP, with a 95% CI;
- AUROC, with a 95% CI;
- Brier score;
- mean predicted vs observed risk;
- calibration intercept and slope from logistic recalibration;
- a reliability plot.

**Reliability bins** are equal-count, with 10 requested. Adjacent bins are merged
until each holds at least 10 deaths and 10 survivors.

**Calibration is reported as observed.** Under- or over-prediction is stated plainly
and not corrected.

**Paired profile differences** are reported for AP (the headline difference), AUROC
and Brier score.
- **Resamples:** 1,000 paired bootstrap resamples of patients (`uniquepid`, one stay
  per patient), seed 20261129, percentile 95% intervals.
- **One-class resamples:** skipped and counted.
- **One-class subsets:** report AP, AUROC and slope as not estimable.

**Interpretation.** eICU prevalence will differ from MIMIC's 18.2%. AP depends on
prevalence (a random model's AP equals prevalence), so the report gives AP alongside
prevalence and AUROC. Feature coverage (the % of stays with each channel) is reported
next to MIMIC training coverage, because missingness differs by source and site. The
MIMIC figures (OOF AP 0.560, development check 0.572) are context, not a hypothesis
test.

## Disclosure

No published number, and no cell behind a rate, may describe 1–9 patients:
- **Cohort flow:** a 1–9 step is merged into the next step.
- **Restricted cohorts:** shown only when they, the patients they remove or add, and
  those patients' deaths are each 0 or at least 10.
- **Coverage:** shown only when the covered and uncovered stay counts are each 0 or
  at least 10.
- **Reliability bins:** each holds at least 10 deaths and 10 survivors.

Row-level outputs stay under the gitignored `results/eicu_external_v2/`:
- cohort manifests;
- the demo-patient exclusion list;
- predictions.

The bundles also stay in gitignored local storage, because they contain MIMIC
patient lists.

## One look

`score` writes its outputs once. It refuses to overwrite an existing scored output
unless `--overwrite` is given, and it records the protocol hash in every output.
