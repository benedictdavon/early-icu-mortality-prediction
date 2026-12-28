# Leakage checklist

I check every result against this list before reporting it. Most items come from
a defect found in the [leakage audit](../reports/leakage_audit.md).

## Cohort and time window

- Use the first ICU stay per patient, chosen before eligibility filtering.
- The prediction time is ICU admission plus 6 hours. Keep only stays whose
  patient is alive and still in the ICU at that time.
- Use only data available by the prediction time: events charted in the first
  6 hours, and lab results only once they are stored (`storetime`).
- Take the label from the index admission's in-hospital death flag, never from
  a subject-level lookup.

## Features

- Do not use `mortality`, death time, discharge disposition, survival duration,
  or other outcome proxies as model features.
- Do not use `subject_id`, `hadm_id`, or `stay_id` as model features.
- Do not feed raw timestamps (`intime`, `outtime`, `admittime`, window ends)
  to any model branch.
- Build diagnosis history from earlier admissions only, not the index or later
  admissions.
- Convert temperatures to one unit (Celsius) before summarizing.
- Keep feature provenance documented in `docs/feature_dictionary.csv`.
- Use missingness indicators only if they come from measurements inside the
  six-hour window.

## Preprocessing

- Fit imputation, scaling, encoding, and feature selection on training rows only.
- Use one shared, patient-grouped split manifest for every model, and check its
  SHA-256 before training and evaluation.
- Preserve the binary target as `0`/`1`; never scale or transform it.

## Evaluation

- Choose early stopping, calibration, thresholds and model selection on
  validation rows only.
- Freeze model selection before any test scoring.
- Apply selected thresholds unchanged to the held-out test split.
- Write aggregate reports only; keep per-stay probabilities local.
- Report retrospective performance as experimental. It does not show that a model
  is ready for clinical use.

## Automated check

`tools/validate_corrected_inputs.py` checks the cohort, feature, event and
manifest files against each other and stops before training if they disagree:

```bash
python tools/validate_corrected_inputs.py \
  --cohort data/processed/final_cohort.csv \
  --features data/processed/extracted_features.csv \
  --features data/processed/extracted_features_expanded.csv \
  --events data/processed/first6h_events.csv \
  --manifest data/processed/split_manifest.csv \
  --report results/<run>/corrected_input_validation.json
```
