# MAFNet branch features

MAFNet receives two tabular branches next to the temporal tensor: a **static** branch for pre-ICU demographics and prior history, and an **aggregate** branch for documented six-hour summaries. Both are resolved by one function, `resolve_branch_features` in [`src/data/branch_features.py`](../../src/data/branch_features.py). The benchmark variants `MAFNet-S` (static only), `MAFNet-T+S` and `MAFNet-Full` in [`run_corrected_benchmark.py`](../../src/experiments/run_corrected_benchmark.py), and the ablations in [`run_mafnet_ablations.py`](../../src/experiments/run_mafnet_ablations.py), all reach that function through `BranchFeaturePreprocessor`, so they share one static definition.

A column enters the aggregate branch only if it passes the allowlist below. Timestamps are never one-hot encoded or passed through. In run `corrected_001`, MAFNet-Full had `static_dim = 34` and `aggregate_dim = 1,722`.

## Static inputs

The static list is `DEFAULT_STATIC_FEATURE_CANDIDATES`. Only candidates present in the frame are used, in candidate order. It covers demographics (`age`, `gender`, `gender_numeric`, `bmi`) and pre-ICU prior history (`prev_dx_count_total`, the prior-diagnosis chapter counts, `has_prior_diagnoses`, `prior_metastatic_cancer`).

`REQUIRED_STATIC_FEATURE_COLUMNS` is the subset that must be present: `age`, `gender_numeric`, `prev_dx_count_total`, `prior_metastatic_cancer`. These are the columns the corrected extraction in `demographics.py` emits. If one is missing, `BranchFeaturePreprocessor.fit` raises and names it. If the legacy `has_metastatic_cancer` is present, the error also says it was renamed. Extracted features from before the rename therefore cannot enter training silently.

Static columns skip the aggregate rules. They still fail if they match an identifier or a leakage term.

## Aggregate allowlist

Every non-static column is an aggregate input only if it passes all of these:

1. It is not an identifier, including suffixed merge variants such as `subject_id_x`.
2. It is not a calendar field (`*_year`, `*_month`, `*_day`, `*_weekday`, `*_dow`, `*_hour_of_day`).
3. It is not a timestamp (see the rules below).
4. It has no leakage term (`mortality`, `death`, `outtime`, `duration_hours`, and the other terms in `schema.py`).
5. It is numeric or boolean. Strings are never one-hot encoded on the aggregate side.
6. Its registry entry (`FEATURE_PROVENANCE_REGISTRY` in [`provenance.py`](../../src/features/provenance.py), first match) is `allowed_for_model = True` with `leakage_risk = low`.
7. That entry's window ends at `6h` and its feature group is one of: `vital`, `lab`, `missingness`, `time_window`, `trajectory`, `instability`, `measurement_process`, `fluid_balance`, `derived_clinical`, `organ_dysfunction`, `interaction`.

Demographic and diagnosis groups describe pre-ICU history. They are static only. A feature that is registry-allowed but outside these groups is rejected as `not_six_hour_summary`.

Every allowlisted family is documented in [`feature_dictionary.csv`](../feature_dictionary.csv).

## Timestamp rule

A column counts as a timestamp if any of these holds:

- Its dtype is datetime.
- Its name contains `time` or `date`, or is one of `window_end*`, `earliest_record`, `admittime*`, `intime`, `outtime`. The exception is a numeric column that the registry lists as a six-hour summary, such as `heart_rate_time_to_first_measurement` or `heart_rate_time_since_last_measurement_at_6h`. These are durations in hours, not dates.
- It holds non-numeric values that all parse as dates. This catches timestamps stored under unhelpful names.

Timestamp columns therefore never reach the aggregate branch, so extra or edited metadata timestamps cannot change branch dimensions or values.

## Rejection reasons

Each rejected column gets exactly one reason. The reasons are checked in this order:

| Reason | Meaning |
| --- | --- |
| `identifier` | Subject, admission, or stay identifier, including suffixed variants |
| `calendar_field` | Calendar-derived field such as `anchor_year` |
| `timestamp` | Timestamp by dtype, name, or value (see above) |
| `leakage_term` | Target, outcome, or length-of-stay term |
| `non_numeric` | Non-numeric values that are not timestamps |
| `unknown_to_provenance` | No registry entry matches the name |
| `disallowed_by_provenance` | Registry entry is disallowed or high leakage risk, such as `has_metastatic_cancer` |
| `not_six_hour_summary` | Registry entry is outside the six-hour allowlist, such as pre-ICU history not in the static list |

The `rejected_reason_counts` and `rejected_columns` fields in `run_summary.json` record these results for each run.

When `resolve_branch_features` gets only column names, the dtype and value rules are skipped. Use it that way only for header-level audits.

## Recorded outputs

`run_summary.json` has a `branch_features` block. It lists the static and aggregate columns, the fitted feature names, `static_dim` and `aggregate_dim`, `rejected_reason_counts`, and `rejected_columns`. The fitted feature widths are checked against the transformed arrays, so a mismatch raises instead of passing silently.

## Known limits

- The `derived_clinical` pattern is broad. Names like `has_*` and `*_dysfunction` match it, so a numeric column with such a name is accepted as a derived clinical feature. String columns with those names are still rejected.
- `derived_clinical` and `clinical_interaction` may combine pre-ICU history with six-hour values. The window is recorded as "0h or pre-ICU" to "6h". This is allowed because both parts are available by hour six.
- All prior-history ICD-chapter counts and the deterministic age bins (`age_young_adult`, `age_middle_aged`, `age_elderly`, `age_very_elderly`) are in the static list. Interaction terms that mix in six-hour data, such as `age_x_shock_index`, are not.
