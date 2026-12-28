"""Shared MAFNet branch feature definitions.

The static list and the six-hour aggregate allowlist are defined here once. The
static-only, temporal + static, and full MAFNet configurations all resolve their
branch inputs through `resolve_branch_features`, so the static inputs cannot
differ between them. See docs/methods/mafnet_branch_features.md for the rules.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable

import pandas as pd

from data.schema import assert_no_leakage_columns, has_obvious_leakage_risk, is_identifier_column
from features.provenance import match_feature_name


DEFAULT_STATIC_FEATURE_CANDIDATES = (
    "age",
    "age_very_elderly",
    "very_elderly_flag",
    "gender_numeric",
    "gender_f",
    "gender_m",
    "gender",
    "bmi",
    "prev_dx_count_total",
    "prior_diagnosis_count",
    "prev_dx_respiratory_count",
    "respiratory_diagnosis_count",
    "prev_dx_circulatory_count",
    "circulatory_diagnosis_count",
    "prev_dx_nervous_sensory_count",
    "nervous_sensory_diagnosis_count",
    "prior_metastatic_cancer",
    "metastatic_cancer_flag",
    "has_prior_diagnoses",
    "has_prior_diagnoses_flag",
    # Remaining ICD-chapter counts from completed prior admissions (section 2)
    # and deterministic age bins: static patient history, not six-hour data.
    "prev_dx_infectious_parasitic_count",
    "prev_dx_neoplasms_count",
    "prev_dx_endocrine_metabolic_count",
    "prev_dx_blood_disorders_count",
    "prev_dx_mental_disorders_count",
    "prev_dx_digestive_count",
    "prev_dx_genitourinary_count",
    "prev_dx_pregnancy_childbirth_count",
    "prev_dx_skin_subcutaneous_count",
    "prev_dx_musculoskeletal_connective_count",
    "prev_dx_congenital_anomalies_count",
    "prev_dx_perinatal_conditions_count",
    "prev_dx_symptoms_signs_illdefined_count",
    "prev_dx_injury_poisoning_count",
    "prev_dx_external_causes_count",
    "prev_dx_factors_health_status_count",
    "prev_dx_other_icd9_count",
    "prev_dx_other_icd10_count",
    "prev_dx_unknown_count",
    "age_young_adult",
    "age_middle_aged",
    "age_elderly",
)

# Columns that the corrected extraction always emits (see demographics.py). A
# feature frame without them is stale or was built by a different pipeline.
REQUIRED_STATIC_FEATURE_COLUMNS = (
    "age",
    "gender_numeric",
    "prev_dx_count_total",
    "prior_metastatic_cancer",
)

# Legacy column names that the corrected pipeline no longer emits.
LEGACY_STATIC_FEATURE_COLUMNS = {"has_metastatic_cancer": "prior_metastatic_cancer"}

# Registry feature groups whose observation window is the first six hours.
# Demographic and diagnosis groups describe pre-ICU history and are static only.
SIX_HOUR_SUMMARY_GROUPS = frozenset(
    {
        "vital",
        "lab",
        "missingness",
        "time_window",
        "trajectory",
        "instability",
        "measurement_process",
        "fluid_balance",
        "derived_clinical",
        "organ_dysfunction",
        "interaction",
    }
)

REJECTION_REASONS = (
    "identifier",
    "calendar_field",
    "timestamp",
    "leakage_term",
    "non_numeric",
    "unknown_to_provenance",
    "disallowed_by_provenance",
    "not_six_hour_summary",
)

_CALENDAR_NAME = re.compile(r"(^|_)(year|month|day|weekday|dayofweek|dow|hour_of_day)$")
_TIMESTAMP_NAME = re.compile(r"time|date|window_end|earliest_record|admittime|intime|outtime")


def _is_six_hour_summary(entry) -> bool:
    return (
        entry is not None
        and entry.allowed_for_model
        and entry.leakage_risk == "low"
        and entry.time_window_end == "6h"
        and entry.feature_group in SIX_HOUR_SUMMARY_GROUPS
    )


def _is_numeric_dtype(dtype) -> bool:
    return pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype)


def _looks_like_timestamp(series: pd.Series) -> bool:
    """True when every sampled non-null value parses as a date and none is numeric."""
    values = series.dropna().astype(str).head(50)
    if values.empty:
        return False
    if pd.to_numeric(values, errors="coerce").notna().any():
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(values, errors="coerce")
    return bool(parsed.notna().all())


def _rejection_reason(column: str, frame: pd.DataFrame | None, target_col: str) -> str | None:
    """Return why a non-static column cannot feed the aggregate branch, or None.

    Checks run in a fixed order and each column gets the first reason that applies.
    Dtype rules run only when `frame` is given; name-only input skips them.
    """
    dtype = None if frame is None else frame.dtypes[column]
    lowered = column.lower()
    entry = match_feature_name(column)
    numeric = dtype is None or _is_numeric_dtype(dtype)

    if is_identifier_column(column):
        return "identifier"
    if _CALENDAR_NAME.search(lowered):
        return "calendar_field"
    if dtype is not None and pd.api.types.is_datetime64_any_dtype(dtype):
        return "timestamp"
    # Timing-named numeric summaries (e.g. heart_rate_time_to_first_measurement) are
    # kept only when the registry lists them as six-hour summaries.
    if _TIMESTAMP_NAME.search(lowered) and not (numeric and _is_six_hour_summary(entry)):
        return "timestamp"
    if has_obvious_leakage_risk(column, target_col=target_col):
        return "leakage_term"
    if not numeric:
        return "timestamp" if _looks_like_timestamp(frame[column]) else "non_numeric"
    if entry is None:
        return "unknown_to_provenance"
    if not (entry.allowed_for_model and entry.leakage_risk == "low"):
        return "disallowed_by_provenance"
    if not _is_six_hour_summary(entry):
        return "not_six_hour_summary"
    return None


def resolve_branch_features(
    data: pd.DataFrame | Iterable[str],
    *,
    static_candidates: Iterable[str] = DEFAULT_STATIC_FEATURE_CANDIDATES,
    target_col: str = "mortality",
) -> tuple[list[str], list[str], dict[str, str]]:
    """Split feature columns into static inputs, aggregate inputs, and rejections.

    `data` is a DataFrame (dtype and value checks run) or an iterable of column
    names (name and registry checks only). Static candidates come first, in
    candidate order. Every other column is either an aggregate input or appears in
    `rejected` with exactly one reason from REJECTION_REASONS.

    This function does not raise on missing columns. Schema validation belongs to
    the caller (see BranchFeaturePreprocessor).
    """
    frame = data if isinstance(data, pd.DataFrame) else None
    columns = list(data.columns) if frame is not None else list(data)
    if len(set(columns)) != len(columns):
        raise ValueError("branch feature columns must be unique")

    present = set(columns)
    static_columns = [col for col in dict.fromkeys(static_candidates) if col in present]
    assert_no_leakage_columns(static_columns, target_col=target_col)
    static_set = set(static_columns)

    aggregate_columns: list[str] = []
    rejected: dict[str, str] = {}
    for column in columns:
        if column in static_set:
            continue
        reason = _rejection_reason(column, frame, target_col)
        if reason is None:
            aggregate_columns.append(column)
        else:
            rejected[column] = reason
    return static_columns, aggregate_columns, rejected
