from __future__ import annotations

import pandas as pd

from features.provenance import (
    FEATURE_DICTIONARY_COLUMNS,
    feature_dictionary_dataframe,
    match_feature_name,
    validate_feature_provenance,
)


def test_feature_dictionary_has_required_schema_and_groups():
    dictionary = feature_dictionary_dataframe()

    assert list(dictionary.columns) == FEATURE_DICTIONARY_COLUMNS
    assert not dictionary.empty
    assert {
        "demographic",
        "vital",
        "lab",
        "diagnosis",
        "missingness",
        "derived_clinical",
        "trajectory",
        "measurement_process",
        "organ_dysfunction",
        "interaction",
    }.issubset(set(dictionary["feature_group"]))
    assert set(dictionary["leakage_risk"]).issubset(
        {"low", "medium", "high", "excluded"}
    )


def test_existing_feature_families_have_provenance_matches():
    feature_names = [
        "age",
        "gender_numeric",
        "bmi",
        "bmi_measured",
        "heart_rate_mean",
        "heart_rate_measured",
        "lactate_delta",
        "lactate_measured",
        "heart_rate_hour_6",
        "lactate_change_0to6",
        "has_prior_diagnoses",
        "prev_dx_respiratory_count",
        "shock_index",
        "has_tachypnea",
        "age_comorbidity",
        "lactate_mean_missing",
        "spo2_pct_change",
        "spo2_mean_dist_from_normal",
        "heart_rate_bin_5_6h_last",
        "heart_rate_bin_5_6h_count",
        "heart_rate_first",
        "heart_rate_slope_0_6h",
        "heart_rate_measurement_count_0_6h",
        "heart_rate_time_since_last_measurement_at_6h",
        "total_vital_measurements_0_6h",
        "cardiovascular_dysfunction",
        "organ_dysfunction_count",
        "age_x_shock_index",
        "resp_rate_x_spo2_deficit",
    ]

    result = validate_feature_provenance(feature_names)

    assert result["unmatched"] == []
    assert result["disallowed"] == []


def test_known_uncertain_legacy_feature_is_flagged_as_disallowed():
    result = validate_feature_provenance(["has_metastatic_cancer"])

    assert result["unmatched"] == []
    assert result["disallowed"] == ["has_metastatic_cancer"]
    assert match_feature_name("has_metastatic_cancer").leakage_risk == "high"


def test_prior_metastatic_cancer_is_allowed_as_prior_history_feature():
    result = validate_feature_provenance(["prior_metastatic_cancer"])

    assert result["unmatched"] == []
    assert result["disallowed"] == []
    entry = match_feature_name("prior_metastatic_cancer")
    assert entry.feature_name == "prior_metastatic_cancer"
    assert entry.leakage_risk == "low"
    assert entry.time_window_end == "ICU admission"


def test_checked_in_dictionary_marks_prior_metastatic_cancer_allowed():
    dictionary = pd.read_csv("docs/feature_dictionary.csv")
    row = dictionary.loc[dictionary["feature_name"] == "prior_metastatic_cancer"].iloc[0]

    assert row["leakage_risk"] == "low"
    assert bool(row["allowed_for_model"]) is True
    assert "completed prior admissions only" in row["aggregation"]


def test_checked_in_feature_dictionary_csv_matches_schema():
    dictionary = pd.read_csv("docs/feature_dictionary.csv")

    for column in FEATURE_DICTIONARY_COLUMNS:
        assert column in dictionary.columns
    assert not dictionary.empty
