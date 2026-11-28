from __future__ import annotations

import pandas as pd
import pytest

from feature_extraction.demographics import (
    build_metastatic_cancer_flag,
    build_prior_diagnosis_features,
    eligible_prior_admissions,
    extract_metastatic_cancer_flag,
    extract_prior_diagnoses,
)


def _cohort(rows):
    """rows: (stay_id, subject_id, hadm_id, intime)."""
    frame = pd.DataFrame(rows, columns=["stay_id", "subject_id", "hadm_id", "intime"])
    frame["intime"] = pd.to_datetime(frame["intime"])
    return frame


def _admissions(rows):
    """rows: (subject_id, hadm_id, admittime, dischtime); dischtime None means unknown."""
    frame = pd.DataFrame(
        rows, columns=["subject_id", "hadm_id", "admittime", "dischtime"]
    )
    frame["admittime"] = pd.to_datetime(frame["admittime"], format="mixed")
    frame["dischtime"] = pd.to_datetime(frame["dischtime"], format="mixed")
    return frame


def _diagnoses(rows):
    """rows: (subject_id, hadm_id, icd_code, icd_version)."""
    return pd.DataFrame(rows, columns=["subject_id", "hadm_id", "icd_code", "icd_version"])


def _prior(cohort, admissions, diagnoses, stay_id=100):
    frame = build_prior_diagnosis_features(cohort, admissions, diagnoses)
    return frame.set_index("stay_id").loc[stay_id]


def _metastatic(cohort, admissions, diagnoses, stay_id=100):
    frame = build_metastatic_cancer_flag(cohort, admissions, diagnoses)
    return int(frame.set_index("stay_id").loc[stay_id, "prior_metastatic_cancer"])


# Index ICU stay 100 for subject 1: ICU admission 2020-01-10, index hospitalization 10
# started before ICU admission and was discharged after it.
ICU_STAY = [(100, 1, 10, "2020-01-10 12:00")]
INDEX_ADMISSION = (1, 10, "2020-01-08", "2020-01-20")


def test_completed_prior_admission_contributes_its_diagnoses():
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 5, "2019-11-01", "2019-11-10"),
    ])
    diagnoses = _diagnoses([
        (1, 5, "I10", 10),
        (1, 5, "E119", 10),
    ])

    row = _prior(_cohort(ICU_STAY), admissions, diagnoses)

    assert row["prev_dx_count_total"] == 2
    assert row["has_prior_diagnoses"] == 1
    assert row["prev_dx_circulatory_count"] == 1
    assert row["prev_dx_endocrine_metabolic_count"] == 1


def test_index_hospitalization_that_started_before_icu_contributes_nothing():
    admissions = _admissions([INDEX_ADMISSION])
    diagnoses = _diagnoses([(1, 10, "J189", 10)])

    row = _prior(_cohort(ICU_STAY), admissions, diagnoses)

    assert row["prev_dx_count_total"] == 0
    assert row["has_prior_diagnoses"] == 0
    assert row["prev_dx_respiratory_count"] == 0


def test_later_hospitalization_contributes_nothing():
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 20, "2020-03-01", "2020-03-05"),
    ])
    diagnoses = _diagnoses([(1, 20, "J189", 10)])

    row = _prior(_cohort(ICU_STAY), admissions, diagnoses)

    assert row["prev_dx_count_total"] == 0
    assert row["has_prior_diagnoses"] == 0


def test_admission_with_unknown_discharge_time_contributes_nothing():
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 30, "2019-10-01", None),
    ])
    diagnoses = _diagnoses([(1, 30, "J189", 10)])

    row = _prior(_cohort(ICU_STAY), admissions, diagnoses)

    assert row["prev_dx_count_total"] == 0
    assert row["has_prior_diagnoses"] == 0


def test_admission_overlapping_icu_admission_contributes_nothing():
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 40, "2020-01-09", "2020-01-11"),
    ])
    diagnoses = _diagnoses([(1, 40, "J189", 10)])

    row = _prior(_cohort(ICU_STAY), admissions, diagnoses)

    assert row["prev_dx_count_total"] == 0


def test_discharge_exactly_at_icu_admission_is_not_prior_history():
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 45, "2019-12-01", "2020-01-10 12:00"),
    ])
    diagnoses = _diagnoses([(1, 45, "J189", 10)])

    row = _prior(_cohort(ICU_STAY), admissions, diagnoses)

    assert row["prev_dx_count_total"] == 0


def test_audit_case_index_diagnosis_and_later_metastatic_code_yield_zero():
    # One index diagnosis plus a metastatic code on a later admission.
    cohort = _cohort(ICU_STAY)
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 20, "2020-03-01", "2020-03-05"),
    ])
    diagnoses = _diagnoses([
        (1, 10, "J189", 10),
        (1, 20, "C780", 10),
    ])

    row = _prior(cohort, admissions, diagnoses)

    assert row["prev_dx_count_total"] == 0
    assert _metastatic(cohort, admissions, diagnoses) == 0


def test_metastatic_code_on_index_admission_does_not_count():
    cohort = _cohort(ICU_STAY)
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 5, "2019-11-01", "2019-11-10"),
    ])
    diagnoses = _diagnoses([
        (1, 10, "C780", 10),
        (1, 5, "I10", 10),
    ])

    assert _metastatic(cohort, admissions, diagnoses) == 0


def test_metastatic_code_on_completed_prior_admission_counts():
    cohort = _cohort(ICU_STAY)
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 5, "2019-11-01", "2019-11-10"),
    ])
    diagnoses = _diagnoses([(1, 5, "C780", 10)])

    assert _metastatic(cohort, admissions, diagnoses) == 1


@pytest.mark.parametrize(
    "code,version,expected",
    [
        ("1970", 9, 1),   # MIMIC-IV dotless secondary lung neoplasm
        ("19889", "9", 1),  # string version, dotless
        ("197.0", 9, 1),  # dotted form still matches
        ("1990", 9, 1),   # disseminated malignancy
        ("1991", 9, 1),
        ("1992", 9, 0),   # 199.2 is not metastatic
        ("1950", 9, 0),
        ("C7B00", 10, 1),
        ("C50911", 10, 0),
    ],
)
def test_metastatic_matcher_handles_mimic_dotless_codes(code, version, expected):
    cohort = _cohort(ICU_STAY)
    admissions = _admissions([
        INDEX_ADMISSION,
        (1, 5, "2019-11-01", "2019-11-10"),
    ])
    diagnoses = _diagnoses([(1, 5, code, version)])

    assert _metastatic(cohort, admissions, diagnoses) == expected


def test_metastatic_flag_applies_only_to_stays_whose_history_contains_it():
    # Subject 2 has two ICU stays. Admission 23 is history for stay 202 only,
    # because it was discharged before stay 202 but after stay 201 started.
    cohort = _cohort([
        (201, 2, 21, "2020-01-10 12:00"),
        (202, 2, 22, "2020-03-10 12:00"),
    ])
    admissions = _admissions([
        (2, 21, "2020-01-08", "2020-01-20"),
        (2, 22, "2020-03-08", "2020-03-20"),
        (2, 23, "2020-01-25", "2020-02-05"),
    ])
    diagnoses = _diagnoses([(2, 23, "C780", 10)])

    flags = build_metastatic_cancer_flag(cohort, admissions, diagnoses)

    flag_by_stay = flags.set_index("stay_id")["prior_metastatic_cancer"]
    assert flag_by_stay.loc[201] == 0
    assert flag_by_stay.loc[202] == 1


def test_eligible_pairs_are_per_stay_and_exclude_index_and_ineligible_admissions():
    cohort = _cohort([
        (201, 2, 21, "2020-01-10 12:00"),
        (202, 2, 22, "2020-03-10 12:00"),
    ])
    admissions = _admissions([
        (2, 21, "2020-01-08", "2020-01-20"),
        (2, 22, "2020-03-08", "2020-03-20"),
        (2, 23, "2020-01-25", "2020-02-05"),
        (2, 24, "2019-10-01", None),
    ])

    pairs = eligible_prior_admissions(cohort, admissions)

    assert list(pairs.columns) == ["stay_id", "hadm_id"]
    assert sorted(map(tuple, pairs.to_numpy().tolist())) == [(202, 21), (202, 23)]


def test_stays_without_eligible_history_get_zero_rows():
    cohort = _cohort(ICU_STAY)
    admissions = _admissions([INDEX_ADMISSION])
    diagnoses = _diagnoses([(1, 10, "J189", 10)])

    prior = build_prior_diagnosis_features(cohort, admissions, diagnoses)
    flags = build_metastatic_cancer_flag(cohort, admissions, diagnoses)

    assert list(prior["stay_id"]) == [100]
    assert list(flags["stay_id"]) == [100]
    assert prior["prev_dx_count_total"].tolist() == [0]
    assert flags["prior_metastatic_cancer"].tolist() == [0]


def test_file_wrappers_read_discharge_times_and_apply_the_same_rule(tmp_path):
    (tmp_path / "_admissions.csv").write_text(
        "subject_id,hadm_id,admittime,dischtime\n"
        "1,10,2020-01-08 00:00:00,2020-01-20 00:00:00\n"
        "1,5,2019-11-01 00:00:00,2019-11-10 00:00:00\n"
        "1,20,2020-03-01 00:00:00,2020-03-05 00:00:00\n"
        "1,30,2019-10-01 00:00:00,\n",
        encoding="utf-8",
    )
    (tmp_path / "_diagnoses_icd.csv").write_text(
        "subject_id,hadm_id,icd_code,icd_version\n"
        "1,5,I10,10\n"
        "1,20,C780,10\n"
        "1,30,J189,10\n"
        "1,10,J189,10\n",
        encoding="utf-8",
    )
    cohort = _cohort(ICU_STAY)

    prior = extract_prior_diagnoses(cohort, str(tmp_path)).set_index("stay_id").loc[100]
    flags = extract_metastatic_cancer_flag(cohort, str(tmp_path)).set_index("stay_id")

    assert prior["prev_dx_count_total"] == 1
    assert prior["prev_dx_circulatory_count"] == 1
    assert flags.loc[100, "prior_metastatic_cancer"] == 0
