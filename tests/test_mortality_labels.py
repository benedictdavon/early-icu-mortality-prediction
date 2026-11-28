from __future__ import annotations

import pandas as pd
import pytest

from feature_extraction.labels import add_mortality_labels


def _features(rows):
    """rows: list of (subject_id, hadm_id, stay_id) for index ICU stays."""
    return pd.DataFrame(rows, columns=["subject_id", "hadm_id", "stay_id"]).assign(age=60)


def _write_deaths(directory, rows, columns=("subject_id", "hadm_id", "stay_id")):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=list(columns)).to_csv(directory / "_label_death.csv", index=False)
    return directory


def _admissions(rows):
    """rows: list of (subject_id, hadm_id, hospital_expire_flag)."""
    return pd.DataFrame(rows, columns=["subject_id", "hadm_id", "hospital_expire_flag"])


def test_survivor_with_later_death_gets_zero_for_index_stay(tmp_path):
    # Subject 10 survives index admission 1 and dies in later admission 3.
    features = _features([(10, 1, 100), (20, 2, 200)])
    label_dir = _write_deaths(tmp_path, [(10, 3, 300), (20, 2, 200)])

    out = add_mortality_labels(features, str(label_dir))

    assert out["mortality"].tolist() == [0, 1]


def test_death_in_index_admission_gets_one(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 100)])

    out = add_mortality_labels(features, str(label_dir))

    assert out["mortality"].tolist() == [1]


def test_output_keeps_keys_and_order(tmp_path):
    features = _features([(30, 5, 500), (10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 100)])

    out = add_mortality_labels(features, str(label_dir))

    assert out[["subject_id", "hadm_id", "stay_id"]].values.tolist() == [[30, 5, 500], [10, 1, 100]]
    assert out["mortality"].tolist() == [0, 1]
    assert "mortality" not in features.columns  # input frame is not mutated


def test_missing_file_raises(tmp_path):
    features = _features([(10, 1, 100)])
    empty_dir = tmp_path / "label"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="_label_death.csv"):
        add_mortality_labels(features, str(empty_dir))


def test_empty_death_file_raises(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [])

    with pytest.raises(ValueError, match="has no rows"):
        add_mortality_labels(features, str(label_dir))


@pytest.mark.parametrize("missing", ["subject_id", "hadm_id", "stay_id"])
def test_missing_key_column_raises(tmp_path, missing):
    features = _features([(10, 1, 100)])
    columns = [c for c in ("subject_id", "hadm_id", "stay_id") if c != missing]
    rows = [tuple({"subject_id": 10, "hadm_id": 1, "stay_id": 100}[c] for c in columns)]
    label_dir = _write_deaths(tmp_path, rows, columns=columns)

    with pytest.raises(ValueError, match=missing):
        add_mortality_labels(features, str(label_dir))


@pytest.mark.parametrize("bad_hadm", [None, "abc", 1.5])
def test_null_or_non_integer_keys_raise(tmp_path, bad_hadm):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, bad_hadm, 100), (20, 2, 200)])

    with pytest.raises(ValueError, match="hadm_id"):
        add_mortality_labels(features, str(label_dir))


def test_exact_duplicate_rows_raise(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 100), (10, 1, 100)])

    with pytest.raises(ValueError, match="duplicate row"):
        add_mortality_labels(features, str(label_dir))


def test_same_hadm_mapped_to_different_subject_raises(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 100), (11, 1, 101)])

    with pytest.raises(ValueError, match="more than one subject_id"):
        add_mortality_labels(features, str(label_dir))


def test_admission_with_several_icu_stays_labels_one(tmp_path):
    # A death file at ICU-stay grain can list two stays of the same admission.
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 100), (10, 1, 101)])

    out = add_mortality_labels(features, str(label_dir))

    assert out["mortality"].tolist() == [1]


def test_death_listed_for_other_stay_of_same_admission_raises(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 101)])

    with pytest.raises(ValueError, match="does not list the cohort's stay_id"):
        add_mortality_labels(features, str(label_dir))


def test_same_stay_mapped_to_two_admissions_raises(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 100), (10, 3, 100)])

    with pytest.raises(ValueError, match="more than one admission"):
        add_mortality_labels(features, str(label_dir))


def test_death_file_stay_disagreeing_with_cohort_raises(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 999)])

    with pytest.raises(ValueError, match="stay_id"):
        add_mortality_labels(features, str(label_dir))


def test_hadm_listed_under_other_subject_raises(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(11, 1, 100)])

    with pytest.raises(ValueError, match="different subject_id"):
        add_mortality_labels(features, str(label_dir))


def test_feature_rows_without_hadm_raise(tmp_path):
    features = _features([(10, None, 100)])
    label_dir = _write_deaths(tmp_path, [(10, 1, 100)])

    with pytest.raises(ValueError, match="hadm_id"):
        add_mortality_labels(features, str(label_dir))


def test_features_without_hadm_column_raise(tmp_path):
    features = _features([(10, 1, 100)]).drop(columns=["hadm_id"])
    label_dir = _write_deaths(tmp_path, [(10, 1, 100)])

    with pytest.raises(ValueError, match="hadm_id"):
        add_mortality_labels(features, str(label_dir))


def test_admissions_agreement_passes(tmp_path):
    features = _features([(10, 1, 100), (20, 2, 200)])
    label_dir = _write_deaths(tmp_path, [(10, 3, 300), (20, 2, 200)])
    admissions = _admissions([(10, 1, 0), (10, 3, 1), (20, 2, 1)])

    out = add_mortality_labels(features, str(label_dir), admissions=admissions)

    assert out["mortality"].tolist() == [0, 1]


def test_admissions_disagreement_raises(tmp_path):
    features = _features([(10, 1, 100), (20, 2, 200)])
    label_dir = _write_deaths(tmp_path, [(20, 2, 200)])
    # The flag says the index admission of subject 10 ended in death, the death file does not.
    admissions = _admissions([(10, 1, 1), (20, 2, 1)])

    with pytest.raises(ValueError, match="disagree with hospital_expire_flag for 1 of 2"):
        add_mortality_labels(features, str(label_dir), admissions=admissions)


def test_admissions_missing_index_admission_raises(tmp_path):
    features = _features([(10, 1, 100)])
    label_dir = _write_deaths(tmp_path, [(20, 2, 200)])
    admissions = _admissions([(10, 9, 0)])

    with pytest.raises(ValueError, match="no matching admission"):
        add_mortality_labels(features, str(label_dir), admissions=admissions)


def test_summary_reports_cohort_positives_and_checks(tmp_path, capsys):
    features = _features([(10, 1, 100), (20, 2, 200)])
    label_dir = _write_deaths(tmp_path, [(20, 2, 200)])

    add_mortality_labels(features, str(label_dir))
    out = capsys.readouterr().out
    assert "cohort=2, deaths=1, prevalence=50.00%" in out
    assert "not checked" in out

    add_mortality_labels(features, str(label_dir), admissions=_admissions([(10, 1, 0), (20, 2, 1)]))
    out = capsys.readouterr().out
    assert "Disagreements with hospital_expire_flag: 0" in out
