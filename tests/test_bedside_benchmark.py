import numpy as np
import pandas as pd
import pytest

from feature_extraction.bedside_signals import (
    additional_signals, admission_context, exam_records, infusion_records,
)


@pytest.fixture
def bedside_data(tmp_path):
    for dirname in ("icu", "hosp"):
        (tmp_path / dirname).mkdir()
    intime = pd.Timestamp("2150-01-01")
    cohort = pd.DataFrame({"subject_id": [1, 2], "hadm_id": [3, 4], "stay_id": [5, 6],
                           "intime": [intime, intime]})
    end = intime + pd.Timedelta(hours=6)
    late = end + pd.Timedelta(seconds=1)
    chart = pd.DataFrame([
        (5, 3, intime, intime, 220739, 2, "2"),
        (5, 3, intime, intime, 220739, 4, "4"),
        (5, 3, end, end, 220739, 1, "1"),
        (5, 3, end, late, 220739, 4, "4"),
        (5, 3, end, end, 223835, 0.4, "0.4"),
        (5, 3, end, end, 227121, None, "Brisk"),
        (5, 3, end, late, 227121, None, "Fixed"),
        (5, 2, end, end, 227121, None, "Sluggish"),
        (6, 4, end, end, 227121, None, "unmapped note"),
    ], columns=["stay_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum", "value"])
    chart.to_csv(tmp_path / "icu/_chartevents.csv", index=False)
    lab = pd.DataFrame([
        (1, 3, intime, end, 50820, 7.2),
        (1, 3, end, late, 50820, 7.4),
        (1, 4, end, end, 50820, 7.5),
        (1, 3, end, pd.NaT, 50820, 7.6),
    ], columns=["subject_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"])
    lab.to_csv(tmp_path / "hosp/_labevents.csv", index=False)
    infusions = pd.DataFrame([
        (5, 3, end, end, 221906, .1),
        (5, 3, end, late, 221289, .1),
        (6, 4, end, end, 221906, 0),
    ], columns=["stay_id", "hadm_id", "starttime", "storetime", "itemid", "rate"])
    infusions.to_csv(tmp_path / "icu/_inputevents.csv", index=False)
    return tmp_path, cohort


def test_available_bedside_measurements_only(bedside_data):
    raw, cohort = bedside_data
    frame = additional_signals(cohort, raw, chunksize=2)
    assert frame.loc[5, "gcs_eye__first"] == 3
    assert frame.loc[5, "gcs_eye__last"] == 1
    assert frame.loc[5, "gcs_eye__count"] == 2
    assert frame.loc[5, "fio2_percent__last"] == 40
    assert frame.loc[5, "blood_gas_ph__last"] == 7.2
    assert frame.loc[5, "blood_gas_ph__count"] == 1
    exams = exam_records(cohort, raw, chunksize=2)
    assert exams.loc[5, "pupil_right__brisk"] == 1
    assert exams.loc[5].sum() == 1
    assert exams.loc[6].sum() == 0
    drugs = infusion_records(cohort, raw, chunksize=1)
    assert drugs.loc[5, "norepinephrine__start_documented"] == 1
    assert drugs.to_numpy().sum() == 1


def test_context_uses_first_unit_and_known_admission(bedside_data):
    raw, cohort = bedside_data
    cohort.assign(first_careunit="A", last_careunit="B").to_csv(raw / "icu/_icustays.csv", index=False)
    cohort.assign(admittime=["2149-12-31", "2150-01-02"], admission_location="ED",
                  admission_type="urgent", discharge_location="future").to_csv(
        raw / "hosp/_admissions.csv", index=False,
    )
    context = admission_context(cohort, raw)
    assert list(context) == ["first_careunit", "admission_location", "admission_type", "hours_in_hospital_before_icu"]
    assert context.loc[5, "hours_in_hospital_before_icu"] == 24
    assert context.loc[6].isna().sum() == 3


def test_probability_join_checks_ids_labels_and_range(tmp_path):
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    from experiments.run_bedside_benchmark import aligned_probabilities
    frame = pd.DataFrame({"mortality": [1, 0]}, index=[2, 1])
    path = tmp_path / "probs.csv"
    reference = pd.DataFrame({"stay_id": [1, 2], "label": [0, 1], "probability": [.2, .9]})
    reference.to_csv(path, index=False)
    np.testing.assert_allclose(aligned_probabilities(path, frame), [.9, .2])
    for column, values in (("stay_id", [7, 2]), ("label", [1, 0]), ("probability", [.2, 1.1])):
        reference.assign(**{column: values}).to_csv(path, index=False)
        with pytest.raises(ValueError):
            aligned_probabilities(path, frame)


def test_quantile_encoding_is_finite_for_missing_ties_and_unseen_extremes():
    pytest.importorskip("torch")
    from models.tabular.bedside_resnet import encode_measurements, fit_knots
    train = np.array([[1, np.nan], [2, 5], [3, 5]], dtype="float32")
    held_out = np.array([[10, np.nan], [np.nan, 10]], dtype="float32")
    np.testing.assert_array_equal(
        encode_measurements(held_out, fit_knots(train)), [[0, 1, 1, 1], [1, 0, 0, 0]],
    )
