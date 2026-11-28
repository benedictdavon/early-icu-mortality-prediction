from __future__ import annotations

import pandas as pd

from cohort_selection import filter_eligible_stays, filter_first_stays
from feature_extraction.cohort import load_cohort
from feature_extraction.prediction_time import OBSERVATION_HOURS, prediction_time


T0 = pd.Timestamp("2025-01-01 08:00:00")  # intime for most fixtures; prediction time is T0 + 6h
H = pd.Timedelta(hours=1)


def _stay(stay_id, subject_id, hadm_id, intime, outtime):
    return {
        "stay_id": stay_id,
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "intime": pd.Timestamp(intime),
        "outtime": pd.Timestamp(outtime),
    }


def _run(stays, first_record, deathtimes, dods=None):
    """Run first-stay selection and then eligibility on synthetic inputs.

    first_record: {stay_id: earliest charttime}; stays without an entry have no records.
    deathtimes: {hadm_id: deathtime or None}.
    dods: {subject_id: dod} or None to omit the patients table.
    """
    icustays = pd.DataFrame(stays)
    icu_patients = icustays["subject_id"].nunique()
    first, _, _ = filter_first_stays(icustays, icu_patients)

    earliest_records = pd.DataFrame(
        {
            "stay_id": list(first_record.keys()),
            "earliest_record": pd.to_datetime(list(first_record.values())),
        }
    )
    admissions = pd.DataFrame(
        {
            "hadm_id": list(deathtimes.keys()),
            "deathtime": pd.to_datetime(list(deathtimes.values())),
        }
    )
    patients = None
    if dods is not None:
        patients = pd.DataFrame(
            {"subject_id": list(dods.keys()), "dod": pd.to_datetime(list(dods.values()))}
        )
    return filter_eligible_stays(first, earliest_records, admissions, patients)


def test_icu_exit_at_hour_5_is_excluded():
    stays = [_stay(1, 1, 101, T0, T0 + 5 * H)]
    cohort, counts = _run(stays, {1: T0}, {101: None})

    assert 1 not in set(cohort["stay_id"])
    assert counts["excluded_left_icu_before_prediction"] == 1
    assert counts["final_cohort"] == 0


def test_death_at_hour_4_is_excluded_even_with_later_outtime():
    stays = [_stay(1, 1, 101, T0, T0 + 10 * H)]
    cohort, counts = _run(stays, {1: T0}, {101: T0 + 4 * H})

    assert 1 not in set(cohort["stay_id"])
    assert counts["excluded_died_before_prediction"] == 1
    assert counts["excluded_left_icu_before_prediction"] == 0


def test_charted_events_before_intime_do_not_keep_early_exit():
    # Old rule: outtime - earliest_record = 7h >= 6h kept this stay.
    stays = [_stay(1, 1, 101, T0, T0 + 4 * H)]
    cohort, counts = _run(stays, {1: T0 - 3 * H}, {101: None})

    assert 1 not in set(cohort["stay_id"])
    assert counts["excluded_left_icu_before_prediction"] == 1


def test_earliest_record_does_not_make_an_eligible_stay_ineligible():
    # Records start 3h before intime; the stay still lasts to the prediction time.
    stays = [_stay(1, 1, 101, T0, T0 + 6 * H)]
    cohort, counts = _run(stays, {1: T0 - 3 * H}, {101: None})

    assert list(cohort["stay_id"]) == [1]
    assert counts["final_cohort"] == 1


def test_outtime_exactly_at_prediction_time_is_retained():
    stays = [_stay(1, 1, 101, T0, T0 + 6 * H)]
    cohort, counts = _run(stays, {1: T0}, {101: None})

    assert list(cohort["stay_id"]) == [1]
    assert counts["excluded_left_icu_before_prediction"] == 0


def test_death_exactly_at_prediction_time_is_retained():
    stays = [_stay(1, 1, 101, T0, T0 + 10 * H)]
    cohort, counts = _run(stays, {1: T0}, {101: T0 + 6 * H})

    assert list(cohort["stay_id"]) == [1]
    assert counts["excluded_died_before_prediction"] == 0


def test_patient_whose_first_stay_is_excluded_contributes_no_later_stay():
    stays = [
        _stay(20, 2, 201, T0, T0 + 5 * H),  # first stay: leaves ICU at hour 5
        _stay(21, 2, 202, T0 + 2 * 24 * H, T0 + 2 * 24 * H + 12 * H),  # later, otherwise eligible
    ]
    first_record = {20: T0, 21: T0 + 2 * 24 * H}
    deathtimes = {201: None, 202: None}
    cohort, counts = _run(stays, first_record, deathtimes)

    assert 2 not in set(cohort["subject_id"])
    assert 21 not in set(cohort["stay_id"])
    assert counts["first_icu_stays"] == 1
    assert counts["final_cohort"] == 0


def test_no_charted_records_is_excluded_and_counted():
    stays = [_stay(1, 1, 101, T0, T0 + 10 * H), _stay(2, 2, 102, T0, T0 + 10 * H)]
    cohort, counts = _run(stays, {1: T0}, {101: None, 102: None})

    assert list(cohort["stay_id"]) == [1]
    assert counts["excluded_no_records"] == 1


def test_dod_same_day_as_prediction_is_retained_and_previous_day_excluded():
    # Prediction times: subject 3 -> 2025-01-01 14:00; subject 4 -> 2025-01-02 02:00.
    stays = [
        _stay(30, 3, 301, T0, T0 + 10 * H),
        _stay(40, 4, 401, pd.Timestamp("2025-01-01 20:00"), pd.Timestamp("2025-01-02 12:00")),
    ]
    first_record = {30: T0, 40: pd.Timestamp("2025-01-01 20:00")}
    deathtimes = {301: None, 401: None}
    dods = {3: "2025-01-01", 4: "2024-12-31"}  # date-only; day-level comparison
    cohort, counts = _run(stays, first_record, deathtimes, dods)

    assert list(cohort["stay_id"]) == [30]
    assert counts["excluded_died_before_prediction"] == 1


def test_dod_is_ignored_when_patients_table_is_unavailable():
    stays = [_stay(40, 4, 401, pd.Timestamp("2025-01-01 20:00"), pd.Timestamp("2025-01-02 12:00"))]
    cohort, counts = _run(
        stays, {40: pd.Timestamp("2025-01-01 20:00")}, {401: None}, dods=None
    )

    assert list(cohort["stay_id"]) == [40]
    assert counts["excluded_died_before_prediction"] == 0


def test_exclusion_counts_are_mutually_exclusive_and_sum_to_first_stays():
    stays = [
        _stay(1, 1, 101, T0, T0 + 10 * H),                 # retained
        _stay(2, 2, 102, T0, T0 + 5 * H),                  # left ICU
        _stay(3, 3, 103, T0, T0 + 10 * H),                 # died
        _stay(4, 4, 104, T0, T0 + 10 * H),                 # no records
        _stay(5, 5, 105, T0, T0 + 4 * H),                  # left ICU and died; counted once
    ]
    first_record = {1: T0, 2: T0, 3: T0, 5: T0}
    deathtimes = {101: None, 102: None, 103: T0 + 2 * H, 104: None, 105: T0 + 3 * H}
    cohort, counts = _run(stays, first_record, deathtimes)

    assert counts["first_icu_stays"] == 5
    assert counts["final_cohort"] == 1
    assert counts["excluded_no_records"] == 1
    assert counts["excluded_left_icu_before_prediction"] == 2
    assert counts["excluded_died_before_prediction"] == 1
    excluded = (
        counts["excluded_no_records"]
        + counts["excluded_left_icu_before_prediction"]
        + counts["excluded_died_before_prediction"]
    )
    assert excluded + counts["final_cohort"] == counts["first_icu_stays"]


def test_cohort_keeps_earliest_record_and_drops_outcome_time_columns():
    stays = [_stay(1, 1, 101, T0, T0 + 10 * H)]
    cohort, _ = _run(stays, {1: T0 - H}, {101: T0 + 8 * H}, dods={1: "2025-02-01"})

    assert "earliest_record" in cohort.columns
    assert "deathtime" not in cohort.columns
    assert "dod" not in cohort.columns


def test_prediction_time_is_intime_plus_observation_window():
    assert OBSERVATION_HOURS == 6
    assert prediction_time(T0) == T0 + 6 * H
    series = pd.Series([T0, T0 + 24 * H])
    assert list(prediction_time(series)) == [T0 + 6 * H, T0 + 30 * H]


def test_load_cohort_window_end_uses_prediction_time(tmp_path):
    path = tmp_path / "cohort.csv"
    pd.DataFrame(
        {
            "stay_id": [1],
            "intime": [str(T0)],
            "outtime": [str(T0 + 10 * H)],
            "earliest_record": [str(T0)],
        }
    ).to_csv(path, index=False)

    cohort = load_cohort(str(path))

    assert cohort.loc[0, "window_end"] == prediction_time(T0)
