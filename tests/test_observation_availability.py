"""Observation-window and availability rules for tabular extraction (synthetic only)."""

from __future__ import annotations

import pandas as pd
import pytest

from feature_extraction.expanded_features import (
    build_expanded_long_events,
    extract_expanded_event_features,
    load_expanded_feature_config,
)
from feature_extraction.labs import (
    calculate_bmi,
    extract_inr,
    extract_lab_results_parallel,
    extract_urine_output,
    process_lab_batch,
)
from feature_extraction.vitals import extract_vital_signs_parallel
from feature_extraction.observation_eligibility import (
    classify_observation_events,
    exclusion_counts,
    format_exclusion_table,
    lookback_hours_from_config,
    select_observation_events,
    validate_lookback_hours,
)
from feature_extraction.time_windows import extract_early_window_features


T0 = pd.Timestamp("2025-01-01 00:00:00")  # ICU intime for the synthetic stay


def _at(hours: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(hours=hours)


def _text(hours: float) -> str:
    return _at(hours).strftime("%Y-%m-%d %H:%M:%S")


def _cohort() -> pd.DataFrame:
    # One stay, prediction time = intime + 6h
    return pd.DataFrame(
        {
            "stay_id": [1],
            "subject_id": [100],
            "hadm_id": [1001],
            "intime": [T0],
            "outtime": [T0 + pd.Timedelta(days=2)],
            "window_end": [T0 + pd.Timedelta(hours=6)],
        }
    )


def _lab_frame(rows) -> pd.DataFrame:
    """Build lab events from (charttime_h, storetime, hadm_id, valuenum) rows.

    ``storetime`` may be an hour offset, None (missing), or a raw string.
    """
    storetimes = []
    for _, store, _, _ in rows:
        if store is None:
            storetimes.append(pd.NaT)
        elif isinstance(store, str):
            storetimes.append(store)
        else:
            storetimes.append(_at(store))
    return pd.DataFrame(
        {
            "subject_id": [100] * len(rows),
            "hadm_id": [hadm for _, _, hadm, _ in rows],
            "charttime": [_at(charted) for charted, _, _, _ in rows],
            "storetime": storetimes,
            "itemid": [50813] * len(rows),
            "valuenum": [value for _, _, _, value in rows],
        }
    )


def _select_labs(rows, lookback_hours=0.0):
    return select_observation_events(
        _lab_frame(rows),
        _cohort(),
        key_col="subject_id",
        source="lab",
        lookback_hours=lookback_hours,
    )


# ---------------------------------------------------------------------------
# Shared helper: pure rules
# ---------------------------------------------------------------------------


def test_sample_drawn_72h_before_intime_is_not_eligible():
    eligible, counts = _select_labs([(-72, -71, 1001, 5.0)])

    assert eligible.empty
    assert counts["outside_window"] == 1
    assert counts["eligible"] == 0


def test_result_drawn_hour3_with_storetime_hour7_is_excluded():
    eligible, counts = _select_labs([(3, 7, 1001, 2.0)])

    assert eligible.empty
    assert counts["available_after_cutoff"] == 1


def test_storetime_exactly_at_hour6_is_retained_in_final_bin():
    eligible, counts = _select_labs([(5, 6, 1001, 3.0)])

    assert len(eligible) == 1
    assert counts["eligible"] == 1
    assert eligible.iloc[0]["availability_time"] == _at(6)
    assert eligible.iloc[0]["hours_from_admit"] == pytest.approx(6.0)


def test_drawn_hour3_released_hour4_has_availability_time_hour4():
    eligible, _ = _select_labs([(3, 4, 1001, 4.0)])

    assert len(eligible) == 1
    assert eligible.iloc[0]["availability_time"] == _at(4)
    assert eligible.iloc[0]["hours_from_admit"] == pytest.approx(4.0)


def test_missing_and_invalid_storetime_are_excluded_and_counted():
    eligible, counts = _select_labs(
        [(2, None, 1001, 1.0), (2, "not-a-time", 1001, 1.0)]
    )

    assert eligible.empty
    assert counts["missing_storetime"] == 2
    assert counts["input"] == 2


def test_storetime_before_charttime_is_excluded_and_counted():
    eligible, counts = _select_labs([(3, 2, 1001, 1.0)])

    assert eligible.empty
    assert counts["storetime_before_charttime"] == 1


def test_lab_with_different_nonnull_admission_is_excluded():
    eligible, counts = _select_labs([(2, 2.5, 1002, 1.0)])

    assert eligible.empty
    assert counts["admission_mismatch"] == 1


def test_null_admission_lab_inside_window_is_kept():
    eligible, counts = _select_labs([(2, 2.5, None, 1.0)])

    assert len(eligible) == 1
    assert counts["admission_mismatch"] == 0
    assert counts["eligible"] == 1


def test_lookback_two_hours_admits_minus_1_5_but_not_minus_3():
    rows = [(-1.5, -1.0, 1001, 1.0), (-3.0, -2.9, 1001, 2.0)]

    default_eligible, default_counts = _select_labs(rows)
    eligible, counts = _select_labs(rows, lookback_hours=2)

    assert default_eligible.empty
    assert eligible["valuenum"].tolist() == [1.0]
    assert counts["outside_window"] == 1
    assert default_counts["outside_window"] == 2


def test_chartevent_with_storetime_after_cutoff_is_excluded_and_placed_at_charttime():
    chart = pd.DataFrame(
        {
            "stay_id": [1, 1],
            "charttime": [_at(5), _at(1)],
            "storetime": [_at(6.5), _at(1)],
            "itemid": [220045, 220045],
            "valuenum": [90.0, 80.0],
        }
    )

    eligible, counts = select_observation_events(
        chart, _cohort(), key_col="stay_id", source="chart"
    )

    assert counts["available_after_cutoff"] == 1
    assert eligible["valuenum"].tolist() == [80.0]
    assert eligible.iloc[0]["availability_time"] == _at(1)


def test_classification_is_per_variable_counts_only():
    labs = _lab_frame([(-72, -71, 1001, 5.0), (2, 2.5, 1001, 1.0)])
    labs["variable"] = "lactate"

    classified = classify_observation_events(
        labs, _cohort(), key_col="subject_id", source="lab"
    )
    table = exclusion_counts(classified, by="variable")
    lines = format_exclusion_table(table)

    assert table.loc["lactate", "input"] == 2
    assert table.loc["lactate", "eligible"] == 1
    assert table.loc["lactate", "outside_window"] == 1
    assert lines == [
        "lactate: input=2, eligible=1, missing_charttime=0, admission_mismatch=0, "
        "outside_window=1, missing_storetime=0, storetime_before_charttime=0, "
        "available_after_cutoff=0"
    ]


def test_lookback_must_be_finite_and_non_negative():
    with pytest.raises(ValueError):
        validate_lookback_hours(-1)
    with pytest.raises(ValueError):
        validate_lookback_hours(float("nan"))


def test_lookback_defaults_to_zero_and_repository_config_is_zero():
    assert lookback_hours_from_config({}) == 0.0
    assert lookback_hours_from_config({"observation_window": {"lookback_hours": 2}}) == 2.0
    assert lookback_hours_from_config(load_expanded_feature_config()) == 0.0


# ---------------------------------------------------------------------------
# Real extractors on synthetic CSVs in tmp_path
# ---------------------------------------------------------------------------


def _write_inputs(tmp_path):
    hosp = tmp_path / "hosp"
    icu = tmp_path / "icu"
    hosp.mkdir()
    icu.mkdir()

    lab_rows = [
        # subject, hadm, charttime, storetime, itemid, valuenum
        (100, 1001, _text(-72), _text(-71), 50813, 9.0),  # 72h before intime
        (100, 1001, _text(-1.5), _text(-1.0), 50813, 1.5),  # inside a 2h lookback
        (100, 1001, _text(-3), _text(-2.9), 50813, 3.3),  # outside a 2h lookback
        (100, 1001, _text(3), _text(7), 50813, 7.0),  # released after the cutoff
        (100, 1001, _text(3), _text(4), 50813, 4.0),  # drawn 3h, released 4h
        (100, 1001, _text(5), _text(6), 50813, 6.0),  # released exactly at 6h
        (100, 1001, _text(1), _text(1.2), 50912, 1.1),  # creatinine, hour 1
        (100, 1002, _text(0.5), _text(0.6), 50813, 99.0),  # other admission
        (100, 1001, _text(-72), _text(-71), 51237, 9.0),  # INR, stale
        (100, 1001, _text(3), _text(7), 51237, 8.0),  # INR, released after cutoff
        (100, 1001, _text(2), _text(2.5), 51237, 1.2),  # INR, eligible
    ]
    pd.DataFrame(
        lab_rows,
        columns=["subject_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"],
    ).to_csv(hosp / "_labevents.csv", index=False)

    chart_rows = [
        # subject, hadm, stay, charttime, storetime, itemid, valuenum
        (100, 1001, 1, _text(0.5), _text(0.5), 220045, 80.0),  # heart rate, hour 0
        (100, 1001, 1, _text(2), _text(8), 220045, 150.0),  # released after cutoff
        (100, 1001, 1, _text(-72), _text(-72), 220045, 40.0),  # stale
        (100, 1001, 1, _text(2), _text(2.1), 226559, 100.0),  # urine, eligible
        (100, 1001, 1, _text(3), _text(7), 226559, 300.0),  # urine, after cutoff
        (100, 1001, 1, _text(-72), _text(-72), 226559, 500.0),  # urine, stale
    ]
    pd.DataFrame(
        chart_rows,
        columns=[
            "subject_id",
            "hadm_id",
            "stay_id",
            "charttime",
            "storetime",
            "itemid",
            "valuenum",
        ],
    ).to_csv(icu / "_chartevents.csv", index=False)
    return hosp, icu


def test_hour_window_extractor_applies_window_availability_and_admission(tmp_path):
    hosp, icu = _write_inputs(tmp_path)

    result = extract_early_window_features(_cohort(), str(icu), str(hosp))
    row = result.iloc[0]

    # 72h-old, after-cutoff and other-admission rows never reach hour 0
    assert pd.isna(row["lactate_hour_0"])
    assert pd.isna(row["lactate_hour_3"])
    # Released at hour 4 -> hour 4 bin; released exactly at 6 -> hour 6 bin
    assert row["lactate_hour_4"] == pytest.approx(4.0)
    assert row["lactate_hour_6"] == pytest.approx(6.0)
    # Storetime is the timing for labs; creatinine drawn and released at hour 1
    assert row["creatinine_hour_1"] == pytest.approx(1.1)
    # Charted rows: the hour-0 measurement is kept, the post-cutoff one is not
    assert row["heart_rate_hour_0"] == pytest.approx(80.0)
    assert pd.isna(row["heart_rate_hour_2"])


def test_hour_window_extractor_lookback_admits_pre_icu_result_into_hour_zero(tmp_path):
    hosp, icu = _write_inputs(tmp_path)

    default_row = extract_early_window_features(_cohort(), str(icu), str(hosp)).iloc[0]
    lookback_row = extract_early_window_features(
        _cohort(), str(icu), str(hosp), lookback_hours=2
    ).iloc[0]

    assert pd.isna(default_row["lactate_hour_0"])
    # Released at -1.0h, inside the 2h lookback; the -3h draw is not used
    assert lookback_row["lactate_hour_0"] == pytest.approx(1.5)


def test_pool_wrappers_apply_rules_end_to_end(tmp_path):
    # The pipeline calls these two multiprocessing wrappers; run them once.
    hosp, icu = _write_inputs(tmp_path)

    labs = extract_lab_results_parallel(_cohort(), str(hosp)).iloc[0]
    assert labs["lactate_measured"] == 1
    assert labs["lactate_min"] == pytest.approx(4.0)  # released at hour 4
    assert labs["lactate_max"] == pytest.approx(6.0)  # released at hour 6

    chart = pd.read_csv(icu / "_chartevents.csv", parse_dates=["charttime", "storetime"])
    vitals = extract_vital_signs_parallel(_cohort(), chart).iloc[0]
    assert vitals["heart_rate_measured"] == 1
    assert vitals["heart_rate_max"] == pytest.approx(80.0)


def test_inr_summary_excludes_stale_and_post_cutoff_results(tmp_path):
    hosp, _ = _write_inputs(tmp_path)

    inr = extract_inr(_cohort(), str(hosp)).iloc[0]

    assert inr["inr_measured"] == 1
    assert inr["inr_mean"] == pytest.approx(1.2)
    assert inr["inr_max"] == pytest.approx(1.2)


def test_urine_summary_excludes_stale_and_post_cutoff_measurements(tmp_path):
    _, icu = _write_inputs(tmp_path)

    urine = extract_urine_output(_cohort(), str(icu)).iloc[0]

    assert urine["urine_output_measured"] == 1
    assert urine["urine_output_total"] == pytest.approx(100.0)


def test_lab_batch_summary_excludes_stale_and_post_cutoff_results():
    labs = _lab_frame(
        [(-72, -71, 1001, 9.0), (3, 7, 1001, 7.0), (2, 2.5, 1001, 2.0)]
    )
    eligible, _ = select_observation_events(
        labs, _cohort(), key_col="subject_id", source="lab"
    )
    cohort_dict = _cohort().set_index("subject_id")[["intime", "window_end"]].to_dict("index")

    summary = process_lab_batch("lactate", [50813], eligible, [100], cohort_dict).iloc[0]

    assert summary["lactate_measured"] == 1
    assert summary["lactate_max"] == pytest.approx(2.0)
    assert summary["lactate_mean"] == pytest.approx(2.0)


def test_lab_batch_with_only_stale_results_reports_not_measured():
    labs = _lab_frame([(-72, -71, 1001, 9.0)])
    eligible, _ = select_observation_events(
        labs, _cohort(), key_col="subject_id", source="lab"
    )
    cohort_dict = _cohort().set_index("subject_id")[["intime", "window_end"]].to_dict("index")

    summary = process_lab_batch("lactate", [50813], eligible, [100], cohort_dict).iloc[0]

    assert summary["lactate_measured"] == 0
    assert pd.isna(summary["lactate_max"])


def test_bmi_uses_only_weights_released_before_the_cutoff():
    cohort = _cohort().assign(window_end_bmi=T0 + pd.Timedelta(hours=6))
    height = {"stay_id": 1, "charttime": _at(1), "storetime": _at(1), "itemid": 226730, "valuenum": 70.0}

    released_late = pd.DataFrame(
        [height, {"stay_id": 1, "charttime": _at(2), "storetime": _at(7), "itemid": 226531, "valuenum": 180.0}]
    )
    released_in_time = pd.DataFrame(
        [height, {"stay_id": 1, "charttime": _at(2), "storetime": _at(2), "itemid": 226531, "valuenum": 180.0}]
    )

    late_bmi = calculate_bmi(cohort, released_late).iloc[0]
    in_time_bmi = calculate_bmi(cohort, released_in_time).iloc[0]

    assert late_bmi["bmi_measured"] == 0
    assert pd.isna(late_bmi["bmi"])
    assert in_time_bmi["bmi_measured"] == 1
    assert in_time_bmi["bmi"] == pytest.approx(25.83, rel=1e-3)


def test_expanded_lab_events_are_placed_at_storetime(tmp_path):
    hosp = tmp_path / "hosp"
    hosp.mkdir()
    pd.DataFrame(
        {
            "subject_id": [100],
            "hadm_id": [1001],
            "charttime": [_text(3)],
            "storetime": [_text(4)],
            "itemid": [50813],
            "valuenum": [2.5],
        }
    ).to_csv(hosp / "_labevents.csv", index=False)
    chart = pd.DataFrame(
        {
            "stay_id": [1],
            "charttime": [_at(1)],
            "storetime": [_at(1)],
            "itemid": [999999],  # not a configured vital
            "valuenum": [1.0],
        }
    )

    events = build_expanded_long_events(_cohort(), chart, str(hosp))

    lab = events[events["source"] == "lab"].iloc[0]
    assert lab["charttime"] == _at(4)
    assert lab["variable"] == "lactate"


def test_expanded_event_features_reject_nonzero_lookback(tmp_path):
    hosp = tmp_path / "hosp"
    hosp.mkdir()
    chart = pd.DataFrame(
        {
            "stay_id": [1],
            "charttime": [_at(1)],
            "storetime": [_at(1)],
            "itemid": [220045],
            "valuenum": [80.0],
        }
    )

    with pytest.raises(ValueError, match="do not support lookback_hours"):
        extract_expanded_event_features(
            _cohort(), chart, str(hosp), config={}, lookback_hours=2
        )
