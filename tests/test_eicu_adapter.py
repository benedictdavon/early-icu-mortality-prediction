"""Synthetic edge cases for the eICU feasibility adapter. No real rows."""

import numpy as np
import pandas as pd
import pytest

from external.eicu_adapter import (
    age_years, eligible_cohort, eligible_observations, fahrenheit_to_celsius,
    half_hour_bin, numeric_or_nan, paired_sedation_scores, quarter_hour_step, select_index_stays,
)


def stay(uid, pid, hs, *, visit=1, admit=-60, unit_out=1000, hosp_out=5000, status="Alive",
         year=2014, unittype="MICU", staytype="admit"):
    return dict(patientunitstayid=uid, uniquepid=pid, patienthealthsystemstayid=hs,
                unitvisitnumber=visit, hospitaladmitoffset=admit, unitdischargeoffset=unit_out,
                hospitaldischargeoffset=hosp_out, hospitaldischargestatus=status,
                hospitaldischargeyear=year, unittype=unittype, unitstaytype=staytype)


def cohort_for(rows, records=None):
    patient = pd.DataFrame(rows)
    index, flow = select_index_stays(patient)
    stays = set(patient.patientunitstayid) if records is None else records
    cohort, counts = eligible_cohort(index, stays)
    return index, cohort, {**flow, **counts}


def test_repeat_stay_never_replaces_ineligible_first_stay():
    # First unit stay leaves at minute 200; the later unit stay of the same
    # hospitalization would qualify but must not replace it.
    index, cohort, counts = cohort_for([
        stay(1, "p1", 10, visit=1, admit=-60, unit_out=200),
        stay(2, "p1", 10, visit=2, admit=-2000, unit_out=4000),
    ])
    assert index.patientunitstayid.tolist() == [1]
    assert cohort.empty
    assert counts["excluded_left_icu_before_prediction"] == 1
    assert counts["repeat_unit_stays_excluded"] == 1


def test_first_stay_follows_hospital_admit_offset_not_ids():
    index, _, _ = cohort_for([
        stay(9, "p1", 10, visit=1, admit=-30),
        stay(3, "p1", 10, visit=2, admit=-900),
    ])
    assert index.patientunitstayid.tolist() == [9]


def test_two_hospitalizations_in_one_year_are_flagged():
    index, _, counts = cohort_for([
        stay(1, "p1", 10, year=2014), stay(2, "p1", 11, year=2014), stay(3, "p2", 12, year=2014),
        stay(4, "p2", 13, year=2015),
    ])
    flags = index.set_index("uniquepid").ambiguous_hospital_order
    assert flags["p1"] and not flags["p2"]
    assert index.set_index("uniquepid").loc["p2", "patientunitstayid"] == 3
    assert counts["ambiguous_hospital_order"] == 1


@pytest.mark.parametrize("unit_out,kept", [(359, False), (360, True), (361, True)])
def test_unit_discharge_boundary_matches_repository(unit_out, kept):
    _, cohort, _ = cohort_for([stay(1, "p1", 10, unit_out=unit_out)])
    assert (len(cohort) == 1) is kept


@pytest.mark.parametrize("death,kept", [(359, False), (360, True)])
def test_death_before_cutoff_excluded(death, kept):
    _, cohort, _ = cohort_for([stay(1, "p1", 10, unit_out=2000, hosp_out=death, status="Expired")])
    assert (len(cohort) == 1) is kept
    if kept:
        assert cohort.mortality.tolist() == [1]


def test_missing_discharge_status_is_unknown_outcome():
    _, cohort, counts = cohort_for([stay(1, "p1", 10, status=np.nan), stay(2, "p2", 11)])
    assert cohort.stay_id.tolist() == [2]
    assert counts["excluded_unknown_outcome"] == 1


def test_stay_without_records_excluded():
    _, cohort, counts = cohort_for([stay(1, "p1", 10), stay(2, "p2", 11)], records={2})
    assert cohort.stay_id.tolist() == [2]
    assert counts["excluded_no_records"] == 1


def exam_rows():
    return pd.DataFrame({
        "patientunitstayid": [1, 1, 1, 1, 1],
        "nursingchartoffset": [300, 350, -5, 360, 361],
        "nursingchartentryoffset": [420, 350, 10, 360, 361],
        "value": [3, 4, 2, 1, 1],
    })


def eligible(rows, **kwargs):
    _, cohort, _ = cohort_for([stay(1, "p1", 10)])
    return eligible_observations(rows, cohort, offset_col="nursingchartoffset", **kwargs)


def test_exam_entered_after_cutoff_is_excluded():
    out = eligible(exam_rows(), entry_col="nursingchartentryoffset")
    reasons = dict(zip(out.nursingchartoffset, out.exclusion_reason))
    assert reasons[300] == "available_after_cutoff"     # charted 300, entered 420
    assert pd.isna(reasons[350])                          # valid in-window exam
    assert reasons[-5] == "outside_window"                # before ICU admission
    assert pd.isna(reasons[360])                          # exactly at the cutoff
    assert reasons[361] == "outside_window"


def test_valid_exam_reaches_expected_bins():
    out = eligible(exam_rows(), entry_col="nursingchartentryoffset")
    kept = out.loc[out.exclusion_reason.isna()].set_index("nursingchartoffset")
    assert kept.loc[350, "value"] == 4
    assert half_hour_bin([kept.loc[350, "hours_from_admit"]]).tolist() == [11]
    assert quarter_hour_step([kept.loc[350, "hours_from_admit"]]).tolist() == [23]
    assert half_hour_bin([kept.loc[360, "hours_from_admit"]]).tolist() == [11]
    assert half_hour_bin([0.4]).tolist() == [0]


def test_entry_before_observation_is_excluded():
    rows = pd.DataFrame({"patientunitstayid": [1], "nursingchartoffset": [100],
                         "nursingchartentryoffset": [90]})
    out = eligible(rows, entry_col="nursingchartentryoffset")
    assert out.exclusion_reason.tolist() == ["storetime_before_charttime"]


def test_source_without_entry_time_policies():
    rows = pd.DataFrame({"patientunitstayid": [1], "nursingchartoffset": [100]})
    assumed = eligible(rows, entry_col=None, policy="observation_time")
    excluded = eligible(rows, entry_col=None, policy="exclude")
    assert assumed.exclusion_reason.isna().all()
    assert excluded.exclusion_reason.tolist() == ["missing_storetime"]


def test_unavailable_measurement_yields_no_rows():
    rows = exam_rows().iloc[0:0]
    out = eligible(rows, entry_col="nursingchartentryoffset")
    assert out.empty


def test_conversions():
    assert fahrenheit_to_celsius(pd.Series([98.6])).round(1).tolist() == [37.0]
    assert age_years(["> 89", "45", None]).tolist()[:2] == [90, 45]
    assert numeric_or_nan(pd.Series(["Unable to score due to medication", "4"])).isna().tolist() == [True, False]


def test_sedation_score_needs_rass_scale_at_same_time():
    nurse = pd.DataFrame({
        "patientunitstayid": [1, 1, 1, 1],
        "nursingchartoffset": [10, 10, 20, 20],
        "nursingchartcelltypevallabel": ["Sedation Scale/Score/Goal"] * 4,
        "nursingchartcelltypevalname": ["Sedation Scale", "Sedation Score", "Sedation Scale", "Sedation Score"],
        "nursingchartvalue": ["RASS", "-2", "SAS", "4"],
    })
    out = paired_sedation_scores(nurse).set_index("nursingchartoffset")
    assert out.loc[10, "value"] == -2
    assert pd.isna(out.loc[20, "value"])
