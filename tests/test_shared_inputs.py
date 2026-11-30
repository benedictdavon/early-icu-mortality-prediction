"""Synthetic tests for shared-input spec v1. No real rows; the frozen config is not data."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from external import shared_inputs as si

CONFIG = Path(__file__).resolve().parents[1] / "configs/external/eicu_shared_inputs_v1.yaml"


@pytest.fixture(scope="module")
def spec():
    return si.load_spec(CONFIG)


def channel(spec, name):
    return next(c for c in spec["static_channels"] + spec["channels"] if c["name"] == name)


def patient_row(uid, pid, hs, *, visit=1, unit_out=1000, hosp_out=5000, status="Alive", year=2014,
                admit=-60, age="60", gender="Male", hospitalid=1):
    return dict(patientunitstayid=uid, uniquepid=pid, patienthealthsystemstayid=hs, unitvisitnumber=visit,
                hospitaladmitoffset=admit, unitdischargeoffset=unit_out, hospitaldischargeoffset=hosp_out,
                hospitaldischargestatus=status, hospitaldischargeyear=year, unittype="MICU", unitstaytype="admit",
                age=age, gender=gender, hospitalid=hospitalid)


def cohort_of(spec, rows):
    patient = pd.DataFrame(rows)
    return si.eicu_cohort(spec, patient, set(patient.patientunitstayid))


# --- config ------------------------------------------------------------------

def test_profiles_are_deterministic_and_nested(spec):
    primary = si.feature_names(spec, "primary")
    tier1 = si.feature_names(spec, "tier1_sensitivity")
    assert primary == si.feature_names(copy.deepcopy(spec), "primary")
    assert len(primary["temporal"]) == 44 and len(tier1["temporal"]) == 20
    assert [c for c in primary["temporal"] if c in tier1["temporal"]] == tier1["temporal"]
    labs = [c["name"] for c in spec["channels"] if c["tier"] == 2]
    assert len(labs) == 24 and primary["temporal"][20:] == labs
    assert primary["static"] == tier1["static"] == ["age", "sex_male", "hours_in_hospital_before_icu"]


def test_profiles_reject_excluded_inputs(spec):
    excluded = {e["name"] for e in spec["exclusions"]}
    for p in spec["profiles"]:
        names = si.feature_names(spec, p)
        assert not excluded & set(names["static"] + names["temporal"])
        assert not any(col.endswith("__count") for col in names["tabular"])
    bad = copy.deepcopy(spec)
    bad["channels"].append({**bad["channels"][0], "name": "gcs_total", "order": 48})
    assert any("excluded" in p for p in si.check_spec(bad))
    bad2 = copy.deepcopy(spec)
    bad2["channels"][0]["order"] = 99
    assert si.check_spec(bad2)


def test_turnaround_table_is_pinned(spec):
    assert len(si.turnaround_minutes(spec)) == 23
    broken = copy.deepcopy(spec)
    broken["_turnaround"]["labs"]["bun"]["status"] = "unresolved"
    assert "bun" not in si.turnaround_minutes(broken)


# --- cohort --------------------------------------------------------------------

def test_cohort_rules_and_unknown_outcome(spec):
    cohort, flow = cohort_of(spec, [
        patient_row(1, "a", 10, unit_out=360),                 # exactly 360: kept
        patient_row(2, "b", 11, unit_out=359),                 # left before cutoff
        patient_row(3, "c", 12, status=np.nan),                # unknown outcome
        patient_row(4, "d", 13), patient_row(5, "d", 14),      # two hospitalizations in one year
        patient_row(6, "e", 15, visit=2),                      # visit 1 missing
        patient_row(7, "f", 16, status="Expired", hosp_out=359, unit_out=2000),  # died before cutoff
        patient_row(8, "g", 17, status="Expired", hosp_out=360, unit_out=2000),  # died at cutoff: kept, label 1
        patient_row(9, "h", 18, status="Unknown text"),        # not Alive/Expired: unknown
    ])
    assert flow["excluded_ambiguous_hospital_order"] == 1 and flow["excluded_index_visit_not_1"] == 1
    assert flow["eligible_before_outcome"] == 4
    assert flow["excluded_unknown_outcome"] == 2
    assert dict(zip(cohort.stay_id, cohort.mortality)) == {1: 0, 8: 1}
    assert set(cohort.stay_id).isdisjoint({3, 9})       # unknown outcomes never become survivors


# --- charted events ------------------------------------------------------------------

def nurse(rows):
    return pd.DataFrame(rows, columns=["patientunitstayid", "nursingchartoffset", "nursingchartentryoffset",
                                       "nursingchartcelltypevallabel", "nursingchartcelltypevalname", "nursingchartvalue"])


def tables(nc):
    rc = pd.DataFrame(columns=["patientunitstayid", "respchartoffset", "respchartentryoffset", "respchartvaluelabel",
                               "respchartvalue"])
    return {"nurseCharting": nc, "respiratoryCharting": rc}


def test_late_chart_entry_and_hour_six(spec):
    cohort, _ = cohort_of(spec, [patient_row(1, "a", 10)])
    nc = nurse([
        (1, 300, 420, "Glasgow coma score", "Eyes", "3"),   # charted 300, entered 420 -> excluded
        (1, 350, 350, "Glasgow coma score", "Eyes", "4"),   # valid
        (1, 360, 360, "Glasgow coma score", "Eyes", "2"),   # exactly at cutoff -> kept
        (1, 361, 361, "Glasgow coma score", "Eyes", "1"),   # after cutoff
        (1, 100, 100, "Glasgow coma score", "Eyes", "Unable to score due to medication"),
        (1, 120, 120, "Glasgow coma score", "Eyes", "7"),   # out of range
    ])
    ev, counts, table, _ = si.eicu_chart_events(spec, tables(nc), cohort, channel(spec, "gcs_eye"))
    assert sorted(ev.minute.tolist()) == [350, 360]
    assert counts["available_after_cutoff"] == 1 and counts["outside_window"] == 1
    assert counts["invalid_value"] == 2


def test_paired_rass(spec):
    cohort, _ = cohort_of(spec, [patient_row(1, "a", 10)])
    L = "Sedation Scale/Score/Goal"
    nc = nurse([
        (1, 10, 10, L, "Sedation Scale", "RASS"), (1, 10, 10, L, "Sedation Score", "-2"),
        (1, 20, 20, L, "Sedation Scale", "SAS"), (1, 20, 20, L, "Sedation Score", "4"),
        (1, 30, 30, L, "Sedation Score", "1"),                                     # unpaired
        (1, 40, 40, L, "Sedation Scale", "RASS"), (1, 40, 40, L, "Sedation Scale", "SAS"),
        (1, 40, 40, L, "Sedation Score", "0"),                                     # conflicting scales
        (1, 50, 50, L, "Sedation Scale", "RASS"), (1, 50, 50, L, "Sedation Scale", "RASS"),
        (1, 50, 50, L, "Sedation Score", "-1"),                                    # agreeing duplicates
    ])
    ev, *_ = si.eicu_chart_events(spec, tables(nc), cohort, channel(spec, "rass"))
    assert dict(zip(ev.minute, ev.value)) == {10: -2, 50: -1}


# --- labs ---------------------------------------------------------------------

def lab_rows(rows):
    return pd.DataFrame(rows, columns=["patientunitstayid", "labname", "labresultoffset", "labresultrevisedoffset",
                                       "labresult", "labmeasurenamesystem"])


def test_lab_drawn_before_cutoff_available_after(spec):
    cohort, _ = cohort_of(spec, [patient_row(1, "a", 10)])
    med = si.turnaround_minutes(spec)["creatinine"]
    lab = lab_rows([
        (1, "creatinine", 340, 345, 1.1, "mg/dL"),        # two-term: 340 + median > 360 -> excluded
        (1, "creatinine", 100, 400, 1.2, "mg/dL"),        # revised after cutoff
        (1, "creatinine", 100, 110, 1.3, "mg/dL"),        # available at max(110, 100 + median)
        (1, "creatinine", 120, np.nan, 1.4, "mg/dL"),     # revised missing
        (1, "creatinine", 130, 120, 1.5, "mg/dL"),        # revised before draw
        (1, "creatinine", 140, 150, 1.6, "mmol/L"),       # wrong unit
        (1, "creatinine", -10, 20, 1.7, "mg/dL"),         # drawn before ICU admission
    ])
    ev, counts = si.eicu_lab_events(spec, lab, cohort, channel(spec, "creatinine"))
    assert ev.value.tolist() == [1.3] and ev.minute.tolist() == [max(110, 100 + med)]
    assert counts["available_after_cutoff"] == 2 and counts["revised_missing"] == 1
    assert counts["revised_before_draw"] == 1 and counts["wrong_unit"] == 1 and counts["outside_window"] == 1
    revised, _ = si.eicu_lab_events(spec, lab, cohort, channel(spec, "creatinine"), rule="revised_only")
    assert sorted(revised.value.tolist()) == [1.1, 1.3]


def test_unresolved_lab_never_gets_fallback():
    available, reason = si.eicu_lab_availability([100, 200], [110, 220], None)
    assert available.isna().all() and set(reason) == {"lab_turnaround_unresolved"}


def test_mimic_lab_uses_recorded_storetime(spec):
    t0 = pd.Timestamp("2100-01-01")
    cohort = pd.DataFrame({"subject_id": [1], "hadm_id": [5], "stay_id": [9], "intime": [t0]})
    rows = pd.DataFrame({
        "subject_id": [1, 1, 1, 1], "hadm_id": [5, 5, np.nan, 6], "specimen_id": [1, 2, 3, 4],
        "itemid": [50912] * 4, "valuenum": [1.0, 2.0, 3.0, 4.0],
        "charttime": [t0 + pd.Timedelta(minutes=m) for m in (340, 100, 100, 100)],
        "storetime": [t0 + pd.Timedelta(minutes=m) for m in (400, 150, 160, 150)],
    })
    ev, counts = si.mimic_events(rows, cohort, channel(spec, "creatinine"), source="lab")
    assert dict(zip(ev.value, ev.minute)) == {2.0: 150, 3.0: 160}        # placed at storetime
    assert counts["available_after_cutoff"] == 1 and counts["admission_mismatch"] == 1


# --- conversions and features ------------------------------------------------------------

def test_unit_conversions(spec):
    temp = si.clean(channel(spec, "temperature_c"), [98.6, 37.0, 120.0], itemid=[223761, 223762, 223761])
    assert temp.round(1).tolist()[:2] == [37.0, 37.0] and np.isnan(temp[2])
    fio2 = si.clean(channel(spec, "fio2_percent"), [0.5, 1.0, 50, 15, 0.1])
    assert fio2.tolist()[:3] == [50, 100, 50] and fio2[3:].isna().all()
    assert si.clean(channel(spec, "gcs_motor"), [6, 5.5, 0]).tolist()[0] == 6
    assert si.clean(channel(spec, "gcs_motor"), [6, 5.5, 0])[1:].isna().all()
    assert si.age_value(["> 89", "45", "unknown"]).tolist()[:2] == [90, 45]


def test_same_observations_feed_both_model_families(spec):
    static = pd.DataFrame({"age": [70.0, np.nan], "sex_male": [1.0, 0.0], "hours_in_hospital_before_icu": [2.0, 0.5]},
                          index=[1, 2])
    events = pd.DataFrame({"stay_id": [1, 1, 1, 2], "channel": ["heart_rate", "heart_rate", "creatinine", "heart_rate"],
                           "minute": [10.0, 360.0, 200.0, 14.0], "value": [80.0, 100.0, 1.2, 90.0]})
    tab = si.tabular_features(events, static, spec, "primary")
    assert list(tab.columns) == si.feature_names(spec, "primary")["tabular"]
    assert tab.loc[1, "heart_rate__first"] == 80 and tab.loc[1, "heart_rate__last"] == 100
    assert tab.loc[2, "creatinine__observed"] == 0 and tab.loc[2, "age__observed"] == 0
    values, mask = si.temporal_steps(events, [1, 2], spec, "primary")
    hr = si.feature_names(spec, "primary")["temporal"].index("heart_rate")
    assert values.shape == (2, 24, 44) and values[0, 23, hr] == 100 and values[0, 0, hr] == 80
    assert mask[1, 0, hr] == 1 and mask.sum() == 4
    tier1, _ = si.temporal_steps(events, [1, 2], spec, "tier1_sensitivity")
    assert tier1.shape == (2, 24, 20) and np.isfinite(tier1).sum() == 3   # creatinine not in Tier 1


def test_lactate_unresolved_and_blocks_primary(spec):
    assert spec["_turnaround"]["labs"]["lactate"]["status"] == "unresolved"
    assert "median_minutes" not in spec["_turnaround"]["labs"]["lactate"]
    cohort, _ = cohort_of(spec, [patient_row(1, "a", 10)])
    lab = lab_rows([(1, "lactate", 100, 130, 2.0, "mmol/L")])
    ev, counts = si.eicu_lab_events(spec, lab, cohort, channel(spec, "lactate"))
    assert ev.empty and counts["lab_turnaround_unresolved"] == 1
    primary = si.profile_readiness(spec, "primary")
    assert not primary["ready_for_mimic_training"] and primary["unresolved_labs"] == ["lactate"]
    assert si.profile_readiness(spec, "tier1_sensitivity")["ready_for_mimic_training"]


def test_adult_rule_and_missing_age(spec):
    cohort, flow = cohort_of(spec, [patient_row(1, "a", 10, age="17"), patient_row(2, "b", 11, age=None),
                                    patient_row(3, "c", 12, age="> 89")])
    assert flow["excluded_recorded_age_under_min"] == 1
    assert sorted(cohort.stay_id) == [2, 3]
    static = si.eicu_static(cohort, spec).loc[[2, 3], "age"]
    assert np.isnan(static[2]) and static[3] == 90


def test_pathway_rule(spec):
    lactate, creat = channel(spec, "lactate"), channel(spec, "creatinine")
    assert si.pathway_objection(spec, lactate, ["Blood Gas"]).startswith("pathway rule")
    assert si.pathway_objection(spec, creat, ["Chemistry"]) is None


def test_mimic_static(spec):
    t0 = pd.Timestamp("2100-01-01")
    train = pd.DataFrame({"stay_id": [1, 2], "hadm_id": [10, 20], "intime": [t0, t0]})
    feats = pd.DataFrame({"stay_id": [1, 2], "age": [90, 45], "gender_numeric": [1, 0]})
    adm = pd.DataFrame({"hadm_id": [10, 20], "admittime": [t0 - pd.Timedelta(hours=3), t0 + pd.Timedelta(hours=1)]})
    s = si.mimic_static(train, feats, adm, spec)
    assert s.loc[1].tolist() == [90, 1, 3] and s.loc[2, "age"] == 45 and np.isnan(s.loc[2, "hours_in_hospital_before_icu"])


def test_config_values_match_code(spec):
    from observation_constants import OBSERVATION_HOURS
    assert spec["prediction"]["cutoff_minutes"] == OBSERVATION_HOURS * 60
    t = spec["features"]["temporal"]
    assert t["step_minutes"] * t["n_steps"] == spec["prediction"]["cutoff_minutes"]
    assert spec["cohort"]["eicu"]["outcome_map"] == {"Expired": 1, "Alive": 0}
    assert tuple(spec["features"]["tabular"]["summaries"]) == si.SUMMARIES
    assert spec["features"]["tabular"]["measurement_count"] == "excluded"
    assert spec["sensitivity"]["coincident_entry_feeds"]["min_rows"] == 20
    static = si.eicu_static(pd.DataFrame({"stay_id": [1, 2], "age": ["> 89", "17"], "gender": ["Male", "X"],
                                          "hospitaladmitoffset": [-120, 30]}), spec)
    assert static.loc[1].tolist() == [90, 1, 2] and static.loc[2].isna().all()
