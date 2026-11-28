"""Storetime availability for the first-6-hour events and tensors (synthetic only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from build_first6h_events import build_first6h_events  # noqa: E402
from feature_extraction.expanded_features import build_expanded_long_events  # noqa: E402
from features.temporal_tensor_builder import build_15min_temporal_tensors  # noqa: E402
from report_storetime_availability import build_availability_report  # noqa: E402

T0 = pd.Timestamp("2026-01-01 00:00:00")  # ICU intime; prediction time is T0 + 6h
LACTATE = 50813
CREATININE = 50912
HEART_RATE = 220045


def _at(hours: float) -> str:
    return (T0 + pd.Timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


def _write_inputs(tmp_path: Path) -> dict[str, Path]:
    hosp = tmp_path / "hosp"
    icu = tmp_path / "icu"
    hosp.mkdir(exist_ok=True)
    icu.mkdir(exist_ok=True)

    cohort_path = tmp_path / "cohort.csv"
    pd.DataFrame(
        {
            "subject_id": [100],
            "stay_id": [1],
            "hadm_id": [1001],
            "intime": [T0.strftime("%Y-%m-%d %H:%M:%S")],
        }
    ).to_csv(cohort_path, index=False)

    lab_rows = [
        # subject, hadm, charttime, storetime, itemid, valuenum
        (100, 1001, _at(3), _at(7), LACTATE, 7.0),  # released after cutoff
        (100, 1001, _at(5.5), _at(6), LACTATE, 6.0),  # released exactly at 6h
        (100, 1001, _at(3), _at(4), LACTATE, 4.0),  # drawn 3h, released 4h
        (100, 1001, _at(1), _at(1.5), CREATININE, 1.1),  # creatinine, hour 1
        (100, 999, _at(1), _at(1.5), LACTATE, 9.0),  # other admission
        (100, 1001, _at(-72), _at(-71), LACTATE, 9.5),  # 72h before ICU admission
    ]
    pd.DataFrame(
        lab_rows,
        columns=["subject_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"],
    ).to_csv(hosp / "_labevents.csv", index=False)

    chart_rows = [
        # subject, hadm, stay, charttime, storetime, itemid, valuenum
        (100, 1001, 1, _at(2), None, HEART_RATE, 88.0),  # storetime missing
        (100, 1001, 1, _at(1), _at(1), HEART_RATE, 80.0),  # eligible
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

    return {
        "cohort": cohort_path,
        "icu": icu,
        "hosp": hosp,
        "output": tmp_path / "processed" / "first6h_events.csv",
    }


def _build(tmp_path: Path, **kwargs) -> tuple[pd.DataFrame, dict]:
    paths = _write_inputs(tmp_path)
    build_first6h_events(
        cohort_path=paths["cohort"],
        icu_dir=paths["icu"],
        hosp_dir=paths["hosp"],
        output_path=paths["output"],
        chunksize=2,
        **kwargs,
    )
    events = pd.read_csv(
        paths["output"], parse_dates=["charttime", "storetime", "event_time"]
    )
    exclusions = json.loads(
        paths["output"].with_name("first6h_events_exclusions.json").read_text(encoding="utf-8")
    )
    return events, exclusions


def _cohort_frame() -> pd.DataFrame:
    return pd.DataFrame({"stay_id": [1], "intime": [T0]})


def _lactate_values(events: pd.DataFrame) -> set[float]:
    return set(events.loc[events["variable"] == "lactate", "valuenum"])


def test_specimen_drawn_hour3_released_hour7_is_absent(tmp_path):
    events, _ = _build(tmp_path)

    assert 7.0 not in _lactate_values(events)
    # The same draw time with a timely release is kept, so the rule is on storetime
    assert 4.0 in _lactate_values(events)


def test_result_released_exactly_at_hour6_lands_in_final_bin(tmp_path):
    events, _ = _build(tmp_path)
    released_at_6h = events[(events["variable"] == "lactate") & (events["valuenum"] == 6.0)]
    assert released_at_6h["event_time"].tolist() == [T0 + pd.Timedelta(hours=6)]

    bundle = build_15min_temporal_tensors(events, _cohort_frame())
    channel = bundle["channels"].index("lactate_last")
    assert bundle["mask_temporal"][0, 23, channel] == 1.0
    assert bundle["x_temporal"][0, 23, channel] == pytest.approx(6.0)


def test_training_path_bins_plain_csv_read_on_event_time(tmp_path):
    # train_mafnet.main reads the events CSV with plain read_csv, without parse_dates
    paths = _write_inputs(tmp_path)
    build_first6h_events(
        cohort_path=paths["cohort"],
        icu_dir=paths["icu"],
        hosp_dir=paths["hosp"],
        output_path=paths["output"],
        chunksize=2,
    )
    events = pd.read_csv(paths["output"])

    bundle = build_15min_temporal_tensors(events, _cohort_frame())
    channel = bundle["channels"].index("lactate_last")
    assert bundle["x_temporal"][0, 23, channel] == pytest.approx(6.0)
    assert bundle["x_temporal"][0, 16, channel] == pytest.approx(4.0)


def test_draw_at_hour3_released_at_hour4_is_binned_at_hour4(tmp_path):
    events, _ = _build(tmp_path)
    released_at_4h = events[(events["variable"] == "lactate") & (events["valuenum"] == 4.0)]
    assert released_at_4h["event_time"].tolist() == [T0 + pd.Timedelta(hours=4)]

    bundle = build_15min_temporal_tensors(events, _cohort_frame())
    channel = bundle["channels"].index("lactate_last")
    # Bin 16 is hour 4. Bin 12, the hour-3 charttime bin, must stay empty.
    assert bundle["x_temporal"][0, 16, channel] == pytest.approx(4.0)
    assert bundle["mask_temporal"][0, 16, channel] == 1.0
    assert bundle["mask_temporal"][0, 12, channel] == 0.0


def test_lab_with_other_admission_is_absent(tmp_path):
    events, exclusions = _build(tmp_path)

    assert 9.0 not in _lactate_values(events)
    assert exclusions["sources"]["lab"]["variables"]["lactate"]["admission_mismatch"] == 1


def test_sample_72h_before_icu_admission_is_absent(tmp_path):
    events, exclusions = _build(tmp_path)

    assert 9.5 not in _lactate_values(events)
    assert exclusions["sources"]["lab"]["variables"]["lactate"]["outside_window"] == 1


def test_chartevent_with_missing_storetime_is_absent_and_counted(tmp_path):
    events, exclusions = _build(tmp_path)

    heart_rate = events[events["variable"] == "heart_rate"]
    assert heart_rate["valuenum"].tolist() == [80.0]
    chart = exclusions["sources"]["chart"]["variables"]["heart_rate"]
    assert chart["input"] == 2
    assert chart["missing_storetime"] == 1
    assert chart["eligible"] == 1


def test_exclusion_json_counts_per_lab_variable(tmp_path):
    _, exclusions = _build(tmp_path)

    lactate = exclusions["sources"]["lab"]["variables"]["lactate"]
    assert lactate == {
        "input": 5,
        "eligible": 2,
        "missing_charttime": 0,
        "admission_mismatch": 1,
        "outside_window": 1,
        "missing_storetime": 0,
        "storetime_before_charttime": 0,
        "available_after_cutoff": 1,
    }
    assert exclusions["observation_rules"]["lookback_hours"] == 0.0


def test_lookback_is_rejected_for_temporal_events(tmp_path):
    paths = _write_inputs(tmp_path)

    with pytest.raises(ValueError, match="lookback_hours"):
        build_first6h_events(
            cohort_path=paths["cohort"],
            icu_dir=paths["icu"],
            hosp_dir=paths["hosp"],
            output_path=paths["output"],
            lookback_hours=2.0,
        )
    assert not paths["output"].exists()


def test_lab_eligibility_matches_tabular_expanded_path(tmp_path):
    paths = _write_inputs(tmp_path)
    events, _ = _build(tmp_path)
    cohort = pd.read_csv(paths["cohort"])
    cohort["intime"] = pd.to_datetime(cohort["intime"])
    chart = pd.read_csv(
        paths["icu"] / "_chartevents.csv", parse_dates=["charttime", "storetime"]
    )

    tabular = build_expanded_long_events(cohort, chart, str(paths["hosp"]))
    tabular_labs = {
        (int(row.stay_id), row.variable, pd.Timestamp(row.charttime))
        for row in tabular.loc[tabular["source"] == "lab"].itertuples()
    }
    temporal_labs = {
        (int(row.stay_id), row.variable, pd.Timestamp(row.event_time))
        for row in events.loc[events["source"] == "lab"].itertuples()
    }

    assert tabular_labs == temporal_labs
    # Lactate released at 4h and 6h, and creatinine released at 1.5h
    assert len(temporal_labs) == 3


def test_tensor_builder_rejects_events_without_event_time(tmp_path):
    events = pd.DataFrame(
        {
            "stay_id": [1],
            "charttime": [T0 + pd.Timedelta(hours=1)],
            "variable": ["lactate"],
            "valuenum": [2.0],
        }
    )

    with pytest.raises(ValueError, match="event_time"):
        build_15min_temporal_tensors(events, _cohort_frame())


def test_availability_report_counts_and_shares(tmp_path):
    paths = _write_inputs(tmp_path)
    output_dir = tmp_path / "report"

    report = build_availability_report(
        cohort_path=paths["cohort"],
        icu_dir=paths["icu"],
        hosp_dir=paths["hosp"],
        output_dir=output_dir,
        chunksize=2,
    )

    lactate = report[(report["source"] == "lab") & (report["variable"] == "lactate")].iloc[0]
    # In-window rows: the 7h release, the 6h release and the 4h release
    assert lactate["input"] == 5
    assert lactate["in_window"] == 3
    assert lactate["available_after_cutoff"] == 1
    assert lactate["share_of_in_window_available_after_cutoff"] == pytest.approx(1 / 3, abs=1e-6)
    assert lactate["share_of_input_outside_window"] == pytest.approx(1 / 5)

    chart = report[(report["source"] == "chart") & (report["variable"] == "all")].iloc[0]
    assert chart["in_window"] == 2
    assert chart["missing_storetime"] == 1
    assert chart["share_of_in_window_missing_storetime"] == pytest.approx(0.5)

    csv_text = (output_dir / "storetime_availability.csv").read_text(encoding="utf-8")
    assert "stay_id" not in csv_text.splitlines()[0]
    payload = json.loads((output_dir / "storetime_availability.json").read_text(encoding="utf-8"))
    assert {row["source"] for row in payload["rows"]} == {"chart", "lab"}
