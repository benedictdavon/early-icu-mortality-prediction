"""Temperature unit handling across ingestion paths (synthetic only).

Item 223761 is Fahrenheit and item 223762 is Celsius. Each path must convert
223761 to Celsius by item ID, so the same physiological reading gives the same
value whichever item carried it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from build_first6h_events import build_first6h_events  # noqa: E402
from feature_extraction.clinical_features import (  # noqa: E402
    clean_clinical_measurements,
)
from feature_extraction.expanded_features import build_expanded_long_events  # noqa: E402
from feature_extraction.time_windows import extract_early_window_features  # noqa: E402
from feature_extraction.vitals import extract_vital_signs_parallel  # noqa: E402
from features.temporal_tensor_builder import build_15min_temporal_tensors  # noqa: E402
from preprocessing.validation import (  # noqa: E402
    clean_clinical_measurements as clean_validation_measurements,
)
from temperature_units import (  # noqa: E402
    check_celsius_temperature_column,
    normalize_temperature_units,
)

T0 = pd.Timestamp("2026-01-01 00:00:00")  # ICU intime; prediction time is T0 + 6h
FAHRENHEIT = 223761
CELSIUS = 223762
HEART_RATE = 220045
LACTATE = 50813
CHART_COLUMNS = ["stay_id", "subject_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"]

# stay_id -> (subject_id, hadm_id)
STAYS = {1: (100, 1001), 2: (101, 1002), 3: (102, 1003), 4: (103, 1004)}


def _at(hours: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(hours=hours)


def _cohort(stay_ids=(1, 2)) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stay_id": list(stay_ids),
            "subject_id": [STAYS[s][0] for s in stay_ids],
            "hadm_id": [STAYS[s][1] for s in stay_ids],
            "intime": [T0] * len(stay_ids),
            "outtime": [T0 + pd.Timedelta(days=2)] * len(stay_ids),
            "window_end": [T0 + pd.Timedelta(hours=6)] * len(stay_ids),
        }
    )


def _chart(readings) -> pd.DataFrame:
    """Build chartevents rows from (stay_id, hours, itemid, valuenum). Charted: storetime = charttime."""
    rows = []
    for stay_id, hours, itemid, value in readings:
        subject, hadm = STAYS[stay_id]
        rows.append((stay_id, subject, hadm, _at(hours), _at(hours), itemid, value))
    return pd.DataFrame(rows, columns=CHART_COLUMNS)


def _write_labs(hosp: Path) -> None:
    # One eligible lactate row so the lab reader has a real file to read.
    pd.DataFrame(
        [(100, 1001, _at(1), _at(1), LACTATE, 1.5)],
        columns=["subject_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"],
    ).to_csv(hosp / "_labevents.csv", index=False)


def _temp_values(vitals: pd.DataFrame) -> dict[int, float]:
    return dict(zip(vitals["stay_id"], vitals["temp_mean"]))


def test_normalize_converts_fahrenheit_item_and_leaves_celsius_item():
    events = pd.DataFrame(
        {"itemid": [FAHRENHEIT, CELSIUS, HEART_RATE], "valuenum": [98.6, 37.0, 80.0]}
    )

    out, counts = normalize_temperature_units(events)

    assert out["valuenum"].tolist() == pytest.approx([37.0, 37.0, 80.0], abs=1e-9)
    assert counts == {"fahrenheit_rows": 1, "celsius_rows": 1, "implausible_dropped": 0}
    # The input frame is not modified
    assert events["valuenum"].tolist() == [98.6, 37.0, 80.0]


def test_implausible_temperatures_are_dropped_and_counted():
    events = pd.DataFrame(
        {
            "itemid": [FAHRENHEIT, CELSIUS, CELSIUS, FAHRENHEIT, HEART_RATE, FAHRENHEIT, CELSIUS],
            # F 98.6 -> 37 kept; C 98.6 (wrong unit) dropped; C 37 kept;
            # F 20 -> -6.7 dropped; heart rate untouched; F 300 -> 149 dropped; C NaN kept
            "valuenum": [98.6, 98.6, 37.0, 20.0, 80.0, 300.0, float("nan")],
        }
    )

    out, counts = normalize_temperature_units(events)

    assert counts == {"fahrenheit_rows": 3, "celsius_rows": 3, "implausible_dropped": 3}
    kept = out.loc[out["itemid"] != CELSIUS, "valuenum"].tolist()
    assert kept == pytest.approx([37.0, 80.0], abs=1e-9)
    assert out["valuenum"].isna().sum() == 1  # the missing Celsius value is kept


def test_normalize_handles_empty_and_non_temperature_frames():
    empty = pd.DataFrame({"itemid": pd.Series([], dtype=int), "valuenum": pd.Series([], dtype=float)})
    out, counts = normalize_temperature_units(empty)
    assert out.empty
    assert counts == {"fahrenheit_rows": 0, "celsius_rows": 0, "implausible_dropped": 0}

    heart = pd.DataFrame({"itemid": [HEART_RATE], "valuenum": [300.0]})
    out, counts = normalize_temperature_units(heart)
    assert out["valuenum"].tolist() == [300.0]
    assert counts["implausible_dropped"] == 0


def test_tabular_vital_summary_matches_for_fahrenheit_and_celsius():
    chart = _chart([(1, 1, FAHRENHEIT, 98.6), (2, 1, CELSIUS, 37.0)])

    vitals = extract_vital_signs_parallel(_cohort(), chart)

    temps = _temp_values(vitals)
    assert temps[1] == pytest.approx(37.0, abs=1e-6)
    assert temps[2] == pytest.approx(37.0, abs=1e-6)
    assert temps[1] == pytest.approx(temps[2], abs=1e-6)
    assert vitals.set_index("stay_id").loc[1, "temp_max"] == pytest.approx(37.0, abs=1e-6)


def test_tabular_vital_summary_drops_implausible_temperature_as_unmeasured():
    # A Fahrenheit reading charted under the Celsius item is out of range and dropped
    chart = _chart([(2, 1, CELSIUS, 98.6)])

    vitals = extract_vital_signs_parallel(_cohort(), chart).set_index("stay_id")

    assert vitals.loc[2, "temp_measured"] == 0
    assert pd.isna(vitals.loc[2, "temp_mean"])


def test_hour_window_extractor_matches_for_fahrenheit_and_celsius(tmp_path):
    icu = tmp_path / "icu"
    hosp = tmp_path / "hosp"
    icu.mkdir()
    hosp.mkdir()
    _chart([(1, 1, FAHRENHEIT, 98.6), (2, 1, CELSIUS, 37.0)]).to_csv(
        icu / "_chartevents.csv", index=False
    )
    _write_labs(hosp)

    result = extract_early_window_features(_cohort(), str(icu), str(hosp)).set_index("stay_id")

    for window in ("temp_hour_0", "temp_hour_1"):
        assert result.loc[1, window] == pytest.approx(37.0, abs=1e-6)
        assert result.loc[2, window] == pytest.approx(37.0, abs=1e-6)


def test_expanded_event_path_matches_for_fahrenheit_and_celsius(tmp_path):
    hosp = tmp_path / "hosp"
    hosp.mkdir()
    _write_labs(hosp)
    chart = _chart([(1, 1, FAHRENHEIT, 98.6), (2, 1, CELSIUS, 37.0)])

    events = build_expanded_long_events(_cohort(), chart, str(hosp))

    temp = events[events["variable"] == "temp"].set_index("stay_id")["valuenum"]
    assert temp.loc[1] == pytest.approx(37.0, abs=1e-6)
    assert temp.loc[2] == pytest.approx(37.0, abs=1e-6)


def _write_first6h_inputs(tmp_path: Path, chart: pd.DataFrame, stay_ids) -> dict[str, Path]:
    icu = tmp_path / "icu"
    hosp = tmp_path / "hosp"
    icu.mkdir()
    hosp.mkdir()
    chart.to_csv(icu / "_chartevents.csv", index=False)
    _write_labs(hosp)
    cohort_path = tmp_path / "cohort.csv"
    _cohort(stay_ids)[["subject_id", "stay_id", "hadm_id", "intime"]].to_csv(
        cohort_path, index=False
    )
    return {
        "cohort": cohort_path,
        "icu": icu,
        "hosp": hosp,
        "output": tmp_path / "processed" / "first6h_events.csv",
    }


def _tensor_value(bundle: dict, stay_id: int, bin_index: int, channel: str) -> float:
    row = list(bundle["stay_ids"]).index(stay_id)
    return float(bundle["x_temporal"][row, bin_index, bundle["channels"].index(channel)])


def test_temporal_tensor_matches_for_fahrenheit_and_celsius_and_flags_fever(tmp_path):
    # Stays 1 and 2: 98.6 F and 37.0 C at hour 1 (no fever).
    # Stays 3 and 4: 102.2 F and 39.0 C at hour 1 (fever, critical high).
    # Hour 1 is 15-minute bin 4.
    chart = _chart(
        [
            (1, 1, FAHRENHEIT, 98.6),
            (2, 1, CELSIUS, 37.0),
            (3, 1, FAHRENHEIT, 102.2),
            (4, 1, CELSIUS, 39.0),
        ]
    )
    paths = _write_first6h_inputs(tmp_path, chart, stay_ids=(1, 2, 3, 4))
    build_first6h_events(
        cohort_path=paths["cohort"],
        icu_dir=paths["icu"],
        hosp_dir=paths["hosp"],
        output_path=paths["output"],
        chunksize=2,
    )
    events = pd.read_csv(paths["output"])
    bundle = build_15min_temporal_tensors(
        events, pd.DataFrame({"stay_id": [1, 2, 3, 4], "intime": [T0] * 4})
    )
    bin_index = 4

    temp = {s: _tensor_value(bundle, s, bin_index, "temperature_last") for s in (1, 2, 3, 4)}
    assert temp[1] == pytest.approx(temp[2], abs=1e-4)
    assert temp[1] == pytest.approx(37.0, abs=1e-4)
    assert temp[3] == pytest.approx(temp[4], abs=1e-4)
    assert temp[3] == pytest.approx(39.0, abs=1e-4)

    # 98.6 F must not fire the SIRS temperature criterion or the critical flag
    for stay in (1, 2):
        assert _tensor_value(bundle, stay, bin_index, "sirs_count_bin") == 0.0
        assert _tensor_value(bundle, stay, bin_index, "critical_value_count_bin") == 0.0
    # 102.2 F (39 C) fires both
    for stay in (3, 4):
        assert _tensor_value(bundle, stay, bin_index, "sirs_count_bin") == 1.0
        assert _tensor_value(bundle, stay, bin_index, "critical_value_count_bin") == 1.0


def test_fahrenheit_scale_column_fails_instead_of_being_rescaled():
    # Only a broken upstream path would hand Fahrenheit values to a Celsius column
    with pytest.raises(ValueError, match="Fahrenheit"):
        check_celsius_temperature_column(pd.Series([98.6, 37.0]), "temp_mean")

    check_celsius_temperature_column(pd.Series([37.0, 39.0, float("nan")]), "temp_mean")


@pytest.mark.parametrize("clean", [clean_clinical_measurements, clean_validation_measurements])
def test_clean_clinical_measurements_no_longer_rescales_temperature(clean):
    df = pd.DataFrame({"temp_mean": [37.0, 39.0]})
    cleaned = clean(df)
    assert cleaned["temp_mean"].tolist() == pytest.approx([37.0, 39.0])

    with pytest.raises(ValueError, match="Fahrenheit"):
        clean(pd.DataFrame({"temp_mean": [98.6, 98.2]}))


@pytest.mark.parametrize("clean", [clean_clinical_measurements, clean_validation_measurements])
def test_derived_temperature_columns_do_not_trigger_the_unit_check(clean):
    # Polynomial and log transforms of a Celsius mean are not Celsius values
    df = pd.DataFrame(
        {
            "temp_mean": [37.0, 39.0],
            "temp_mean_squared": [37.0**2, 39.0**2],
            "temp_mean_log": [3.64, 3.69],
        }
    )

    cleaned = clean(df)

    assert cleaned["temp_mean"].tolist() == pytest.approx([37.0, 39.0])
