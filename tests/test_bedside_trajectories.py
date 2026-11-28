import numpy as np
import pandas as pd
import pytest

from feature_extraction.bedside_trajectories import (
    chart_indicators, make_trajectory_features, numeric_observations, sedation_starts, structured_entries,
)


def test_trajectory_time_bins_preserve_endpoints_and_missingness():
    raw = pd.DataFrame({
        "stay_id": [1, 1, 1, 1, 2], "variable": ["gcs_motor"] * 5,
        "hours_from_admit": [0, 0, 2, 6, 5], "valuenum": [2, 4, 4, 6, 1],
    })
    wide, seq = make_trajectory_features(raw)
    assert seq.loc[(1, 0), "gcs_motor"] == 3
    assert seq.loc[(1, 11), "gcs_motor"] == 6
    assert wide.loc[1, "timing__gcs_motor__late_minus_early"] == 3
    assert np.isnan(wide.loc[2, "timing__gcs_motor__h0_2"])
    with pytest.raises(ValueError, match="outside"):
        make_trajectory_features(raw.assign(hours_from_admit=6.01))


def test_course_mapping_handles_explicit_states_without_inferring_invalid_responses():
    frame = pd.DataFrame({
        "stay_id": [1] * 6, "hours_from_admit": [0] * 6,
        "variable": ["follows_commands", "follows_commands", "gcs_verbal", "pupil_size_r",
                     "pupil_size_l", "consciousness"],
        "state": ["consistently", "inconsistently", "no response-ett", "3mm", "surgical", "unmapped"],
        "valuenum": [np.nan] * 6,
    })
    out = numeric_observations(frame)
    assert list(out.loc[out.variable.eq("follows_commands_rank"), "valuenum"]) == [2, 1]
    assert out.loc[out.variable.eq("gcs_verbal_ett"), "valuenum"].item() == 1
    assert out.loc[out.variable.eq("pupil_size_r"), "valuenum"].item() == 3
    assert len(out) == 4


def test_sequence_encoding_tracks_elapsed_bins_per_patient():
    pytest.importorskip("torch")
    from models.tabular.trajectory_fusion import encode_series, sequence_scale
    values = np.array([[[np.nan], [3.], [np.nan]], [[1.], [np.nan], [1.]]], dtype="float32")
    encoded = encode_series(values, *sequence_scale(values))
    assert np.isfinite(encoded).all()
    np.testing.assert_allclose(encoded[:, :, 1], [[0, 1, 0], [1, 0, 1]])
    np.testing.assert_allclose(encoded[:, :, 2], [[1, 0, 1/3], [0, 1/3, 0]])


def test_chart_and_sedation_entries_must_be_available_by_cutoff(tmp_path):
    (tmp_path / "icu").mkdir()
    start = pd.Timestamp("2150-06-01")
    cutoff = start + pd.Timedelta(hours=6)
    late = cutoff + pd.Timedelta(seconds=1)
    cohort = pd.DataFrame({"stay_id": [1], "hadm_id": [2], "intime": [start]})
    rows = pd.DataFrame([
        (1, 2, 225059, cutoff, cutoff, "COPD"),
        (1, 2, 225059, cutoff, late, "anemia"),
        (1, 3, 225059, cutoff, cutoff, "asthma"),
        (1, 2, 225059, start, start, "free text"),
    ], columns=["stay_id", "hadm_id", "itemid", "charttime", "storetime", "value"])
    rows.to_csv(tmp_path / "icu/_chartevents.csv", index=False)
    flags = chart_indicators(structured_entries(tmp_path, cohort), cohort.stay_id)
    assert flags.loc[1, "chart__medical_history__copd"] == 1
    assert flags.to_numpy().sum() == 1
    inf = rows.rename(columns={"charttime": "starttime"}).assign(itemid=222168, rate=[1, 2, 3, 0])
    inf.to_csv(tmp_path / "icu/_inputevents.csv", index=False)
    starts = sedation_starts(tmp_path, cohort)
    assert starts.variable.tolist() == ["propofol_start"]
    assert starts.hours_from_admit.tolist() == [6.]
