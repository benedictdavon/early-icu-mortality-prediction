from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from data.split_manifest import (  # noqa: E402
    build_split_manifest,
    manifest_sha256,
    save_split_manifest,
)

import validate_corrected_inputs as vci  # noqa: E402
from build_first6h_events import EVENT_COLUMNS  # noqa: E402


N_SUBJECTS = 40


def _features(extra: dict | None = None) -> pd.DataFrame:
    rows = []
    stay_id = 1000
    for subject in range(N_SUBJECTS):
        for _ in range(1 + subject % 2):
            rows.append(
                {
                    "stay_id": stay_id,
                    "subject_id": 5000 + subject,
                    "hadm_id": 7000 + stay_id,
                    "mortality": int((stay_id * 7) % 5 == 0),
                    "prior_metastatic_cancer": int(subject % 6 == 0),
                    "age": 40.0 + (stay_id % 30),
                }
            )
            stay_id += 1
    frame = pd.DataFrame(rows)
    for col, values in (extra or {}).items():
        frame[col] = values
    return frame


def _cohort(features: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stay_id": features["stay_id"],
            "subject_id": features["subject_id"],
            "hadm_id": features["hadm_id"],
            "intime": "2026-01-01 00:00:00",
            "outtime": "2026-01-02 00:00:00",
        }
    )


def _events(features: pd.DataFrame, extra_cols: bool = True) -> pd.DataFrame:
    # Same columns as tools/build_first6h_events.py writes.
    rows = []
    for stay_id in features["stay_id"]:
        rows.append(
            {
                "stay_id": stay_id,
                "charttime": "2026-01-01 00:05:00",
                "storetime": "2026-01-01 00:06:00",
                "event_time": "2026-01-01 00:06:00",
                "variable": "heart_rate",
                "source": "chartevents",
                "valuenum": 80.0,
            }
        )
    frame = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    if not extra_cols:
        frame = frame.drop(columns=["storetime"])
    return frame


def _manifest(tmp_path: Path, features: pd.DataFrame) -> Path:
    manifest, metadata = build_split_manifest(
        features, seed=11, cohort_version="synthetic-test"
    )
    paths = save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")
    return Path(paths["csv"])


@pytest.fixture
def inputs(tmp_path):
    features = _features()
    data = tmp_path / "data"
    data.mkdir()
    cohort_path = data / "final_cohort.csv"
    features_path = data / "extracted_features_expanded.csv"
    baseline_path = data / "extracted_features.csv"
    events_path = data / "first6h_events.csv"
    _cohort(features).to_csv(cohort_path, index=False)
    features.to_csv(features_path, index=False)
    features.to_csv(baseline_path, index=False)
    _events(features).to_csv(events_path, index=False)
    manifest_path = _manifest(data, features)
    return {
        "cohort": cohort_path,
        "features": [features_path, baseline_path],
        "events": events_path,
        "manifest": manifest_path,
        "features_frame": features,
        "data": data,
    }


def _run(inputs, **overrides):
    kwargs = {
        "cohort_path": inputs["cohort"],
        "features_paths": inputs["features"],
        "events_path": inputs["events"],
        "manifest_path": inputs["manifest"],
    }
    kwargs.update(overrides)
    return vci.validate_corrected_inputs(**kwargs)


def _failed_names(result) -> set[str]:
    return {item["name"] for item in result["checks"] if not item["passed"]}


def test_valid_synthetic_inputs_pass_every_check(inputs, tmp_path):
    run_dir = tmp_path / "run"
    result = _run(inputs, run_dir=run_dir)

    assert result["passed"] is True
    assert result["failures"] == []
    assert result["run_record"] is not None
    record = json.loads((run_dir / vci.RUN_RECORD_NAME).read_text(encoding="utf-8"))
    assert len(record["manifest_sha256"]) == 64


def test_cohort_with_duration_hours_is_rejected(inputs):
    cohort = pd.read_csv(inputs["cohort"])
    cohort["duration_hours"] = 8.0
    cohort.to_csv(inputs["cohort"], index=False)

    result = _run(inputs)

    assert not result["passed"]
    assert "cohort" in _failed_names(result)
    assert any("duration_hours" in msg for msg in result["failures"])


def test_cohort_missing_outtime_is_rejected(inputs):
    cohort = pd.read_csv(inputs["cohort"]).drop(columns=["outtime"])
    cohort.to_csv(inputs["cohort"], index=False)

    result = _run(inputs)

    assert "cohort" in _failed_names(result)
    assert any("outtime" in msg for msg in result["failures"])


def test_features_missing_prior_metastatic_cancer_is_rejected(inputs):
    features = pd.read_csv(inputs["features"][0]).drop(columns=["prior_metastatic_cancer"])
    features.to_csv(inputs["features"][0], index=False)

    result = _run(inputs)

    assert "features:extracted_features_expanded.csv" in _failed_names(result)
    assert any("prior_metastatic_cancer" in msg for msg in result["failures"])


def test_features_with_retired_has_metastatic_cancer_are_rejected(inputs):
    features = pd.read_csv(inputs["features"][1])
    features["has_metastatic_cancer"] = features["prior_metastatic_cancer"]
    features.to_csv(inputs["features"][1], index=False)

    result = _run(inputs)

    assert "features:extracted_features.csv" in _failed_names(result)
    assert any("has_metastatic_cancer" in msg for msg in result["failures"])


def test_features_without_subject_id_are_rejected(inputs):
    features = pd.read_csv(inputs["features"][0]).drop(columns=["subject_id"])
    features.to_csv(inputs["features"][0], index=False)

    result = _run(inputs)

    assert "features:extracted_features_expanded.csv" in _failed_names(result)
    assert any("subject_id" in msg for msg in result["failures"])


def test_suffixed_subject_id_columns_are_accepted(inputs):
    features = pd.read_csv(inputs["features"][0])
    features = features.rename(columns={"subject_id": "subject_id_x"})
    features["subject_id_y"] = features["subject_id_x"]
    features.to_csv(inputs["features"][0], index=False)

    result = _run(inputs)

    assert "features:extracted_features_expanded.csv" not in _failed_names(result)


def test_events_without_storetime_are_rejected(inputs):
    _events(inputs["features_frame"], extra_cols=False).to_csv(inputs["events"], index=False)

    result = _run(inputs)

    assert "events" in _failed_names(result)
    assert any("storetime" in msg for msg in result["failures"])


def test_tampered_manifest_fails_hash_verification(inputs):
    manifest = pd.read_csv(inputs["manifest"])
    manifest.loc[0, "split"] = "test" if manifest.loc[0, "split"] != "test" else "train"
    manifest.to_csv(inputs["manifest"], index=False)

    result = _run(inputs)

    assert "split_manifest" in _failed_names(result)
    assert any("hash" in msg for msg in result["failures"])


def test_missing_manifest_file_is_a_failed_check_not_a_traceback(inputs):
    missing = inputs["data"] / "absent_manifest.csv"

    result = _run(inputs, manifest_path=missing)

    assert "split_manifest" in _failed_names(result)
    assert not result["passed"]


def test_manifest_without_sidecar_is_a_failed_check(inputs):
    inputs["manifest"].with_suffix(".json").unlink()

    result = _run(inputs)

    assert "split_manifest" in _failed_names(result)


def test_cohort_manifest_mismatch_is_reported_without_stay_ids(inputs):
    cohort = pd.read_csv(inputs["cohort"]).iloc[:-3]
    cohort.to_csv(inputs["cohort"], index=False)

    result = _run(inputs)

    assert "cohort_matches_manifest" in _failed_names(result)
    message = next(m for m in result["failures"] if m.startswith("cohort_matches_manifest"))
    assert "3 stays only in manifest" in message
    assert "1003" not in message and "1039" not in message


def test_features_subset_of_cohort_is_rejected(inputs):
    features = pd.read_csv(inputs["features"][0]).iloc[:-2]
    features.to_csv(inputs["features"][0], index=False)

    result = _run(inputs)

    assert "features:extracted_features_expanded.csv_matches_cohort" in _failed_names(result)


def test_events_outside_manifest_are_rejected(inputs):
    events = pd.read_csv(inputs["events"])
    extra = events.iloc[[0]].copy()
    extra["stay_id"] = 999999
    pd.concat([events, extra]).to_csv(inputs["events"], index=False)

    result = _run(inputs)

    assert "events_within_manifest" in _failed_names(result)


def test_events_covering_a_subset_of_stays_pass(inputs):
    events = pd.read_csv(inputs["events"]).iloc[:-5]
    events.to_csv(inputs["events"], index=False)

    result = _run(inputs)

    assert "events_within_manifest" not in _failed_names(result)
    assert result["passed"] is True


def test_every_failure_is_listed_not_only_the_first(inputs):
    cohort = pd.read_csv(inputs["cohort"])
    cohort["duration_hours"] = 1.0
    cohort.to_csv(inputs["cohort"], index=False)
    features = pd.read_csv(inputs["features"][0]).drop(columns=["prior_metastatic_cancer"])
    features.to_csv(inputs["features"][0], index=False)

    result = _run(inputs)

    failed = _failed_names(result)
    assert {"cohort", "features:extracted_features_expanded.csv"} <= failed
    assert len(result["failures"]) >= 2


def test_partial_mode_gates_one_file_without_manifest(inputs):
    result = vci.validate_corrected_inputs(features_paths=[inputs["features"][0]])

    assert result["passed"] is True
    assert {item["name"] for item in result["checks"]} == {"features:extracted_features_expanded.csv"}


def test_partial_mode_cross_checks_only_when_both_sides_present(inputs):
    result = vci.validate_corrected_inputs(
        cohort_path=inputs["cohort"], features_paths=[inputs["features"][0]]
    )

    names = {item["name"] for item in result["checks"]}
    assert "features:extracted_features_expanded.csv_matches_cohort" in names
    assert "cohort_matches_manifest" not in names


def test_no_inputs_is_a_failure():
    result = vci.validate_corrected_inputs()

    assert result["passed"] is False


def test_run_record_hash_change_on_resume_is_rejected(inputs, tmp_path):
    run_dir = tmp_path / "run"
    assert _run(inputs, run_dir=run_dir)["passed"] is True

    manifest = pd.read_csv(inputs["manifest"])
    manifest["split"] = manifest["split"].replace({"train": "validation", "validation": "train"})
    record = json.loads((run_dir / vci.RUN_RECORD_NAME).read_text(encoding="utf-8"))
    # Simulate a manifest rebuilt under the same name: rewrite CSV and sidecar with a new hash.
    sidecar = inputs["manifest"].with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["manifest_sha256"] = manifest_sha256(manifest)
    manifest.to_csv(inputs["manifest"], index=False)
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    assert meta["manifest_sha256"] != record["manifest_sha256"]

    result = _run(inputs, run_dir=run_dir)

    assert not result["passed"]
    assert "run_manifest_record" in _failed_names(result)
    assert any("Use a new run dir" in msg for msg in result["failures"])


def test_run_dir_with_stage_outputs_but_no_record_is_historical(inputs, tmp_path):
    run_dir = tmp_path / "old_run"
    (run_dir / "model_suite").mkdir(parents=True)
    (run_dir / "model_suite" / "model_suite_results.csv").write_text("x\n1\n", encoding="utf-8")

    result = _run(inputs, run_dir=run_dir)

    assert "run_manifest_record" in _failed_names(result)
    assert not (run_dir / vci.RUN_RECORD_NAME).exists()


def test_run_dir_with_only_logs_is_accepted_and_recorded(inputs, tmp_path):
    run_dir = tmp_path / "fresh"
    (run_dir / "logs").mkdir(parents=True)

    result = _run(inputs, run_dir=run_dir)

    assert result["passed"] is True
    assert (run_dir / vci.RUN_RECORD_NAME).exists()


def test_failed_validation_does_not_write_a_run_record(inputs, tmp_path):
    cohort = pd.read_csv(inputs["cohort"])
    cohort["duration_hours"] = 1.0
    cohort.to_csv(inputs["cohort"], index=False)
    run_dir = tmp_path / "run"

    result = _run(inputs, run_dir=run_dir)

    assert not result["passed"]
    assert not (run_dir / vci.RUN_RECORD_NAME).exists()


def test_cli_exits_zero_on_pass_and_one_listing_every_failure(inputs, tmp_path, capsys):
    base_args = [
        "--cohort",
        str(inputs["cohort"]),
        "--features",
        str(inputs["features"][0]),
        "--events",
        str(inputs["events"]),
        "--manifest",
        str(inputs["manifest"]),
        "--report",
        str(tmp_path / "report.json"),
    ]
    assert vci.main(base_args) == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True

    cohort = pd.read_csv(inputs["cohort"])
    cohort["duration_hours"] = 1.0
    cohort.to_csv(inputs["cohort"], index=False)
    features = pd.read_csv(inputs["features"][0]).drop(columns=["prior_metastatic_cancer"])
    features.to_csv(inputs["features"][0], index=False)

    assert vci.main(base_args) == 1
    captured = capsys.readouterr()
    assert "duration_hours" in captured.err
    assert "prior_metastatic_cancer" in captured.err
    assert "no model step was run" in captured.err


def test_validator_prints_counts_not_rows(inputs, capsys):
    vci.main(["--cohort", str(inputs["cohort"]), "--manifest", str(inputs["manifest"])])
    out = capsys.readouterr().out

    assert "PASS" in out
    assert "5000" not in out  # subject ids never printed


def _rewrite(path, mutate):
    frame = pd.read_csv(path)
    mutate(frame)
    frame.to_csv(path, index=False)


def _set_first_stay_id(value_for):
    def mutate(frame):
        frame["stay_id"] = frame["stay_id"].astype(object)
        frame.loc[frame.index[0], "stay_id"] = value_for(frame)

    return mutate


def _header_only(path: Path) -> None:
    header = path.read_text(encoding="utf-8").splitlines()[0]
    path.write_text(header + "\n", encoding="utf-8")


FAILURE_MODES = {
    "header_only_cohort": (lambda i: _header_only(i["cohort"]), "cohort"),
    "header_only_expanded_features": (
        lambda i: _header_only(i["features"][0]),
        "features:extracted_features_expanded.csv",
    ),
    "header_only_events": (lambda i: _header_only(i["events"]), "events"),
    "missing_cohort_file": (lambda i: i["cohort"].unlink(), "cohort"),
    "missing_expanded_features_file": (
        lambda i: i["features"][0].unlink(),
        "features:extracted_features_expanded.csv",
    ),
    "missing_events_file": (lambda i: i["events"].unlink(), "events"),
    "features_without_hadm_id": (
        lambda i: _rewrite(i["features"][0], lambda f: f.drop(columns=["hadm_id"], inplace=True)),
        "features:extracted_features_expanded.csv",
    ),
    "features_without_mortality": (
        lambda i: _rewrite(i["features"][0], lambda f: f.drop(columns=["mortality"], inplace=True)),
        "features:extracted_features_expanded.csv",
    ),
    "events_without_event_time": (
        lambda i: _rewrite(i["events"], lambda f: f.drop(columns=["event_time"], inplace=True)),
        "events",
    ),
    "features_duplicate_stay_id": (
        lambda i: _rewrite(i["features"][0], _set_first_stay_id(lambda f: f["stay_id"].iloc[1])),
        "features:extracted_features_expanded.csv",
    ),
    "features_non_integer_stay_id": (
        lambda i: _rewrite(i["features"][0], _set_first_stay_id(lambda f: "abc")),
        "features:extracted_features_expanded.csv",
    ),
    "events_non_integer_stay_id": (
        lambda i: _rewrite(i["events"], _set_first_stay_id(lambda f: "n/a")),
        "events",
    ),
}


@pytest.mark.parametrize("mode", sorted(FAILURE_MODES))
def test_each_failure_mode_is_a_reported_check_not_a_traceback(inputs, mode):
    mutate, expected = FAILURE_MODES[mode]
    mutate(inputs)

    result = _run(inputs)  # must not raise

    assert result["passed"] is False
    assert expected in _failed_names(result), (mode, result["failures"])
    assert result["failures"], mode


def test_validator_requires_the_producer_event_columns():
    from build_first6h_events import EVENT_COLUMNS as producer_columns

    assert set(vci.EVENT_REQUIRED_COLUMNS) <= set(producer_columns)


def test_partial_mode_events_within_cohort_is_checked_without_a_manifest(inputs):
    events = pd.read_csv(inputs["events"])
    extra = events.iloc[[0]].copy()
    extra["stay_id"] = 888888
    pd.concat([events, extra]).to_csv(inputs["events"], index=False)

    result = vci.validate_corrected_inputs(cohort_path=inputs["cohort"], events_path=inputs["events"])

    assert "events_within_cohort" in _failed_names(result)
    assert result["passed"] is False
