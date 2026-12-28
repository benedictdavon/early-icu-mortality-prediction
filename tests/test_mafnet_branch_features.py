"""MAFNet branch feature resolution. All fixtures are synthetic."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from data.branch_features import (
    DEFAULT_STATIC_FEATURE_CANDIDATES,
    REJECTION_REASONS,
    resolve_branch_features,
)
from data.temporal_dataset import build_static_aggregate_matrices
from experiments.run_mafnet_ablations import MAFNET_ABLATIONS, mafnet_ablation_config
from training.train_mafnet import (
    BranchFeaturePreprocessor,
    load_mafnet_config,
    train_mafnet_from_frames,
)


RAW_TIMESTAMP_AND_ID_NAMES = (
    "subject_id",
    "hadm_id",
    "stay_id",
    "intime",
    "outtime",
    "admittime",
    "earliest_record",
    "window_end",
    "window_end_bmi",
    "anchor_year",
    "admittime_year",
)


def _synthetic_frame(n_rows: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    stay_ids = np.arange(5000, 5000 + n_rows)
    intime = pd.Timestamp("2026-01-01 06:00:00") + pd.to_timedelta(np.arange(n_rows), unit="h")
    return pd.DataFrame(
        {
            "stay_id": stay_ids,
            "subject_id": stay_ids + 100,
            "subject_id_x": stay_ids + 100,
            "hadm_id": stay_ids + 200,
            "mortality": np.tile([0, 1], n_rows // 2),
            "intime": intime,
            "outtime": intime + pd.Timedelta(hours=30),
            "admittime": (intime - pd.Timedelta(hours=2)).astype(str),
            "earliest_record": (intime - pd.Timedelta(minutes=10)).astype(str),
            "window_end": (intime + pd.Timedelta(hours=6)).astype(str),
            "window_end_bmi": (intime + pd.Timedelta(hours=5)).astype(str),
            "anchor_year": 2150 + np.arange(n_rows) % 3,
            "admittime_year": 2026 + np.arange(n_rows) % 2,
            "age": rng.normal(67, 10, n_rows),
            "gender": np.where(stay_ids % 2 == 0, "F", "M"),
            "gender_numeric": (stay_ids % 2 == 1).astype(float),
            "prev_dx_count_total": rng.integers(0, 4, n_rows).astype(float),
            "prior_metastatic_cancer": rng.integers(0, 2, n_rows),
            "lactate_max": rng.gamma(2.0, 1.0, n_rows),
            "map_min": rng.normal(72, 12, n_rows),
            "heart_rate_time_to_first_measurement": rng.random(n_rows) * 6,
            "heart_rate_time_since_last_measurement_at_6h": rng.random(n_rows) * 6,
        }
    )


def _fit(frame: pd.DataFrame, **kwargs) -> BranchFeaturePreprocessor:
    return BranchFeaturePreprocessor(**kwargs).fit(frame, np.arange(len(frame)))


def _all_names(prep: BranchFeaturePreprocessor) -> list[str]:
    return prep.static_feature_names_ + prep.aggregate_feature_names_


def test_raw_timestamps_and_ids_never_enter_fitted_branch_feature_names():
    prep = _fit(_synthetic_frame())
    names = _all_names(prep)
    arrays = prep.transform(_synthetic_frame())

    # Guard against a vacuous pass: names must exist and match the array widths.
    assert prep.aggregate_feature_names_
    assert prep.static_feature_names_
    assert len(prep.aggregate_feature_names_) == arrays["x_aggregate"].shape[1]
    assert len(prep.static_feature_names_) == arrays["x_static"].shape[1]

    prefixes = tuple(f"{raw}_" for raw in RAW_TIMESTAMP_AND_ID_NAMES)
    for name in names:
        assert name not in RAW_TIMESTAMP_AND_ID_NAMES
        assert not name.startswith(prefixes)
    assert prep.rejected_columns_["subject_id_x"] == "identifier"
    assert prep.rejected_columns_["intime"] == "timestamp"
    assert prep.rejected_columns_["window_end_bmi"] == "timestamp"
    assert prep.rejected_columns_["anchor_year"] == "calendar_field"


def test_extra_or_changed_metadata_timestamps_leave_branch_dims_and_values_unchanged():
    base = _synthetic_frame()
    changed = base.copy()
    changed["foo_time"] = [f"2026-02-{day:02d} 08:00:00" for day in range(1, 25)]
    changed["charted_at"] = pd.date_range("2026-03-01", periods=len(changed), freq="h")
    changed["ref_stamp"] = [f"2026-01-{day:02d} 08:00" for day in range(1, 25)]
    changed["intime"] = base["intime"] + pd.Timedelta(hours=5)

    prep_base = _fit(base)
    prep_changed = _fit(changed)

    assert prep_changed.static_feature_names_ == prep_base.static_feature_names_
    assert prep_changed.aggregate_feature_names_ == prep_base.aggregate_feature_names_
    assert prep_changed.summary()["aggregate_dim"] == prep_base.summary()["aggregate_dim"]
    assert prep_changed.summary()["static_dim"] == prep_base.summary()["static_dim"]
    for added in ("foo_time", "charted_at", "ref_stamp", "intime"):
        assert prep_changed.rejected_columns_[added] == "timestamp"

    base_arrays = prep_base.transform(base)
    changed_arrays = prep_changed.transform(changed)
    np.testing.assert_array_equal(base_arrays["x_static"], changed_arrays["x_static"])
    np.testing.assert_array_equal(base_arrays["x_aggregate"], changed_arrays["x_aggregate"])


def test_numeric_timing_summaries_are_kept_while_timestamp_strings_are_rejected():
    frame = _synthetic_frame()
    prep = _fit(frame)

    assert "heart_rate_time_to_first_measurement" in prep.aggregate_columns_
    assert "heart_rate_time_since_last_measurement_at_6h" in prep.aggregate_columns_
    assert "heart_rate_time_to_first_measurement" in prep.aggregate_feature_names_
    assert "heart_rate_time_to_first_measurement" not in prep.rejected_columns_

    # The same name holding date strings is a timestamp, not a numeric summary.
    as_text = frame.assign(heart_rate_time_to_first_measurement=frame["intime"].astype(str))
    _, aggregate, rejected = resolve_branch_features(as_text)
    assert "heart_rate_time_to_first_measurement" not in aggregate
    assert rejected["heart_rate_time_to_first_measurement"] == "timestamp"

    # Name-only resolution (no dtypes) keeps the registry-listed timing summary.
    _, aggregate, rejected = resolve_branch_features(
        ["heart_rate_time_to_first_measurement", "intime"]
    )
    assert aggregate == ["heart_rate_time_to_first_measurement"]
    assert rejected == {"intime": "timestamp"}


def test_unknown_and_disallowed_columns_are_rejected_with_a_reason():
    expected = {
        "subject_id_x_y": "identifier",
        "subject_id_x": "identifier",
        "mortality": "leakage_term",
        "duration_hours": "leakage_term",
        "intime": "timestamp",
        "anchor_year": "calendar_field",
        "admittime_year": "calendar_field",
        "has_metastatic_cancer": "disallowed_by_provenance",
        "prev_dx_endocrine_metabolic_count": "not_six_hour_summary",
        "age_elderly": "not_six_hour_summary",
        "mystery_score": "unknown_to_provenance",
    }

    # Empty static list: pre-ICU history outside the static list is rejected.
    static, aggregate, rejected = resolve_branch_features(
        list(expected), static_candidates=()
    )

    assert static == []
    assert aggregate == []
    assert rejected == expected
    assert set(rejected.values()) <= set(REJECTION_REASONS)

    # With the default static list, prior-history chapter counts and age bins
    # are static inputs.
    static, _, rejected = resolve_branch_features(
        ["prev_dx_endocrine_metabolic_count", "age_elderly"]
    )
    assert static == ["prev_dx_endocrine_metabolic_count", "age_elderly"]
    assert rejected == {}


def test_dtype_and_value_rules_reject_adversarial_columns_with_allowed_names():
    frame = pd.DataFrame(
        {
            "lactate_note": ["high", "low"],
            "lactate_max": [1.0, 2.0],
            "charted_at": pd.to_datetime(["2026-01-01 08:00", "2026-01-01 09:00"]),
            "ref_stamp": ["2026-01-01 08:00", "2026-01-01 09:00"],
            "has_foo": ["yes", "no"],
            "mortality": [0, 1],
        }
    )

    static, aggregate, rejected = resolve_branch_features(frame)

    assert static == []
    assert aggregate == ["lactate_max"]
    assert rejected == {
        "lactate_note": "non_numeric",
        "charted_at": "timestamp",
        "ref_stamp": "timestamp",
        "has_foo": "non_numeric",
        "mortality": "leakage_term",
    }


def test_resolved_buckets_partition_every_column():
    frame = _synthetic_frame()

    static, aggregate, rejected = resolve_branch_features(frame)

    assert len(static) + len(aggregate) + len(rejected) == frame.shape[1]
    assert set(static).isdisjoint(aggregate)
    assert set(aggregate).isdisjoint(rejected)
    assert set(rejected.values()) <= set(REJECTION_REASONS)


def test_static_list_is_identical_across_ablation_configurations():
    frame = _synthetic_frame()
    base = load_mafnet_config()

    resolved = {}
    for name in MAFNET_ABLATIONS:
        cfg = mafnet_ablation_config(base, name)
        use_aggregate = bool(cfg.get("model", {}).get("use_aggregate_branch", True))
        prep = _fit(frame, require_aggregate=use_aggregate)
        resolved[name] = (prep.static_columns_, prep.static_feature_names_)

    expected_static = [col for col in DEFAULT_STATIC_FEATURE_CANDIDATES if col in frame.columns]
    assert set(MAFNET_ABLATIONS) >= {"MAFNet-T", "MAFNet-T+S", "MAFNet-T+S+A"}
    for name, (columns, names) in resolved.items():
        assert columns == expected_static, name
        assert names == resolved["MAFNet-T+S+A"][1], name


def test_legacy_builder_and_trainer_resolve_the_same_branch_membership():
    frame = _synthetic_frame().drop(columns=["gender"])

    matrices = build_static_aggregate_matrices(frame, frame["stay_id"].to_numpy())
    prep = _fit(frame)

    assert matrices.static_columns == prep.static_columns_
    assert matrices.aggregate_columns == prep.aggregate_columns_


def test_missing_required_static_column_raises_and_names_it():
    frame = _synthetic_frame().drop(columns=["prior_metastatic_cancer"])

    with pytest.raises(ValueError, match="prior_metastatic_cancer"):
        _fit(frame)


def test_legacy_metastatic_column_is_named_in_the_missing_schema_error():
    frame = _synthetic_frame().drop(columns=["prior_metastatic_cancer"])
    frame["has_metastatic_cancer"] = 0

    with pytest.raises(ValueError, match="has_metastatic_cancer"):
        _fit(frame)


def test_empty_aggregate_branch_raises_only_when_the_branch_is_enabled():
    frame = _synthetic_frame()[
        ["stay_id", "mortality", "age", "gender_numeric", "prev_dx_count_total", "prior_metastatic_cancer"]
    ]

    with pytest.raises(ValueError, match="aggregate branch is enabled"):
        _fit(frame, require_aggregate=True)

    prep = _fit(frame, require_aggregate=False)
    arrays = prep.transform(frame)
    assert arrays["x_aggregate"].shape == (len(frame), 0)
    assert arrays["x_static"].shape == (len(frame), prep.summary()["static_dim"])
    assert prep.summary()["static_dim"] > 0


def test_transform_rejects_frames_missing_fitted_columns():
    prep = _fit(_synthetic_frame())

    with pytest.raises(ValueError, match="lactate_max"):
        prep.transform(_synthetic_frame().drop(columns=["lactate_max"]))


def test_training_run_summary_records_resolved_branch_features(tmp_path):
    frame = _synthetic_frame()
    cohort = pd.DataFrame(
        {
            "stay_id": frame["stay_id"].to_numpy(),
            "subject_id": frame["subject_id"].to_numpy(),
            "intime": pd.Timestamp("2026-01-01 00:00:00"),
        }
    )
    rows = []
    for idx, stay_id in enumerate(frame["stay_id"]):
        rows.append(
            {
                "stay_id": stay_id,
                "charttime": pd.Timestamp("2026-01-01 00:05:00"),
                "variable": "heart_rate",
                "valuenum": 70.0 + (idx % 6) * 5,
            }
        )
        rows.append(
            {
                "stay_id": stay_id,
                "charttime": pd.Timestamp("2026-01-01 01:00:00"),
                "variable": "lactate",
                "valuenum": 1.0 + (idx % 5) * 0.5,
            }
        )
    events = pd.DataFrame(rows)
    events["event_time"] = events["charttime"]

    result = train_mafnet_from_frames(
        events,
        cohort,
        frame,
        output_dir=tmp_path / "mafnet_run",
        config={
            "data": {"valid_size": 0.20, "test_size": 0.20},
            "model": {"temporal_hidden_dim": 16, "transformer_heads": 4, "transformer_ff_dim": 32},
            "training": {
                "seed": 123,
                "batch_size": 4,
                "pretrain_epochs": 0,
                "max_epochs": 1,
                "early_stopping_patience": 1,
            },
        },
        evaluate_test=False,
    )

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    branch = summary["branch_features"]
    assert branch["static_dim"] == summary["static_feature_count"] > 0
    assert branch["aggregate_dim"] == summary["aggregate_feature_count"] > 0
    assert "intime" not in branch["aggregate_columns"]
    assert branch["rejected_columns"]["intime"] == "timestamp"
    assert branch["rejected_reason_counts"]["identifier"] >= 2
    assert sum(branch["rejected_reason_counts"].values()) == len(branch["rejected_columns"])
