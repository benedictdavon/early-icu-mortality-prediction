"""Synthetic checks that learned preprocessing and selection are fit on training rows only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from data.split_manifest import (
    apply_split_manifest,
    build_split_manifest,
    save_split_manifest,
)
from experiments.run_model_suite import prepare_tabular_splits, run_model_suite
from preprocessing.train_only import TrainOnlyFeaturePipeline
from preprocessing.validation import clean_clinical_measurements


def _synthetic_extract(n_rows: int = 240, seed: int = 0) -> pd.DataFrame:
    """Extracted-style features with IDs, a target and a planted leakage trap.

    `trap` is noise on every row. Once a fixed manifest is applied, its validation and
    test values are overwritten with the label, so only an all-rows fit can exploit it.
    """
    rng = np.random.default_rng(seed)
    mortality = rng.binomial(1, 0.3, n_rows)
    lactate = rng.gamma(2.0, 1.0, n_rows)
    lactate[rng.random(n_rows) < 0.1] = np.nan
    days = rng.integers(1, 29, n_rows)
    return pd.DataFrame(
        {
            "stay_id": 1000 + 7 * np.arange(n_rows),
            "subject_id": 500 + np.arange(n_rows),
            "mortality": mortality,
            "sig_a": mortality * 1.5 + rng.normal(0, 1, n_rows),
            "sig_b": mortality * 0.8 + rng.normal(0, 1, n_rows),
            "noise_1": rng.normal(0, 1, n_rows),
            "noise_2": rng.normal(0, 1, n_rows),
            "noise_3": rng.normal(0, 1, n_rows),
            "noise_4": rng.normal(0, 1, n_rows),
            "trap": rng.normal(0, 1, n_rows),
            "const_flag": np.ones(n_rows),
            "lactate_max": lactate,
            "sex": np.where(rng.random(n_rows) < 0.5, "F", "M"),
            "window_end": [f"2150-01-{day:02d} 08:00:00" for day in days],
        }
    )


def _fixture():
    """Synthetic data, a fixed manifest, and the trap set on validation and test rows."""
    df = _synthetic_extract()
    manifest, metadata = build_split_manifest(
        df, cohort_version="synthetic-test", seed=5, valid_size=0.25, test_size=0.25
    )
    positions = apply_split_manifest(df, manifest)
    held_out = np.concatenate([positions["validation"], positions["test"]])
    df.iloc[held_out, df.columns.get_loc("trap")] = df["mortality"].to_numpy()[held_out]
    return df, manifest, metadata, positions


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["stay_id", "subject_id", "mortality"])


def _learned_state(prepared: dict) -> dict:
    """Statistics the suite's train-only ColumnTransformer learned on training rows."""
    pre = prepared["preprocessor"]
    categorical = pre.named_transformers_["categorical"]
    return {
        "numeric_imputer": pre.named_transformers_["numeric"]
        .named_steps["imputer"]
        .statistics_,
        "categorical_imputer": categorical.named_steps["imputer"].statistics_,
        "categories": [list(cats) for cats in categorical.named_steps["encoder"].categories_],
    }


def _assert_same_state(first: dict, second: dict) -> None:
    assert first["selected_features"] == second["selected_features"]
    assert first["feature_scores"].keys() == second["feature_scores"].keys()
    for col, score in first["feature_scores"].items():
        assert second["feature_scores"][col] == pytest.approx(score, abs=0.0)


def test_label_changes_outside_training_leave_selection_and_statistics_identical():
    data, manifest, _, positions = _fixture()
    changed = data.copy()
    held_out = np.concatenate([positions["validation"], positions["test"]])
    changed.iloc[held_out, changed.columns.get_loc("mortality")] = (
        1 - changed["mortality"].to_numpy()[held_out]
    )

    base = prepare_tabular_splits(
        data, split_manifest=manifest, feature_selection="xgboost", max_features=3
    )
    flipped = prepare_tabular_splits(
        changed, split_manifest=manifest, feature_selection="xgboost", max_features=3
    )

    _assert_same_state(base["feature_selection"], flipped["feature_selection"])
    # Teeth check: an all-rows fit does respond to the same label change.
    leaky_base = TrainOnlyFeaturePipeline(selection="xgboost", max_features=3).fit(
        _feature_frame(data), data["mortality"].to_numpy()
    )
    leaky_flipped = TrainOnlyFeaturePipeline(selection="xgboost", max_features=3).fit(
        _feature_frame(changed), changed["mortality"].to_numpy()
    )
    assert leaky_base.feature_scores_ != leaky_flipped.feature_scores_
    base_state, flipped_state = _learned_state(base), _learned_state(flipped)
    np.testing.assert_array_equal(
        base_state["numeric_imputer"], flipped_state["numeric_imputer"]
    )
    np.testing.assert_array_equal(
        base_state["categorical_imputer"], flipped_state["categorical_imputer"]
    )
    assert base_state["categories"] == flipped_state["categories"]
    # The labels themselves did change, so the test compares two different targets.
    assert not np.array_equal(base["y_valid"], flipped["y_valid"])


def test_validation_and_test_feature_values_do_not_change_fitted_state():
    data, manifest, _, positions = _fixture()
    changed = data.copy()
    held_out = np.concatenate([positions["validation"], positions["test"]])
    for col in ["noise_1", "noise_2", "sig_a", "lactate_max"]:
        values = changed[col].to_numpy(dtype=float).copy()
        values[held_out] = values[held_out] * 1000.0 + 50.0
        changed[col] = values
    values = changed["lactate_max"].to_numpy(dtype=float).copy()
    values[held_out[:10]] = np.nan
    changed["lactate_max"] = values
    sex = changed["sex"].to_numpy(dtype=object).copy()
    sex[held_out[:10]] = "X"  # a category never seen in training rows
    changed["sex"] = sex

    base = prepare_tabular_splits(
        data, split_manifest=manifest, feature_selection="logistic", max_features=3
    )
    shifted = prepare_tabular_splits(
        changed, split_manifest=manifest, feature_selection="logistic", max_features=3
    )

    _assert_same_state(base["feature_selection"], shifted["feature_selection"])
    base_state, shifted_state = _learned_state(base), _learned_state(shifted)
    np.testing.assert_array_equal(
        base_state["numeric_imputer"], shifted_state["numeric_imputer"]
    )
    assert base_state["categories"] == shifted_state["categories"]
    assert "X" not in shifted_state["categories"][0]
    assert not np.array_equal(base["X_valid"], shifted["X_valid"])


def test_all_rows_fit_would_exploit_held_out_labels_through_the_trap():
    """Shows the fixture has teeth: fitting on all rows raises the trap's importance."""
    data, _, _, positions = _fixture()
    features = _feature_frame(data)
    train = positions["train"]
    train_only = TrainOnlyFeaturePipeline(selection="xgboost", max_features=3).fit(
        features.iloc[train], data["mortality"].to_numpy()[train]
    )
    all_rows = TrainOnlyFeaturePipeline(selection="xgboost", max_features=3).fit(
        features, data["mortality"].to_numpy()
    )

    assert "trap" in all_rows.selected_features_
    assert all_rows.feature_scores_["trap"] > 1.5 * train_only.feature_scores_["trap"]


def test_shuffled_input_rows_give_identical_selection_and_learned_bounds():
    data, manifest, _, positions = _fixture()
    features = _feature_frame(data)
    train = positions["train"]
    y_train = data["mortality"].to_numpy()[train]
    rng = np.random.default_rng(123)
    order = rng.permutation(len(train))

    def fit(frame, labels):
        return TrainOnlyFeaturePipeline(
            selection="xgboost",
            max_features=4,
            clip_quantiles=(0.05, 0.95),
            low_variance_threshold=1e-9,
        ).fit(frame, labels)

    original = fit(features.iloc[train], y_train)
    shuffled = fit(features.iloc[train].iloc[order], y_train[order])

    assert original.selected_features_ == shuffled.selected_features_
    assert original.dropped_low_variance_ == shuffled.dropped_low_variance_ == ["const_flag"]
    assert original.clip_bounds_ == shuffled.clip_bounds_
    assert original.dropped_datetime_columns_ == ["window_end"]
    _assert_same_state(original.summary(), shuffled.summary())

    shuffled_data = data.sample(frac=1.0, random_state=11).reset_index(drop=True)
    base = prepare_tabular_splits(
        data, split_manifest=manifest, feature_selection="xgboost", max_features=3
    )
    reordered = prepare_tabular_splits(
        shuffled_data, split_manifest=manifest, feature_selection="xgboost", max_features=3
    )
    _assert_same_state(base["feature_selection"], reordered["feature_selection"])
    base_state, reordered_state = _learned_state(base), _learned_state(reordered)
    np.testing.assert_array_equal(
        base_state["numeric_imputer"], reordered_state["numeric_imputer"]
    )
    base_test_ids = data["stay_id"].to_numpy()[base["split_indices"]["test"]]
    reordered_test_ids = shuffled_data["stay_id"].to_numpy()[reordered["split_indices"]["test"]]
    np.testing.assert_array_equal(base_test_ids, reordered_test_ids)


def test_row_wise_steps_give_the_same_row_output_regardless_of_other_rows():
    row_wise = [
        "add_polynomial_features",
        "add_advanced_clinical_features",
        "identify_critical_values",
        "add_temporal_trends",
    ]
    target = {
        "heart_rate_mean": 95.0, "heart_rate_min": 80.0, "heart_rate_max": 110.0,
        "sbp_mean": 100.0, "sbp_min": 90.0, "sbp_max": 130.0,
        "map_mean": 62.0, "map_min": 58.0, "spo2_mean": 90.0,
        "temp_mean": 37.0, "temp_min": 36.0, "temp_max": 39.8,
        "resp_rate_mean": 22.0, "resp_rate_min": 18.0, "resp_rate_max": 30.0,
        "lactate_mean": 2.5, "lactate_max": 4.5, "lactate_min": 1.0,
        "pao2_mean": 80.0, "fio2_mean": 0.5, "creatinine_max": 3.5,
        "bilirubin_max": 1.0, "inr_mean": 1.4, "platelets_min": 120.0,
    }
    others = {col: value * 37.0 for col, value in target.items()}
    frame = pd.DataFrame([target, others, {**target, "lactate_mean": 0.2}, others])
    before = frame.copy()

    pipeline = TrainOnlyFeaturePipeline(row_wise_steps=row_wise).fit(frame)
    full = pipeline.transform(frame)
    alone = pipeline.transform(frame.iloc[[0]])

    pd.testing.assert_frame_equal(full.iloc[[0]], alone)
    pd.testing.assert_frame_equal(frame, before)  # the pipeline does not mutate its input
    assert "shock_index_mean" in full.columns
    assert "lactate_max_critical" in full.columns


def test_median_based_unit_conversion_is_not_row_wise():
    """Classification check: a column-median unit rule changes one row by its neighbours."""
    with_high_median = pd.DataFrame({"bilirubin_mean": [25.0, 26.0, 27.0]})
    with_low_median = pd.DataFrame({"bilirubin_mean": [25.0, 5.0, 6.0]})

    converted = clean_clinical_measurements(with_high_median)["bilirubin_mean"].iloc[0]
    unchanged = clean_clinical_measurements(with_low_median)["bilirubin_mean"].iloc[0]

    assert converted == pytest.approx(25.0 / 17.1)
    assert unchanged == pytest.approx(25.0)


def test_selection_needs_a_feature_budget_and_labels():
    with pytest.raises(ValueError, match="max-features"):
        TrainOnlyFeaturePipeline(selection="xgboost")
    with pytest.raises(ValueError, match="labels"):
        TrainOnlyFeaturePipeline(selection="logistic", max_features=2).fit(
            pd.DataFrame({"a": [1.0, 2.0]})
        )


def test_transform_refuses_input_missing_a_fitted_feature():
    frame = _feature_frame(_synthetic_extract(60))
    pipeline = TrainOnlyFeaturePipeline().fit(frame)
    with pytest.raises(ValueError, match="missing fitted features"):
        pipeline.transform(frame.drop(columns=["sig_a"]))


@pytest.mark.parametrize(
    ("method", "max_features"),
    [("none", None), ("xgboost", 3), ("logistic", 3)],
)
def test_suite_status_records_selection_and_preprocessing_scope(tmp_path, method, max_features):
    data, manifest, metadata, _ = _fixture()
    data_path = tmp_path / "extracted.csv"
    data.to_csv(data_path, index=False)
    manifest_path = tmp_path / "manifest.csv"
    save_split_manifest(manifest, metadata, manifest_path)
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "logistic.yaml").write_text(
        "model:\n  params:\n    C: 1.0\n    max_iter: 500\n", encoding="utf-8"
    )

    out = tmp_path / "suite"
    run_model_suite(
        data_path=data_path,
        output_dir=out,
        models=["logistic"],
        config_dir=config_dir,
        bootstrap_iterations=0,
        split_manifest=manifest_path,
        feature_selection=method,
        max_features=max_features,
    )
    status = json.loads((out / "model_suite_status.json").read_text(encoding="utf-8"))

    selection = status["feature_selection"]
    assert selection["method"] == method
    assert selection["selected_feature_count"] == len(selection["selected_features"])
    assert selection["dropped_datetime_columns"] == ["window_end"]
    assert "window_end" not in selection["selected_features"]
    assert "sex" in selection["selected_features"]  # categorical columns are always kept
    numeric_selected = [col for col in selection["selected_features"] if col != "sex"]
    if method == "none":
        assert selection["preprocessing_scope"]["label_dependent_steps"] == []
        assert "trap" in selection["selected_features"]
    else:
        assert len(numeric_selected) == max_features
        assert selection["preprocessing_scope"]["label_dependent_steps"] == [
            f"selection:{method}"
        ]
        assert set(numeric_selected) <= set(selection["feature_scores"])
    assert status["split"]["source"] == "split_manifest"
    assert status["statuses"][0]["status"] == "completed"


def test_suite_refuses_split_manifest_on_csv_without_stay_id(tmp_path):
    data, manifest, metadata, _ = _fixture()
    data_path = tmp_path / "no_stay_id.csv"
    data.drop(columns=["stay_id"]).to_csv(data_path, index=False)
    manifest_path = tmp_path / "manifest.csv"
    save_split_manifest(manifest, metadata, manifest_path)

    with pytest.raises(ValueError, match="stay_id"):
        run_model_suite(
            data_path=data_path,
            output_dir=tmp_path / "suite",
            models=["logistic"],
            bootstrap_iterations=0,
            split_manifest=manifest_path,
        )


def test_suite_warns_loudly_on_historical_all_rows_csv(tmp_path, capsys):
    data, _, _, _ = _fixture()
    data_path = tmp_path / "preprocessed_all_rows.csv"
    data.drop(columns=["stay_id", "subject_id"]).to_csv(data_path, index=False)
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "logistic.yaml").write_text("model:\n  params:\n    max_iter: 200\n", encoding="utf-8")

    run_model_suite(
        data_path=data_path,
        output_dir=tmp_path / "suite",
        models=["logistic"],
        config_dir=config_dir,
        bootstrap_iterations=0,
    )

    printed = capsys.readouterr().out
    assert "WARNING: model suite input" in printed
    assert "NOT valid input for corrected" in printed


def test_clip_bounds_and_low_variance_ignore_validation_and_test_rows():
    data, _, _, positions = _fixture()
    train = positions["train"]
    held_out = np.concatenate([positions["validation"], positions["test"]])
    features = _feature_frame(data)
    shifted = features.copy()
    shifted.iloc[held_out, shifted.columns.get_loc("sig_a")] = 1e6
    shifted.iloc[held_out, shifted.columns.get_loc("noise_1")] = -1e6
    labels = data["mortality"].to_numpy()
    flipped = labels.copy()
    flipped[held_out] = 1 - flipped[held_out]

    def fit(frame, y):
        return TrainOnlyFeaturePipeline(
            selection="logistic",
            max_features=3,
            clip_quantiles=(0.05, 0.95),
            low_variance_threshold=1e-9,
        ).fit(frame.iloc[train], y[train])

    base = fit(features, labels)
    changed = fit(shifted, flipped)

    assert base.clip_bounds_ == changed.clip_bounds_
    assert base.clip_bounds_["sig_a"][1] < 1e6
    assert base.dropped_low_variance_ == changed.dropped_low_variance_ == ["const_flag"]
    assert base.selected_features_ == changed.selected_features_


def test_xgboost_base_loader_uses_training_categories_and_selection(tmp_path):
    from models.xgboost import ICUMortalityXGBoost

    data, manifest, metadata, positions = _fixture()
    data_path = tmp_path / "extracted.csv"
    held_out = positions["test"][:5]
    unseen = data.copy()
    unseen.iloc[held_out, unseen.columns.get_loc("sex")] = "X"  # never seen in training rows
    unseen.to_csv(data_path, index=False)
    manifest_path = tmp_path / "manifest.csv"
    save_split_manifest(manifest, metadata, manifest_path)

    model = ICUMortalityXGBoost(output_dir=str(tmp_path / "xgb"), gpu_device="cpu")
    model.load_data(str(data_path), split_manifest=manifest_path)
    assert "sex_M" in model.feature_names
    assert not any(name.startswith("sex_X") for name in model.feature_names)
    assert "window_end" not in model.feature_names

    selected = ICUMortalityXGBoost(output_dir=str(tmp_path / "xgb_sel"), gpu_device="cpu")
    selected.load_data(
        str(data_path),
        split_manifest=manifest_path,
        feature_selection="xgboost",
        max_features=3,
    )
    assert len(selected.feature_names) == 3
    assert selected.feature_names == selected.feature_selection_summary["selected_features"]
    assert selected.X_train.shape[1] == 3
    assert selected.feature_selection_summary["preprocessing_scope"]["label_dependent_steps"] == [
        "selection:xgboost"
    ]


def test_historical_preprocessing_module_states_it_is_not_benchmark_input():
    import data_preprocessing

    assert "NOT valid input for the corrected benchmark" in data_preprocessing.__doc__
    assert "fits its steps on ALL rows" in data_preprocessing.ALL_ROWS_WARNING
