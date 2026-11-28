from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.split_manifest import (
    SPLIT_NAMES,
    apply_split_manifest,
    build_split_manifest,
    load_split_manifest,
    resolve_subject_id,
    save_split_manifest,
)
from experiments.run_model_suite import prepare_tabular_splits, run_model_suite
from features.temporal_tensor_builder import build_15min_temporal_tensors
from training.train_mafnet import prepare_mafnet_datasets


ROOT = Path(__file__).resolve().parents[1]


def _synthetic_features(n_subjects: int = 40, seed: int = 3) -> pd.DataFrame:
    """Synthetic cohort with one to three stays per subject."""
    rng = np.random.default_rng(seed)
    rows = []
    stay_id = 1000
    for subject in range(n_subjects):
        for _ in range(1 + subject % 3):
            rows.append(
                {
                    "subject_id": 5000 + subject,
                    "stay_id": stay_id,
                    "mortality": int(rng.random() < 0.3),
                    "age": float(rng.normal(67, 12)),
                    "gender": "F" if stay_id % 2 == 0 else "M",
                    "gender_numeric": float(stay_id % 2 == 1),
                    "prev_dx_count_total": subject % 4,
                    "prior_metastatic_cancer": int(subject % 7 == 0),
                    "lactate_max": float(rng.gamma(2.0, 1.0)),
                    "map_min": float(rng.normal(72, 12)),
                }
            )
            stay_id += 1
    return pd.DataFrame(rows)


def _shuffle(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _cohort_and_events(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort = pd.DataFrame(
        {
            "stay_id": features["stay_id"].to_numpy(),
            "subject_id": features["subject_id"].to_numpy(),
            "intime": pd.Timestamp("2026-01-01 00:00:00"),
        }
    )
    events = []
    for idx, stay_id in enumerate(features["stay_id"]):
        for minutes, variable, value in [
            (5, "heart_rate", 70.0 + idx % 6),
            (10, "sbp", 110.0 - idx % 4),
            (60, "lactate", 1.0 + (idx % 5) * 0.5),
        ]:
            events.append(
                {
                    "stay_id": stay_id,
                    "event_time": pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=minutes),
                    "variable": variable,
                    "valuenum": value,
                }
            )
    return cohort, pd.DataFrame(events)


def _manifest(features: pd.DataFrame, **kwargs):
    kwargs.setdefault("seed", 11)
    kwargs.setdefault("cohort_version", "synthetic-test")
    return build_split_manifest(features, **kwargs)


def test_shuffled_input_yields_identical_manifest_and_hash():
    features = _synthetic_features()
    manifest_a, meta_a = _manifest(features)
    manifest_b, meta_b = _manifest(_shuffle(features, seed=99))

    pd.testing.assert_frame_equal(manifest_a, manifest_b)
    assert meta_a["manifest_sha256"] == meta_b["manifest_sha256"]
    assert meta_a["splits"] == meta_b["splits"]


def test_patient_isolation_holds_with_multiple_stays_per_subject():
    features = _synthetic_features()
    manifest, metadata = _manifest(features)

    stays_per_subject = manifest.groupby("subject_id")["stay_id"].size()
    assert (stays_per_subject > 1).any()
    splits_per_subject = manifest.groupby("subject_id")["split"].nunique()
    assert (splits_per_subject == 1).all()
    assert set(manifest["split"]) == set(SPLIT_NAMES)
    assert metadata["n_stays"] == len(features)
    assert metadata["n_subjects"] == features["subject_id"].nunique()


def test_tabular_and_mafnet_paths_share_stay_membership_and_order():
    features = _synthetic_features()
    manifest, _ = _manifest(features)

    shuffled_features = _shuffle(features, seed=5)
    tabular = prepare_tabular_splits(shuffled_features, split_manifest=manifest)
    tabular_stays = {
        name: shuffled_features["stay_id"].to_numpy()[tabular["split_indices"][name]]
        for name in SPLIT_NAMES
    }

    cohort, events = _cohort_and_events(features)
    cohort = _shuffle(cohort, seed=6)
    events = _shuffle(events, seed=7)
    raw_bundle = build_15min_temporal_tensors(events, cohort)
    mafnet = prepare_mafnet_datasets(
        raw_bundle,
        _shuffle(features, seed=8),
        evaluate_test=True,
        split_manifest=manifest,
    )
    mafnet_stays = {
        name: mafnet.stay_ids[mafnet.splits[name]] for name in SPLIT_NAMES
    }

    manifest_by_split = {
        name: np.sort(manifest.loc[manifest["split"] == name, "stay_id"].to_numpy())
        for name in SPLIT_NAMES
    }
    for name in SPLIT_NAMES:
        assert np.array_equal(tabular_stays[name], manifest_by_split[name])
        assert np.array_equal(mafnet_stays[name], manifest_by_split[name])
        assert np.array_equal(tabular_stays[name], mafnet_stays[name])


def test_coverage_mismatch_raises_unless_subset_is_allowed():
    features = _synthetic_features()
    manifest, _ = _manifest(features)

    with pytest.raises(ValueError, match="does not cover the frame"):
        apply_split_manifest(features.iloc[:-1], manifest)

    extra = pd.concat(
        [features, features.iloc[[0]].assign(stay_id=99999, subject_id=99999)],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="does not cover the frame"):
        apply_split_manifest(extra, manifest)
    with pytest.raises(ValueError, match="does not cover the frame"):
        apply_split_manifest(extra, manifest, allow_subset=True)

    subset = apply_split_manifest(features.iloc[:-1], manifest, allow_subset=True)
    covered = features["stay_id"].iloc[:-1].to_numpy()
    assert set(np.concatenate(list(subset.values()))) == set(range(len(covered)))


def test_duplicate_stay_raises_in_manifest_and_frame():
    features = _synthetic_features()
    manifest, _ = _manifest(features)

    duplicated = pd.concat([features, features.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        apply_split_manifest(duplicated, manifest)
    with pytest.raises(ValueError, match="unique"):
        build_split_manifest(duplicated, seed=1, cohort_version="synthetic-test")


def test_subject_mismatch_raises():
    features = _synthetic_features()
    manifest, _ = _manifest(features)

    wrong = features.copy()
    wrong.loc[0, "subject_id"] = 77777
    with pytest.raises(ValueError, match="subject_id disagrees"):
        apply_split_manifest(wrong, manifest)


def test_hash_tamper_raises_on_load(tmp_path):
    features = _synthetic_features()
    manifest, metadata = _manifest(features)
    paths = save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")

    loaded, loaded_meta = load_split_manifest(paths["csv"])
    pd.testing.assert_frame_equal(loaded, manifest.sort_values("stay_id").reset_index(drop=True))
    assert loaded_meta["manifest_sha256"] == metadata["manifest_sha256"]

    # Move one single-stay subject to another split. Patient isolation still holds,
    # so only the content hash can catch the change.
    counts = manifest.groupby("subject_id")["stay_id"].size()
    single_subject = counts[counts == 1].index[0]
    tampered = manifest.copy()
    row = tampered["subject_id"] == single_subject
    current = tampered.loc[row, "split"].iloc[0]
    tampered.loc[row, "split"] = "validation" if current != "validation" else "train"
    tampered.loc[:, ["subject_id", "stay_id", "split"]].sort_values("stay_id").to_csv(
        paths["csv"], index=False
    )

    with pytest.raises(ValueError, match="hash mismatch"):
        load_split_manifest(paths["csv"])


def test_save_refuses_metadata_that_does_not_match_manifest(tmp_path):
    features = _synthetic_features()
    manifest, metadata = _manifest(features)
    metadata = dict(metadata, manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="does not match"):
        save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")


def test_suffixed_subject_columns_resolve_to_one_subject():
    frame = pd.DataFrame(
        {
            "subject_id_x": [1, np.nan, 3],
            "subject_id_y": [np.nan, 2, 3],
        }
    )
    resolved = resolve_subject_id(frame)
    assert resolved.tolist() == [1, 2, 3]

    conflicting = frame.assign(subject_id_y=[9, 2, 3])
    with pytest.raises(ValueError, match="disagree"):
        resolve_subject_id(conflicting)


def test_cli_builds_manifest_from_suffixed_extracted_features(tmp_path):
    features = _synthetic_features()
    merged = features.assign(
        subject_id_x=features["subject_id"],
        subject_id_y=features["subject_id"],
    ).drop(columns=["subject_id"])
    features_path = tmp_path / "features.csv"
    merged.to_csv(features_path, index=False)
    output = tmp_path / "split_manifest.csv"

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "make_split_manifest.py"),
            "--features-path",
            str(features_path),
            "--output-path",
            str(output),
            "--cohort-version",
            "synthetic-test",
            "--seed",
            "11",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    manifest, metadata = load_split_manifest(output)
    expected, expected_meta = _manifest(features)
    assert metadata["manifest_sha256"] == expected_meta["manifest_sha256"]
    assert len(manifest) == len(features)

    rerun = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "make_split_manifest.py"),
            "--features-path",
            str(features_path),
            "--output-path",
            str(output),
            "--cohort-version",
            "synthetic-test",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rerun.returncode != 0
    assert "already exists" in rerun.stderr


def test_tabular_prepare_requires_stay_id_when_manifest_is_given():
    features = _synthetic_features()
    manifest, _ = _manifest(features)
    with pytest.raises(ValueError, match="stay_id"):
        prepare_tabular_splits(features.drop(columns=["stay_id"]), split_manifest=manifest)


def test_runner_seed_does_not_change_membership_under_fixed_manifest():
    features = _synthetic_features()
    manifest, _ = _manifest(features)

    first = prepare_tabular_splits(features, split_manifest=manifest, random_state=1)
    second = prepare_tabular_splits(
        features, split_manifest=manifest, random_state=99, valid_size=0.1, test_size=0.3
    )
    for name in SPLIT_NAMES:
        assert np.array_equal(first["split_indices"][name], second["split_indices"][name])


def test_runner_without_manifest_prints_warning(capsys):
    features = _synthetic_features()
    prepare_tabular_splits(features)
    assert "WARNING" in capsys.readouterr().out


def test_model_suite_records_manifest_provenance(tmp_path):
    features = _synthetic_features()
    manifest, metadata = _manifest(features)
    manifest_paths = save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")
    data_path = tmp_path / "features.csv"
    features.to_csv(data_path, index=False)

    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "logistic.yaml").write_text(
        "model:\n  params:\n    max_iter: 500\n", encoding="utf-8"
    )
    out = tmp_path / "suite"
    result = run_model_suite(
        data_path=data_path,
        output_dir=out,
        models=["logistic"],
        config_dir=config_dir,
        bootstrap_iterations=0,
        split_manifest=manifest_paths["csv"],
    )

    split = result["summary"]["split"]
    assert split["source"] == "split_manifest"
    assert split["manifest_sha256"] == metadata["manifest_sha256"]
    assert split["splits"]["test"]["n_rows"] == int((manifest["split"] == "test").sum())

    status = json.loads((out / "model_suite_status.json").read_text(encoding="utf-8"))
    assert status["split"]["manifest_sha256"] == metadata["manifest_sha256"]
    test_ids = pd.read_csv(out / "test_stay_ids.csv")
    expected_test = np.sort(manifest.loc[manifest["split"] == "test", "stay_id"].to_numpy())
    assert np.array_equal(test_ids["stay_id"].to_numpy(), expected_test)
    assert status["test_stay_ids"]["n"] == len(expected_test)


def test_model_suite_rejects_max_rows_with_manifest(tmp_path):
    features = _synthetic_features()
    manifest, metadata = _manifest(features)
    manifest_paths = save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")
    data_path = tmp_path / "features.csv"
    features.to_csv(data_path, index=False)
    with pytest.raises(ValueError, match="max-rows"):
        run_model_suite(
            data_path=data_path,
            output_dir=tmp_path / "suite",
            models=["logistic"],
            config_dir=tmp_path,
            bootstrap_iterations=0,
            max_rows=10,
            split_manifest=manifest_paths["csv"],
        )


def test_build_feature_matrix_excludes_suffixed_identifier_columns():
    from data.schema import build_feature_matrix, is_identifier_column

    frame = pd.DataFrame(
        {
            "subject_id_x": [1, 2],
            "subject_id_y": [1, 2],
            "hadm_id_x": [10, 20],
            "stay_id_y": [100, 200],
            "icustay_id_x_y": [5, 6],
            "age": [60.0, 70.0],
            "mortality": [0, 1],
        }
    )
    X, dropped = build_feature_matrix(frame)
    assert list(X.columns) == ["age"]
    assert {"subject_id_x", "subject_id_y", "hadm_id_x", "stay_id_y"} <= set(dropped)
    assert is_identifier_column("subject_id_x")
    assert not is_identifier_column("age_x")


_FAST_MAFNET_CONFIG = {
    "data": {"valid_size": 0.20, "test_size": 0.20},
    "model": {
        "temporal_hidden_dim": 16,
        "transformer_heads": 4,
        "transformer_ff_dim": 32,
    },
    "training": {
        "seed": 123,
        "batch_size": 16,
        "pretrain_epochs": 0,
        "max_epochs": 1,
        "early_stopping_patience": 1,
    },
}


def test_mafnet_runner_records_manifest_provenance(tmp_path):
    from training.train_mafnet import train_mafnet_from_frames

    features = _synthetic_features()
    manifest, metadata = _manifest(features)
    manifest_paths = save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")
    cohort, events = _cohort_and_events(features)

    result = train_mafnet_from_frames(
        events,
        cohort,
        features,
        output_dir=tmp_path / "mafnet_run",
        config=_FAST_MAFNET_CONFIG,
        evaluate_test=True,
        split_manifest=manifest_paths["csv"],
    )

    run_summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert run_summary["split"]["source"] == "split_manifest"
    assert run_summary["split"]["manifest_sha256"] == metadata["manifest_sha256"]
    test_ids = pd.read_csv(tmp_path / "mafnet_run" / "test_stay_ids.csv")
    expected_test = np.sort(manifest.loc[manifest["split"] == "test", "stay_id"].to_numpy())
    assert np.array_equal(test_ids["stay_id"].to_numpy(), expected_test)


def test_mafnet_ablation_runner_passes_manifest_through(tmp_path):
    from experiments.run_mafnet_ablations import run_mafnet_ablations_from_frames

    features = _synthetic_features()
    manifest, metadata = _manifest(features)
    manifest_paths = save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")
    cohort, events = _cohort_and_events(features)

    result = run_mafnet_ablations_from_frames(
        events,
        cohort,
        features,
        output_dir=tmp_path / "ablations",
        config=_FAST_MAFNET_CONFIG,
        ablations=["NoPretrain"],
        evaluate_test=True,
        split_manifest=manifest_paths["csv"],
    )

    summary = json.loads(
        (tmp_path / "ablations" / "mafnet_ablation_summary.json").read_text(encoding="utf-8")
    )
    assert summary["split"]["manifest_sha256"] == metadata["manifest_sha256"]
    run_summary = json.loads(
        (tmp_path / "ablations" / "nopretrain" / "run_summary.json").read_text(encoding="utf-8")
    )
    assert run_summary["split"]["source"] == "split_manifest"
    assert len(result["results"]) == 1


def test_xgboost_load_data_uses_manifest_split(tmp_path):
    pytest.importorskip("xgboost")
    from models.xgboost import ICUMortalityXGBoost

    features = _synthetic_features().drop(columns=["gender"])  # numeric-only inputs
    manifest, metadata = _manifest(features)
    paths = save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")
    data_path = tmp_path / "features.csv"
    _shuffle(features, seed=12).to_csv(data_path, index=False)

    model = ICUMortalityXGBoost(output_dir=str(tmp_path / "xgb"))
    model.load_data(str(data_path), split_manifest=paths["csv"])

    written = pd.read_csv(data_path)
    assert model.split_provenance["source"] == "split_manifest"
    assert model.split_provenance["manifest_sha256"] == metadata["manifest_sha256"]
    for name in SPLIT_NAMES:
        expected = np.sort(manifest.loc[manifest["split"] == name, "stay_id"].to_numpy())
        assert np.array_equal(
            written["stay_id"].to_numpy()[model.split_indices[name]], expected
        )
    expected_test = np.sort(manifest.loc[manifest["split"] == "test", "stay_id"].to_numpy())
    assert np.array_equal(model.test_stay_ids, expected_test)


def test_run_without_manifest_writes_no_test_stay_file(tmp_path):
    features = _synthetic_features()
    data_path = tmp_path / "features.csv"
    features.to_csv(data_path, index=False)
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "logistic.yaml").write_text(
        "model:\n  params:\n    max_iter: 500\n", encoding="utf-8"
    )
    out = tmp_path / "suite"
    result = run_model_suite(
        data_path=data_path,
        output_dir=out,
        models=["logistic"],
        config_dir=config_dir,
        bootstrap_iterations=0,
    )
    assert result["summary"]["split"]["source"] == "in_run_random_split"
    assert result["summary"]["test_stay_ids"] is None
    assert not (out / "test_stay_ids.csv").exists()
