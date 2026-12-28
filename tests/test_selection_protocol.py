"""Selection protocol: validation-only ranking, frozen records, and per-fold tuning.

Everything here is synthetic and runs on CPU. The MAFNet trainer is replaced with
fakes where the test is about ordering and the frozen record, not about learning.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from data.split_manifest import build_split_manifest, save_split_manifest
from evaluation.calibration import apply_probability_calibrator, fit_probability_calibrator
from evaluation.reporting import apply_frozen_thresholds, select_validation_thresholds
from evaluation.selection import (
    SELECTION_FILENAME,
    assert_validation_column,
    rank_candidates,
    rank_long_validation_rows,
)
from experiments import generate_final_polish_reports as polish
from experiments.generate_final_summary import select_primary_results
from experiments.run_model_suite import run_model_suite
from models.base.risk_model import _resolve_model_param_names
from models.tabular.logistic import LogisticRiskModel
from preprocessing.train_only import TrainOnlyFeaturePipeline
from training.train_mafnet import MAFNetRunResult


# --------------------------------------------------------------------------
# Ranking guard
# --------------------------------------------------------------------------


def test_candidate_ranking_uses_validation_ap_and_refuses_test_columns():
    table = pd.DataFrame(
        {
            "name": ["a", "b", "c"],
            "validation_average_precision": [0.60, 0.60, 0.40],
            "validation_auc_roc": [0.70, 0.75, 0.90],
            "test_average_precision": [0.10, 0.10, 0.99],
        }
    )
    ranked = rank_candidates(table, name_col="name")
    # Validation AP decides; the AUROC tie-break puts b ahead of a. Test AP is ignored.
    assert list(ranked["name"]) == ["b", "a", "c"]

    with pytest.raises(ValueError, match="test column"):
        rank_candidates(table, name_col="name", primary="test_average_precision")
    with pytest.raises(ValueError, match="validation columns"):
        rank_candidates(table, name_col="name", primary="average_precision")
    with pytest.raises(ValueError, match="test column"):
        rank_candidates(table, name_col="name", tiebreak="test_auc_roc")
    with pytest.raises(ValueError, match="test column"):
        assert_validation_column("test_auc_roc")


def test_long_ranking_never_falls_back_to_test_rows():
    results = pd.DataFrame(
        {
            "model_name": ["lgbm", "lgbm"],
            "split": ["test", "test"],
            "threshold_policy": ["balanced_f1", "high_precision"],
            "average_precision": [0.9, 0.9],
            "auc_roc": [0.9, 0.9],
        }
    )
    with pytest.raises(ValueError, match="refusing to fall back to test"):
        rank_long_validation_rows(results)


def test_final_summary_picks_validation_winner_when_test_disagrees():
    results = pd.DataFrame(
        [
            {"model_name": "logistic", "split": "validation", "threshold_policy": "balanced_f1", "average_precision": 0.61, "auc_roc": 0.80},
            {"model_name": "xgboost", "split": "validation", "threshold_policy": "balanced_f1", "average_precision": 0.50, "auc_roc": 0.74},
            {"model_name": "logistic", "split": "test", "threshold_policy": "balanced_f1", "average_precision": 0.42, "auc_roc": 0.71, "f1": 0.4, "recall": 0.6, "precision": 0.4, "npv": 0.8, "brier_score": 0.2, "accuracy": 0.7, "specificity": 0.7, "threshold": 0.4, "n": 24},
            {"model_name": "xgboost", "split": "test", "threshold_policy": "balanced_f1", "average_precision": 0.55, "auc_roc": 0.79, "f1": 0.5, "recall": 0.7, "precision": 0.5, "npv": 0.9, "brier_score": 0.2, "accuracy": 0.7, "specificity": 0.7, "threshold": 0.4, "n": 24},
        ]
    )
    primary = select_primary_results(results, "balanced_f1")
    assert list(primary["model_name"]) == ["logistic", "xgboost"]


def test_polish_suite_ranking_uses_validation_results(tmp_path):
    run_dir = tmp_path / "run"
    suite = run_dir / "model_suite"
    suite.mkdir(parents=True)
    rows = []
    for name, val_ap, test_ap in [("lightgbm", 0.40, 0.90), ("xgboost", 0.70, 0.10)]:
        for split, ap in [("validation", val_ap), ("test", test_ap)]:
            rows.append(
                {
                    "model_name": name,
                    "split": split,
                    "threshold_policy": "balanced_f1",
                    "average_precision": ap,
                    "auc_roc": 0.7,
                }
            )
    pd.DataFrame(rows).to_csv(suite / "model_suite_results.csv", index=False)
    pd.DataFrame(
        [
            {"model_name": "lightgbm", "split": "test", "threshold_policy": "balanced_f1", "average_precision": 0.90, "auc_roc": 0.7},
            {"model_name": "xgboost", "split": "test", "threshold_policy": "balanced_f1", "average_precision": 0.10, "auc_roc": 0.7},
        ]
    ).to_csv(suite / "model_comparison_table.csv", index=False)

    ordered = polish._test_model_suite(run_dir)
    assert list(ordered["model_name"]) == ["xgboost", "lightgbm"]


# --------------------------------------------------------------------------
# Calibration and thresholds: fitted on validation, applied unchanged to test
# --------------------------------------------------------------------------


def test_thresholds_and_calibrator_are_fixed_before_test_is_applied():
    rng = np.random.default_rng(0)
    y_valid = rng.integers(0, 2, 200)
    p_valid = np.clip(0.3 * y_valid + rng.random(200) * 0.6, 0.01, 0.99)
    y_test = rng.integers(0, 2, 200)
    p_test = np.clip(rng.random(200), 0.01, 0.99)

    thresholds = select_validation_thresholds(y_valid, p_valid)
    calibrator = fit_probability_calibrator(p_valid, y_valid, method="platt")
    before_thresholds = json.dumps(thresholds, sort_keys=True)
    before_calibration = calibrator.to_metadata()

    # Flip the test labels and apply everything again: nothing learned may move.
    flipped_test = 1 - y_test
    apply_probability_calibrator(calibrator, p_test)
    apply_frozen_thresholds("m", y_valid, p_valid, flipped_test, p_test, thresholds)

    assert json.dumps(thresholds, sort_keys=True) == before_thresholds
    assert calibrator.to_metadata() == before_calibration
    assert thresholds == select_validation_thresholds(y_valid, p_valid)


# --------------------------------------------------------------------------
# MAFNet ablation runner: two phases, validation-only ranking, frozen record
# --------------------------------------------------------------------------

VALIDATION_AP = {"MAFNet-T": 0.60, "MAFNet-T+S": 0.45}


def _install_fake_mafnet(monkeypatch, test_ap: dict, calls: list):
    import experiments.run_mafnet_ablations as runner

    def fake_build(events, cohort, *, config=None, config_path=None):
        return {}

    def fake_train(raw_bundle, feature_frame, *, output_dir, config, config_path, device, evaluate_test, split_manifest=None):
        assert evaluate_test is False, "training phase must not evaluate test"
        calls.append(("train", Path(output_dir).name))
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        name = config["experiment"]["ablation_name"]
        checkpoint = out / "best_model.pt"
        checkpoint.write_bytes(f"checkpoint-{name}".encode("utf-8"))
        summary = out / "run_summary.json"
        summary.write_text(json.dumps({"n_train": 100, "n_validation": 40, "n_test": 0}), encoding="utf-8")
        return MAFNetRunResult(
            output_dir=out,
            history=[],
            validation_metrics={
                "average_precision": VALIDATION_AP[name],
                "auc_roc": 0.7,
                "brier_score": 0.2,
                "probability_source": "raw_sigmoid",
            },
            test_metrics=None,
            best_checkpoint_path=checkpoint,
            pretrained_checkpoint_path=None,
            summary_path=summary,
            platt_calibrator_path=None,
            isotonic_calibrator_path=None,
            calibration_model_path=None,
            validation_calibration_path=None,
            test_calibration_path=None,
        )

    def fake_evaluate(raw_bundle, feature_frame, *, run_dir, config, config_path, device, split_manifest, frozen):
        out = Path(run_dir)
        # The frozen record must already exist when test is evaluated.
        assert (out.parent / SELECTION_FILENAME).exists()
        assert frozen["checkpoint"]["path"] == "best_model.pt"
        name = config["experiment"]["ablation_name"]
        calls.append(("test", name))
        return {
            "average_precision": test_ap[name],
            "auc_roc": 0.5,
            "brier_score": 0.3,
            "probability_source": "raw_sigmoid",
        }

    monkeypatch.setattr(runner, "build_mafnet_temporal_bundle", fake_build)
    monkeypatch.setattr(runner, "train_mafnet_from_bundle", fake_train)
    monkeypatch.setattr(runner, "evaluate_frozen_mafnet_run", fake_evaluate)


def test_mafnet_ablation_selects_on_validation_even_when_test_disagrees(tmp_path, monkeypatch):
    from experiments.run_mafnet_ablations import run_mafnet_ablations_from_frames

    calls: list = []
    # On test, the validation loser is far better.
    _install_fake_mafnet(monkeypatch, {"MAFNet-T": 0.20, "MAFNet-T+S": 0.90}, calls)
    out = tmp_path / "ablations"
    result = run_mafnet_ablations_from_frames(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
        output_dir=out,
        ablations=["MAFNet-T", "MAFNet-T+S"],
        evaluate_test=True,
    )

    record = json.loads((out / SELECTION_FILENAME).read_text(encoding="utf-8"))
    assert record["selected"] == "MAFNet-T"
    assert [c["name"] for c in record["candidates"]] == ["MAFNet-T", "MAFNet-T+S"]
    assert "test" not in json.dumps(record)
    table = result["results"]
    assert list(table["ablation"]) == ["MAFNet-T", "MAFNet-T+S"]
    assert list(table["test_average_precision"]) == [0.20, 0.90]
    # Training ran for every candidate before any test evaluation.
    assert [kind for kind, _ in calls[:2]] == ["train", "train"]
    assert all(kind == "test" for kind, _ in calls[2:])


def test_mafnet_selection_json_is_byte_identical_when_test_labels_change(tmp_path, monkeypatch):
    from experiments.run_mafnet_ablations import run_mafnet_ablations_from_frames

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    _install_fake_mafnet(monkeypatch, {"MAFNet-T": 0.20, "MAFNet-T+S": 0.90}, [])
    run_mafnet_ablations_from_frames(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
        output_dir=first_dir, ablations=["MAFNet-T", "MAFNet-T+S"], evaluate_test=True,
    )
    _install_fake_mafnet(monkeypatch, {"MAFNet-T": 0.95, "MAFNet-T+S": 0.05}, [])
    run_mafnet_ablations_from_frames(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
        output_dir=second_dir, ablations=["MAFNet-T", "MAFNet-T+S"], evaluate_test=True,
    )

    assert (first_dir / SELECTION_FILENAME).read_bytes() == (second_dir / SELECTION_FILENAME).read_bytes()
    first_table = pd.read_csv(first_dir / "mafnet_ablation_results.csv")
    second_table = pd.read_csv(second_dir / "mafnet_ablation_results.csv")
    assert not first_table["test_average_precision"].equals(second_table["test_average_precision"])


# --------------------------------------------------------------------------
# Tabular suite: frozen record written before test, perturbation-stable
# --------------------------------------------------------------------------


def _suite_features(n_rows: int = 160, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(67, 12, n_rows)
    lactate = rng.gamma(2.0, 1.0, n_rows)
    map_min = rng.normal(72, 12, n_rows)
    score = 0.04 * (age - 65) + 0.8 * lactate - 0.05 * (map_min - 70)
    mortality = (score > np.quantile(score, 0.7)).astype(int)
    return pd.DataFrame(
        {
            "subject_id": np.arange(n_rows) + 5000,
            "stay_id": np.arange(n_rows) + 1000,
            "age": age,
            "lactate_max": lactate,
            "map_min": map_min,
            "gender": np.where(np.arange(n_rows) % 2 == 0, "F", "M"),
            "mortality": mortality,
        }
    )


def _write_model_config(config_dir: Path, *, search: bool) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    body = "model:\n  params:\n    C: 1.0\n    max_iter: 500\n"
    if search:
        body += (
            "  search:\n    enabled: true\n    n_iter: 2\n    cv: 2\n    n_jobs: 1\n"
            "    param_distributions:\n      C: [0.1, 1.0]\n"
        )
    (config_dir / "logistic.yaml").write_text(body, encoding="utf-8")


def test_tabular_selection_json_is_byte_identical_when_test_labels_change(tmp_path):
    features = _suite_features()
    manifest, metadata = build_split_manifest(features, seed=11, cohort_version="synthetic-test")
    manifest_paths = save_split_manifest(manifest, metadata, tmp_path / "split_manifest.csv")
    config_dir = tmp_path / "configs"
    _write_model_config(config_dir, search=False)

    # Test rows are fixed by the manifest, so flipping their labels changes only the test pass.
    test_ids = set(manifest.loc[manifest["split"] == "test", "stay_id"])
    flipped = features.copy()
    mask = flipped["stay_id"].isin(test_ids)
    flipped.loc[mask, "mortality"] = 1 - flipped.loc[mask, "mortality"]

    runs = {}
    for label, frame in [("original", features), ("flipped", flipped)]:
        data_path = tmp_path / f"{label}.csv"
        frame.to_csv(data_path, index=False)
        out = tmp_path / f"suite_{label}"
        run_model_suite(
            data_path=data_path,
            output_dir=out,
            models="logistic",
            config_dir=config_dir,
            bootstrap_iterations=0,
            split_manifest=manifest_paths["csv"],
        )
        runs[label] = out

    assert (runs["original"] / SELECTION_FILENAME).read_bytes() == (
        runs["flipped"] / SELECTION_FILENAME
    ).read_bytes()
    # Sanity: the test pass did see the flipped labels.
    original_test = pd.read_csv(runs["original"] / "model_suite_results.csv")
    flipped_test = pd.read_csv(runs["flipped"] / "model_suite_results.csv")
    assert not original_test.loc[original_test["split"] == "test", "auc_roc"].equals(
        flipped_test.loc[flipped_test["split"] == "test", "auc_roc"]
    )

    record = json.loads((runs["original"] / SELECTION_FILENAME).read_text(encoding="utf-8"))
    assert record["selected"] == "logistic"
    assert "test" not in json.dumps(record["candidates"][0]["validation"])
    applied = original_test[
        (original_test["split"] == "test") & (original_test["threshold_policy"] == "balanced_f1")
    ].iloc[0]
    assert applied["threshold"] == pytest.approx(
        record["candidates"][0]["thresholds"]["balanced_f1"]["threshold"]
    )


def test_tabular_search_path_runs_on_raw_features_with_frozen_record(tmp_path):
    features = _suite_features(n_rows=120)
    data_path = tmp_path / "features.csv"
    features.to_csv(data_path, index=False)
    config_dir = tmp_path / "configs"
    _write_model_config(config_dir, search=True)

    result = run_model_suite(
        data_path=data_path,
        output_dir=tmp_path / "suite",
        models="logistic",
        config_dir=config_dir,
        bootstrap_iterations=0,
    )
    status = result["summary"]["statuses"][0]
    assert status["status"] == "completed"
    assert status["search_enabled"] is True
    assert set(status["best_params"]) == {"C"}
    record = json.loads((tmp_path / "suite" / SELECTION_FILENAME).read_text(encoding="utf-8"))
    assert record["candidates"][0]["name"] == "logistic"


# --------------------------------------------------------------------------
# Per-fold selection inside cross-validated tuning
# --------------------------------------------------------------------------


def _tuning_frame(n_rows: int = 120, seed: int = 3):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=n_rows),
            "b": rng.normal(size=n_rows),
            "c": rng.normal(size=n_rows),
            "d": rng.normal(size=n_rows),
            "grp": np.where(rng.random(n_rows) < 0.5, "x", "y"),
        }
    )
    y = (frame["a"] + 0.5 * frame["b"] + rng.normal(scale=0.5, size=n_rows) > 0).astype(int).to_numpy()
    return frame, y


def test_cv_tuning_refits_selector_inside_each_fold(monkeypatch):
    frame, y = _tuning_frame()
    seen_rows: list[int] = []
    original_fit = TrainOnlyFeaturePipeline.fit

    def spy_fit(self, X, y=None):
        seen_rows.append(len(X))
        return original_fit(self, X, y)

    monkeypatch.setattr(TrainOnlyFeaturePipeline, "fit", spy_fit)
    model = LogisticRiskModel(params={}, random_state=0)
    n_iter, cv = 2, 3
    model.fit_randomized_search(
        frame,
        y,
        param_distributions={"C": [0.1, 1.0]},
        n_iter=n_iter,
        cv=cv,
        n_jobs=1,
        feature_pipeline=TrainOnlyFeaturePipeline(selection="logistic", max_features=2, random_state=0),
    )

    n_train = len(frame)
    fold_fits = [rows for rows in seen_rows if rows < n_train]
    final_fits = [rows for rows in seen_rows if rows == n_train]
    # Every candidate is fit once per fold on fewer rows, then once on all of training.
    assert len(fold_fits) == n_iter * cv
    assert len(final_fits) == 1
    assert len(seen_rows) == n_iter * cv + 1
    assert set(model.best_params_) == {"C"}
    assert model.predict_proba(frame).shape == (n_train,)


def test_search_keys_resolve_to_the_model_step_and_unknown_keys_raise():
    _, y = _tuning_frame(n_rows=60)
    # The logistic wrapper's estimator is itself a Pipeline, so `C` lives two levels down.
    estimator = LogisticRiskModel(params={}, random_state=0)._build_estimator(y_train=y)
    pipeline = Pipeline(
        [("features", TrainOnlyFeaturePipeline(selection="none")), ("model", estimator)]
    )
    assert _resolve_model_param_names(pipeline, {"C": [1.0]}) == {"C": "model__model__C"}
    with pytest.raises(ValueError, match="matches 0"):
        _resolve_model_param_names(pipeline, {"not_a_param": [1]})


def test_train_only_feature_pipeline_is_cloneable_for_search():
    pipeline = TrainOnlyFeaturePipeline(selection="logistic", max_features=3, random_state=5)
    cloned = clone(pipeline)
    assert cloned.get_params()["max_features"] == 3
    assert cloned.get_params()["selection"] == "logistic"
    assert cloned is not pipeline
