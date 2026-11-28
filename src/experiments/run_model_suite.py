"""Run the tabular model suite with leakage-safe evaluation.

The suite runs in two phases:

1. Fit every model on training rows and choose thresholds from validation rows.
   The candidates are ranked by validation AP (then validation AUROC) and the
   choices are written to `selection.json`. No test label is read in this phase.
2. Apply the frozen thresholds read back from `selection.json` to the test rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.schema import build_feature_matrix
from data.split_manifest import (
    apply_split_manifest,
    load_split_manifest,
    save_test_stay_ids,
    split_provenance,
    warn_if_all_rows_csv,
    warn_without_split_manifest,
)
from data.splitting import make_train_valid_test_split
from evaluation.bootstrap import bootstrap_metric_ci
from evaluation.plots import save_calibration_curve
from evaluation.reporting import (
    apply_frozen_thresholds,
    results_dataframe,
    save_aggregate_report,
    select_validation_thresholds,
)
from evaluation.selection import (
    SELECTION_FILENAME,
    build_selection_record,
    config_sha256,
    rank_candidates,
    read_selection_record,
    write_selection_record,
)
from models.base import OptionalDependencyUnavailable
from models.tabular import get_model_class
from preprocessing.train_only import (
    SELECTION_METHODS,
    TrainOnlyFeaturePipeline,
    fit_feature_preprocessor,
)
from utils.seed import set_global_seed


DEFAULT_MODELS = (
    "logistic",
    "random_forest",
    "extra_trees",
    "xgboost",
    "lightgbm",
    "catboost",
    "ebm",
)


def _parse_model_names(value: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_model_config(config_dir: Path, model_name: str) -> dict:
    """Load optional per-model config."""
    config = _read_yaml(config_dir / f"{model_name}.yaml")
    return config.get("model", config)


def _feature_names(preprocessor: ColumnTransformer) -> list[str]:
    try:
        return [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:
        return []


def _pipeline_feature_names(estimator) -> list[str]:
    """Feature names after a fitted per-fold pipeline (the final refit)."""
    if isinstance(estimator, Pipeline):
        return _feature_names(estimator.named_steps["preprocess"].preprocessor_)
    return []


def prepare_tabular_splits(
    data: pd.DataFrame,
    *,
    target_col: str = "mortality",
    patient_id_col: str = "subject_id",
    valid_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = 42,
    split_manifest: pd.DataFrame | None = None,
    feature_selection: str = "none",
    max_features: int | None = None,
) -> dict:
    """Build train/validation/test arrays using train-only preprocessing.

    With `split_manifest`, splits come from the shared manifest and the split
    sizes and `random_state` are ignored. Datetime-like columns are dropped, and
    optional supervised selection (`feature_selection`) is fit on training rows.

    The raw (pre-selection) frames are returned as `raw_train`, `raw_valid` and
    `raw_test`. Cross-validated tuning uses those so that the selector and the
    preprocessor are refit inside each fold.
    """
    if target_col not in data.columns:
        raise ValueError(f"Dataset must contain `{target_col}`")

    y = data[target_col].astype(int)
    patient_ids = data[patient_id_col] if patient_id_col in data.columns else None
    X_raw, dropped_columns = build_feature_matrix(data, target_col=target_col)

    if split_manifest is not None:
        splits = apply_split_manifest(data, split_manifest)
    else:
        warn_without_split_manifest("model suite")
        splits = make_train_valid_test_split(
            y,
            patient_ids=patient_ids,
            test_size=test_size,
            valid_size=valid_size,
            stratify=True,
            group_by_patient=patient_ids is not None,
            random_state=random_state,
        )

    X_train_raw = X_raw.iloc[splits["train"]]
    X_valid_raw = X_raw.iloc[splits["validation"]]
    X_test_raw = X_raw.iloc[splits["test"]]
    y_train = y.iloc[splits["train"]].to_numpy()
    raw_train, raw_valid, raw_test = X_train_raw, X_valid_raw, X_test_raw

    feature_pipeline = TrainOnlyFeaturePipeline(
        selection=feature_selection,
        max_features=max_features,
        random_state=random_state,
    )
    X_train_raw = feature_pipeline.fit_transform(X_train_raw, y_train)
    X_valid_raw = feature_pipeline.transform(X_valid_raw)
    X_test_raw = feature_pipeline.transform(X_test_raw)

    preprocessor = fit_feature_preprocessor(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_valid = preprocessor.transform(X_valid_raw)
    X_test = preprocessor.transform(X_test_raw)

    return {
        "X_train": X_train,
        "X_valid": X_valid,
        "X_test": X_test,
        "raw_train": raw_train,
        "raw_valid": raw_valid,
        "raw_test": raw_test,
        "y_train": y_train,
        "y_valid": y.iloc[splits["validation"]].to_numpy(),
        "y_test": y.iloc[splits["test"]].to_numpy(),
        "feature_names": _feature_names(preprocessor),
        "dropped_columns": dropped_columns,
        "split_indices": splits,
        "preprocessor": preprocessor,
        "feature_selection": feature_pipeline.summary(),
    }


def _bootstrap_summary(y_true, p_pred, n_boot: int, seed: int) -> dict:
    if n_boot <= 0:
        return {}
    return {
        "auc_roc": bootstrap_metric_ci(
            y_true,
            p_pred,
            roc_auc_score,
            n_boot=n_boot,
            seed=seed,
        ),
        "average_precision": bootstrap_metric_ci(
            y_true,
            p_pred,
            average_precision_score,
            n_boot=n_boot,
            seed=seed + 1,
        ),
        "brier_score": bootstrap_metric_ci(
            y_true,
            p_pred,
            brier_score_loss,
            n_boot=n_boot,
            seed=seed + 2,
        ),
    }


def _validation_summary(y_true, p_pred) -> dict:
    """Validation metrics used for ranking. Computed only from validation rows."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_pred, dtype=float)
    summary = {
        "average_precision": float("nan"),
        "auc_roc": float("nan"),
        "brier_score": float(brier_score_loss(y, p)),
    }
    if np.unique(y).size == 2:
        summary["average_precision"] = float(average_precision_score(y, p))
        summary["auc_roc"] = float(roc_auc_score(y, p))
    return summary


def _comparison_record(report: dict, bootstrap: dict, validation: dict) -> dict:
    df = results_dataframe(report)
    row = df[(df["split"] == "test") & (df["threshold_policy"] == "balanced_f1")]
    if row.empty:
        row = df[df["split"] == "test"].head(1)
    record = row.iloc[0].to_dict()
    record["validation_average_precision"] = validation["average_precision"]
    record["validation_auc_roc"] = validation["auc_roc"]
    record["validation_brier_score"] = validation["brier_score"]
    record["selection_metric"] = "validation_average_precision"
    for metric_name, interval in bootstrap.items():
        record[f"{metric_name}_ci_lower"] = interval["ci_lower"]
        record[f"{metric_name}_ci_upper"] = interval["ci_upper"]
        record[f"{metric_name}_ci_n_success"] = interval["n_success"]
    return record


def run_model_suite(
    *,
    data_path,
    output_dir,
    models=DEFAULT_MODELS,
    config_dir=ROOT / "configs" / "models",
    target_col: str = "mortality",
    patient_id_col: str = "subject_id",
    seed: int = 42,
    valid_size: float = 0.20,
    test_size: float = 0.20,
    max_rows: int | None = None,
    save_models: bool = False,
    bootstrap_iterations: int = 200,
    fail_fast: bool = False,
    split_manifest=None,
    feature_selection: str = "none",
    max_features: int | None = None,
) -> dict:
    """Run all requested models and save aggregate model-suite artifacts.

    `split_manifest` is an optional path written by `save_split_manifest`.
    `feature_selection` ("none", "xgboost" or "logistic") runs supervised selection
    on training rows only, keeping at most `max_features` numeric columns. With
    randomized search enabled for a model, the selector is refit inside each CV fold.
    """
    if feature_selection not in SELECTION_METHODS:
        raise ValueError(f"feature_selection must be one of {SELECTION_METHODS}")
    set_global_seed(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_dir = Path(config_dir)

    if split_manifest is not None and max_rows is not None:
        raise ValueError("--max-rows cannot be combined with --split-manifest")
    manifest_df, manifest_metadata = (
        load_split_manifest(split_manifest) if split_manifest is not None else (None, None)
    )

    data = pd.read_csv(data_path)
    warn_if_all_rows_csv(data.columns, "model suite", data_path)
    if max_rows is not None:
        data = data.head(max_rows).copy()

    prepared = prepare_tabular_splits(
        data,
        target_col=target_col,
        patient_id_col=patient_id_col,
        valid_size=valid_size,
        test_size=test_size,
        random_state=seed,
        split_manifest=manifest_df,
        feature_selection=feature_selection,
        max_features=max_features,
    )
    split_record = split_provenance(
        prepared["split_indices"],
        data[target_col].astype(int).to_numpy(),
        source="split_manifest" if manifest_df is not None else "in_run_random_split",
        random_state=seed,
        manifest_path=split_manifest,
        metadata=manifest_metadata,
    )
    test_stay_record = None
    if manifest_df is not None:
        test_stay_record = save_test_stay_ids(
            data["stay_id"].to_numpy()[prepared["split_indices"]["test"]],
            out / "test_stay_ids.csv",
        )

    statuses: list[dict] = []
    reports = []
    result_frames = []
    fitted: dict[str, dict] = {}
    candidate_rows: list[dict] = []
    candidate_configs: dict[str, dict] = {}

    # Phase 1: fit, choose thresholds on validation, and freeze the choices.
    # No test label is used here.
    for model_name in _parse_model_names(models):
        status = {"model_name": model_name, "status": "started"}
        statuses.append(status)
        try:
            model_config = load_model_config(config_dir, model_name)
            if model_config.get("enabled", True) is False:
                status.update({"status": "skipped", "reason": "disabled in config"})
                continue

            model_cls = get_model_class(model_name)
            if not model_cls.is_available():
                status.update(
                    {
                        "status": "skipped",
                        "reason": "optional dependency is not installed",
                    }
                )
                continue

            model = model_cls(
                params=model_config.get("params", {}),
                random_state=model_config.get("random_state", seed),
            )
            model._set_feature_names(prepared["feature_names"])
            search_config = model_config.get("search", {})
            search_enabled = bool(search_config.get("enabled", False))
            if search_enabled:
                model.fit_randomized_search(
                    prepared["raw_train"],
                    prepared["y_train"],
                    param_distributions=search_config["param_distributions"],
                    n_iter=search_config.get("n_iter", 20),
                    cv=search_config.get("cv", 3),
                    scoring=search_config.get("scoring", "average_precision"),
                    n_jobs=search_config.get("n_jobs", -1),
                    feature_pipeline=TrainOnlyFeaturePipeline(
                        selection=feature_selection,
                        max_features=max_features,
                        random_state=seed,
                    ),
                )
                model._set_feature_names(_pipeline_feature_names(model.estimator))
                x_valid, x_test = prepared["raw_valid"], prepared["raw_test"]
            else:
                model.fit(
                    prepared["X_train"],
                    prepared["y_train"],
                    prepared["X_valid"],
                    prepared["y_valid"],
                )
                x_valid, x_test = prepared["X_valid"], prepared["X_test"]

            p_valid = model.predict_proba(x_valid)
            thresholds = select_validation_thresholds(prepared["y_valid"], p_valid)
            validation = _validation_summary(prepared["y_valid"], p_valid)
            fitted[model_name] = {
                "model": model,
                "model_config": model_config,
                "x_test": x_test,
                "thresholds": thresholds,
                "validation": validation,
                "status": status,
                "search_enabled": search_enabled,
            }
            candidate_configs[model_name] = model_config
            candidate_rows.append(
                {
                    "name": model_name,
                    "validation_average_precision": validation["average_precision"],
                    "validation_auc_roc": validation["auc_roc"],
                }
            )
        except OptionalDependencyUnavailable as exc:
            status.update({"status": "skipped", "reason": str(exc)})
            if fail_fast:
                raise
        except Exception as exc:
            status.update({"status": "failed", "reason": str(exc)})
            if fail_fast:
                raise

    ranking = rank_candidates(
        pd.DataFrame(candidate_rows, columns=["name", "validation_average_precision", "validation_auc_roc"]),
        name_col="name",
    )
    ranked_names = [str(name) for name in ranking["name"]]
    candidates = [
        {
            "name": name,
            "config_sha256": config_sha256(candidate_configs[name]),
            "validation": fitted[name]["validation"],
            "calibration": {"method": "none"},
            "thresholds": fitted[name]["thresholds"],
        }
        for name in ranked_names
    ]
    selection = build_selection_record(
        candidates=candidates,
        selected=ranked_names[0] if ranked_names else None,
        seed=seed,
        manifest_sha256=manifest_metadata["manifest_sha256"] if manifest_metadata else None,
        cohort_version=manifest_metadata["cohort_version"] if manifest_metadata else None,
        feature_selection=feature_selection,
        max_features=max_features,
    )
    selection_path = write_selection_record(out / SELECTION_FILENAME, selection)

    # Phase 2: apply the frozen thresholds read back from selection.json.
    frozen = read_selection_record(selection_path)
    comparison_records = []
    for candidate in frozen["candidates"]:
        model_name = candidate["name"]
        state = fitted[model_name]
        status = state["status"]
        model = state["model"]
        model_out = out / model_name
        try:
            p_valid = model.predict_proba(
                prepared["raw_valid"] if state["search_enabled"] else prepared["X_valid"]
            )
            p_test = model.predict_proba(state["x_test"])
            report = apply_frozen_thresholds(
                model_name,
                prepared["y_valid"],
                p_valid,
                prepared["y_test"],
                p_test,
                candidate["thresholds"],
            )
            save_aggregate_report(report, model_out)
            save_calibration_curve(
                prepared["y_test"],
                p_test,
                model_out / "calibration_curve.png",
                title=f"{model_name} Test Calibration Curve",
            )

            test_bootstrap = _bootstrap_summary(
                prepared["y_test"],
                p_test,
                n_boot=bootstrap_iterations,
                seed=seed,
            )
            comparison_records.append(
                _comparison_record(report, test_bootstrap, state["validation"])
            )
            result_frames.append(results_dataframe(report))
            reports.append(report)

            if save_models:
                model.save(out / "model_artifacts" / f"{model_name}.joblib")

            status.update(
                {
                    "status": "completed",
                    "validation_rows": int(len(prepared["y_valid"])),
                    "test_rows": int(len(prepared["y_test"])),
                    "feature_count": int(prepared["X_train"].shape[1]),
                    "search_enabled": state["search_enabled"],
                    "best_params": getattr(model, "best_params_", None),
                }
            )
        except Exception as exc:
            status.update({"status": "failed", "reason": str(exc)})
            if fail_fast:
                raise

    if result_frames:
        all_results = pd.concat(result_frames, ignore_index=True)
        all_results.to_csv(out / "model_suite_results.csv", index=False)
    else:
        all_results = pd.DataFrame()

    comparison = pd.DataFrame(comparison_records)
    if not comparison.empty:
        comparison = rank_candidates(comparison, name_col="model_name")
    comparison.to_csv(out / "model_comparison_table.csv", index=False)

    run_summary = {
        "data_path": str(data_path),
        "output_dir": str(out),
        "target_col": target_col,
        "patient_id_col": patient_id_col if patient_id_col in data.columns else None,
        "seed": int(seed),
        "n_rows": int(len(data)),
        "feature_count": int(prepared["X_train"].shape[1]),
        "dropped_columns": prepared["dropped_columns"],
        "split": split_record,
        "test_stay_ids": test_stay_record,
        "feature_selection": prepared["feature_selection"],
        "selection_path": str(selection_path),
        "selected_model": frozen["selected"],
        "statuses": statuses,
        "reports": reports,
    }
    with (out / "model_suite_status.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, allow_nan=True)

    return {
        "summary": run_summary,
        "results": all_results,
        "comparison": comparison,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run the tabular model suite")
    parser.add_argument(
        "--data-path",
        default=str(ROOT / "data" / "processed" / "preprocessed_xgboost_features.csv"),
        help="Processed feature CSV containing the mortality target",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "model_suite"),
        help="Directory for aggregate model-suite outputs",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated model names",
    )
    parser.add_argument(
        "--config-dir",
        default=str(ROOT / "configs" / "models"),
        help="Directory containing per-model YAML configs",
    )
    parser.add_argument("--target-col", default="mortality")
    parser.add_argument("--patient-id-col", default="subject_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-size", type=float, default=0.20)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--bootstrap-iterations", type=int, default=200)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--split-manifest",
        default=None,
        help="Split manifest CSV from tools/make_split_manifest.py (recommended)",
    )
    parser.add_argument(
        "--feature-selection",
        choices=list(SELECTION_METHODS),
        default="none",
        help="Supervised feature selection fit on training rows only",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=None,
        help="Numeric feature budget for --feature-selection (required when it is not none)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    result = run_model_suite(
        data_path=args.data_path,
        output_dir=args.output_dir,
        models=args.models,
        config_dir=args.config_dir,
        target_col=args.target_col,
        patient_id_col=args.patient_id_col,
        seed=args.seed,
        valid_size=args.valid_size,
        test_size=args.test_size,
        max_rows=args.max_rows,
        save_models=args.save_models,
        bootstrap_iterations=args.bootstrap_iterations,
        fail_fast=args.fail_fast,
        split_manifest=args.split_manifest,
        feature_selection=args.feature_selection,
        max_features=args.max_features,
    )
    statuses = result["summary"]["statuses"]
    completed = sum(1 for row in statuses if row["status"] == "completed")
    skipped = sum(1 for row in statuses if row["status"] == "skipped")
    failed = sum(1 for row in statuses if row["status"] == "failed")
    print(
        f"Model suite finished: {completed} completed, "
        f"{skipped} skipped, {failed} failed"
    )
    print(f"Outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()
