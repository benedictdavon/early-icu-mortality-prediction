"""Corrected benchmark: LightGBM and three MAFNet variants over several training seeds.

Exploratory. Every patient in this cohort has already been seen in a test partition whose
scores were inspected during development, so these numbers do not confirm a prior finding.

Protocol, in order:

1. Phase 1 (validation only). One shared split manifest is used for every run. For each
   seed, MAFNet-S (static only), MAFNet-T+S and MAFNet-Full are trained on training rows,
   with checkpoints and calibrators chosen on validation rows. LightGBM is fit on training
   rows with validation as its only evaluation set. Each run is ranked by validation AP
   (then validation AUROC) and the ranking, with artifact SHA-256 hashes, is written to
   `selection.json`. The record holds no test values.
2. Phase 2 (test). The record is read back from disk. Each frozen artifact is checked
   against its recorded hash, reloaded without retraining or refitting, and scored on the
   test split. Per-stay test probabilities go to `runs/<run>/test_stay_predictions.csv`
   (gitignored). Every seed of every configuration is scored; the ranking is not used to
   pick a reported run.
3. Aggregate. Per-stay frames are aligned across all runs (one-to-one stay keys, identical
   labels) before any paired comparison. Paired bootstrap intervals are computed for
   MAFNet-T+S minus MAFNet-S and MAFNet-Full minus MAFNet-T+S. Resampling is by subject
   when any subject has more than one stay. The report holds only summary numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.split_manifest import load_split_manifest  # noqa: E402
from evaluation.benchmark import (  # noqa: E402
    EXPLORATORY_LABEL,
    PAIRED_METRICS,
    align_stay_predictions,
    assert_identical_static_inputs,
    compare_variants,
    resampling_groups,
    summarize_model_runs,
    write_benchmark_report,
)
from evaluation.selection import (  # noqa: E402
    SELECTION_FILENAME,
    build_selection_record,
    config_sha256,
    file_sha256,
    rank_candidates,
    read_selection_record,
    write_selection_record,
)
from experiments.run_mafnet_ablations import (  # noqa: E402
    MAFNET_ABLATIONS,
    _candidate_entry,
    _deep_merge,
)
from experiments.run_model_suite import prepare_tabular_splits  # noqa: E402
from models.tabular.lightgbm_model import LightGBMRiskModel  # noqa: E402
from training.train_mafnet import (  # noqa: E402
    DEFAULT_CONFIG,
    STAY_PREDICTIONS_FILENAME,
    build_mafnet_temporal_bundle,
    evaluate_frozen_mafnet_run,
    load_mafnet_config,
    train_mafnet_from_bundle,
)


DEFAULT_SEEDS = (1, 2, 3)
MIN_SEEDS = 3
LIGHTGBM = "LightGBM"
MAFNET_STATIC_ONLY = "MAFNet-S"
MAFNET_TEMPORAL_STATIC = "MAFNet-T+S"
MAFNET_FULL = "MAFNet-Full"

# Static-only MAFNet: the same static encoder, fusion and classifier as the other
# variants, with the temporal encoder, temporal heads and pretraining removed.
MAFNET_VARIANT_OVERRIDES: dict[str, dict] = {
    MAFNET_STATIC_ONLY: {
        "model": {"use_temporal_branch": False, "use_static_branch": True, "use_aggregate_branch": False},
        "training": {"pretrain_epochs": 0},
    },
    MAFNET_TEMPORAL_STATIC: MAFNET_ABLATIONS["MAFNet-T+S"],
    MAFNET_FULL: MAFNET_ABLATIONS["MAFNet-T+S+A"],
}

# (model_a, model_b): the comparisons reported with paired bootstrap intervals.
PAIRED_COMPARISONS = (
    (MAFNET_TEMPORAL_STATIC, MAFNET_STATIC_ONLY),
    (MAFNET_FULL, MAFNET_TEMPORAL_STATIC),
)
BOOTSTRAP_CONFIDENCE = 0.95
PER_STAY_FILENAME = STAY_PREDICTIONS_FILENAME
RUNS_DIRNAME = "runs"
PRIMARY_METRIC_NAME = "average_precision"


def _run_name(model: str, seed: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(model).lower()).strip("_")
    return f"{slug}_seed{int(seed)}"


def variant_config(base_config: dict, model: str, seed: int) -> dict:
    """Resolved config for one MAFNet variant at one seed. The seed controls training only."""
    if model not in MAFNET_VARIANT_OVERRIDES:
        raise ValueError(f"unknown MAFNet variant `{model}`")
    cfg = _deep_merge(base_config, MAFNET_VARIANT_OVERRIDES[model])
    cfg.setdefault("training", {})["seed"] = int(seed)
    cfg.setdefault("experiment", {})["benchmark_variant"] = model
    return cfg


def _lightgbm_config(params: dict, seed: int) -> dict:
    return {"model": LIGHTGBM, "params": dict(params), "random_state": int(seed)}


def _metrics(y_true, probabilities) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    single_class = np.unique(y).size < 2
    return {
        "average_precision": math.nan if single_class else float(average_precision_score(y, p)),
        "auc_roc": math.nan if single_class else float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "positive_rate": float(y.mean()),
        "n": int(len(y)),
    }


def _train_lightgbm(
    feature_frame: pd.DataFrame,
    manifest_df: pd.DataFrame,
    *,
    seed: int,
    run_dir: Path,
    params: dict,
) -> dict:
    prepared = prepare_tabular_splits(feature_frame, split_manifest=manifest_df, random_state=seed)
    model = LightGBMRiskModel(params=params, random_state=seed)
    model.fit(prepared["X_train"], prepared["y_train"], prepared["X_valid"], prepared["y_valid"])
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact = Path(model.save(run_dir / "lightgbm_model.joblib"))
    validation = _metrics(prepared["y_valid"], model.predict_proba(prepared["X_valid"]))
    name = _run_name(LIGHTGBM, seed)
    return {
        "name": name,
        "model": LIGHTGBM,
        "family": "lightgbm",
        "seed": int(seed),
        "config_sha256": config_sha256(_lightgbm_config(params, seed)),
        "validation": {
            "average_precision": validation["average_precision"],
            "auc_roc": validation["auc_roc"],
            "brier_score": validation["brier_score"],
        },
        "calibration": {"method": "none"},
        "calibrator": None,
        "checkpoint": {"path": artifact.name, "sha256": file_sha256(artifact)},
        "n_train": int(len(prepared["y_train"])),
        "n_validation": int(len(prepared["y_valid"])),
        "feature_names_sha256": config_sha256(list(prepared["feature_names"])),
        "static_dim": None,
        "aggregate_dim": None,
    }


def _score_lightgbm_test(
    feature_frame: pd.DataFrame,
    manifest_df: pd.DataFrame,
    candidate: dict,
    *,
    run_dir: Path,
    params: dict,
) -> tuple[pd.DataFrame, dict]:
    seed = int(candidate["seed"])
    if config_sha256(_lightgbm_config(params, seed)) != candidate["config_sha256"]:
        raise ValueError(f"{candidate['name']}: config differs from the frozen selection")
    prepared = prepare_tabular_splits(feature_frame, split_manifest=manifest_df, random_state=seed)
    if (
        len(prepared["y_train"]) != candidate["n_train"]
        or len(prepared["y_valid"]) != candidate["n_validation"]
        or config_sha256(list(prepared["feature_names"])) != candidate["feature_names_sha256"]
    ):
        raise ValueError(f"{candidate['name']}: rebuilt tabular inputs differ from the frozen selection")
    artifact = run_dir / candidate["checkpoint"]["path"]
    if file_sha256(artifact) != candidate["checkpoint"]["sha256"]:
        raise ValueError(f"checkpoint changed since selection: {artifact}")
    model = LightGBMRiskModel.load(artifact)
    probabilities = model.predict_proba(prepared["X_test"])
    test_idx = prepared["split_indices"]["test"]
    frame = _per_stay_frame(
        feature_frame,
        test_idx,
        labels=prepared["y_test"],
        probabilities=probabilities,
        source="raw_sigmoid",
    )
    return frame, _metrics(frame["label"], frame["probability"])


def _per_stay_frame(feature_frame, test_idx, *, labels, probabilities, source: str) -> pd.DataFrame:
    stays = feature_frame.iloc[test_idx]
    subject = stays["subject_id"].to_numpy() if "subject_id" in stays.columns else np.nan
    return pd.DataFrame(
        {
            "stay_id": stays["stay_id"].to_numpy(),
            "subject_id": subject,
            "label": np.asarray(labels).astype(int),
            "probability": np.asarray(probabilities, dtype=float),
            "probability_source": source,
        }
    )


def _rank_and_freeze(candidates: list[dict], *, seeds, manifest_meta: dict, out: Path) -> Path:
    """Write the frozen selection record. Only validation values enter this record."""
    table = pd.DataFrame(
        [
            {
                "name": c["name"],
                "validation_average_precision": c["validation"]["average_precision"],
                "validation_auc_roc": c["validation"]["auc_roc"],
            }
            for c in candidates
        ]
    )
    ranked = rank_candidates(table, name_col="name")
    ranking = [str(name) for name in ranked["name"]]
    by_name = {c["name"]: c for c in candidates}
    record = build_selection_record(
        candidates=[by_name[name] for name in ranking],
        selected=None,
        seed=None,
        manifest_sha256=manifest_meta["manifest_sha256"],
        cohort_version=manifest_meta["cohort_version"],
        seeds=[int(s) for s in seeds],
        ranking=ranking,
        ranking_basis="validation average precision, then validation AUROC",
        selection_use=(
            "The ranking is recorded for transparency. Every seed of every configuration "
            "is scored on test, so no reported run is chosen by validation or test values."
        ),
    )
    return write_selection_record(out / SELECTION_FILENAME, record)


def _check_selection_size(seeds, min_seeds: int) -> list[int]:
    seed_list = [int(s) for s in seeds]
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"seeds must be distinct: {seed_list}")
    if int(min_seeds) < 1:
        raise ValueError("min_seeds must be at least 1")
    if len(seed_list) < int(min_seeds):
        raise ValueError(
            f"the benchmark needs at least {min_seeds} seeds; got {len(seed_list)}"
        )
    return seed_list


def run_corrected_benchmark(
    events: pd.DataFrame,
    cohort: pd.DataFrame,
    feature_frame: pd.DataFrame,
    *,
    output_dir,
    split_manifest,
    seeds=DEFAULT_SEEDS,
    min_seeds: int = MIN_SEEDS,
    config: dict | None = None,
    config_path=DEFAULT_CONFIG,
    device: str = "cpu",
    lightgbm_params: dict | None = None,
    n_boot: int = 1000,
    bootstrap_seed: int = 42,
) -> dict:
    """Run the corrected benchmark and write aggregate artifacts to `output_dir`.

    `split_manifest` is required: every seed of every model must use the same split.
    Returns a dict with the report paths, the per-model summary rows and the paired
    comparisons. The report files contain no per-stay rows.
    """
    if split_manifest is None:
        raise ValueError("the corrected benchmark requires a split manifest shared by every run")
    seed_list = _check_selection_size(seeds, min_seeds)
    manifest_df, manifest_meta = load_split_manifest(split_manifest)
    base_config = load_mafnet_config(config_path, config)
    params = dict(lightgbm_params or {})
    out = Path(output_dir)
    runs_dir = out / RUNS_DIRNAME
    out.mkdir(parents=True, exist_ok=True)

    raw_bundle = build_mafnet_temporal_bundle(events, cohort, config=base_config, config_path=config_path)

    # Phase 1: train and choose on validation rows only. No test rows are scored here.
    candidates: list[dict] = []
    static_check: dict = {}
    for seed in seed_list:
        seed_static = {}
        for model in MAFNET_VARIANT_OVERRIDES:
            name = _run_name(model, seed)
            run_dir = runs_dir / name
            cfg = variant_config(base_config, model, seed)
            result = train_mafnet_from_bundle(
                raw_bundle,
                feature_frame,
                output_dir=run_dir,
                config=cfg,
                config_path=config_path,
                device=device,
                evaluate_test=False,
                split_manifest=split_manifest,
            )
            entry = _candidate_entry(name, result, cfg)
            branch = json.loads(Path(result.summary_path).read_text(encoding="utf-8"))["branch_features"]
            entry.update(
                {
                    "model": model,
                    "family": "mafnet",
                    "seed": int(seed),
                    "static_feature_names": list(branch["static_feature_names"]),
                    "static_dim": int(branch["static_dim"]),
                    "aggregate_dim": int(branch["aggregate_dim"]),
                }
            )
            candidates.append(entry)
            seed_static[model] = {
                "static_feature_names": entry["static_feature_names"],
                "static_dim": entry["static_dim"],
            }
        # The three variants must read identical static columns before any further seed runs.
        static_check[str(seed)] = assert_identical_static_inputs(seed_static)
        candidates.append(
            _train_lightgbm(
                feature_frame,
                manifest_df,
                seed=seed,
                run_dir=runs_dir / _run_name(LIGHTGBM, seed),
                params=params,
            )
        )

    selection_path = _rank_and_freeze(candidates, seeds=seed_list, manifest_meta=manifest_meta, out=out)

    # Phase 2: the frozen record is on disk. Score each frozen artifact on test.
    frozen = read_selection_record(selection_path)
    per_stay: dict[str, pd.DataFrame] = {}
    test_metrics: dict[str, dict] = {}
    for candidate in frozen["candidates"]:
        name = candidate["name"]
        run_dir = runs_dir / name
        if candidate["family"] == "mafnet":
            model = candidate["model"]
            cfg = variant_config(base_config, model, candidate["seed"])
            if config_sha256(cfg) != candidate["config_sha256"]:
                raise ValueError(f"{name}: config differs from the frozen selection")
            metrics = evaluate_frozen_mafnet_run(
                raw_bundle,
                feature_frame,
                run_dir=run_dir,
                config=cfg,
                config_path=config_path,
                device=device,
                split_manifest=split_manifest,
                frozen=candidate,
                save_stay_predictions=True,
            )
            frame = pd.read_csv(run_dir / PER_STAY_FILENAME)
            recomputed = _metrics(frame["label"], frame["probability"])
            if not np.isclose(
                recomputed["average_precision"], metrics["average_precision"], equal_nan=True
            ):
                raise ValueError(f"{name}: per-stay file does not reproduce the test metrics")
        else:
            frame, recomputed = _score_lightgbm_test(
                feature_frame,
                manifest_df,
                candidate,
                run_dir=run_dir,
                params=params,
            )
            frame.to_csv(run_dir / PER_STAY_FILENAME, index=False)
        per_stay[name] = frame
        test_metrics[name] = recomputed

    aligned = align_stay_predictions(per_stay)
    reference = next(iter(aligned.values()))
    labels = reference["label"].to_numpy().astype(int)
    subject_ids = reference["subject_id"].to_numpy() if "subject_id" in reference.columns else None
    groups = resampling_groups(subject_ids)
    resampling_unit = "stay" if groups is None else "subject"

    runs = []
    for candidate in frozen["candidates"]:
        if candidate["family"] != "mafnet":
            continue
        runs.append(_run_row(candidate, test_metrics[candidate["name"]], labels))
    for candidate in frozen["candidates"]:
        if candidate["family"] == "lightgbm":
            runs.append(_run_row(candidate, test_metrics[candidate["name"]], labels))
    model_rows = summarize_model_runs(runs)

    comparisons = []
    for metric in PAIRED_METRICS:
        for model_a, model_b in PAIRED_COMPARISONS:
            probs_a = {
                int(s): aligned[_run_name(model_a, s)]["probability"].to_numpy() for s in seed_list
            }
            probs_b = {
                int(s): aligned[_run_name(model_b, s)]["probability"].to_numpy() for s in seed_list
            }
            comparisons.append(
                compare_variants(
                    labels,
                    probs_a,
                    probs_b,
                    metric=metric,
                    model_a=model_a,
                    model_b=model_b,
                    comparison=f"{model_a} minus {model_b}",
                    groups=groups,
                    n_boot=n_boot,
                    bootstrap_seed=bootstrap_seed,
                    confidence=BOOTSTRAP_CONFIDENCE,
                )
            )

    ranking = frozen["ranking"]
    # Resolved dimensions come from the branch preprocessor. The flags say which inputs the
    # model reads: the static-only and temporal + static models ignore the aggregate columns.
    feature_dims = {}
    for model in MAFNET_VARIANT_OVERRIDES:
        model_flags = variant_config(base_config, model, seed_list[0])["model"]
        feature_dims[model] = {
            "static_dim": int(next(c["static_dim"] for c in candidates if c["model"] == model)),
            "aggregate_dim": int(next(c["aggregate_dim"] for c in candidates if c["model"] == model)),
            "uses_temporal_branch": bool(model_flags.get("use_temporal_branch", True)),
            "uses_aggregate_branch": bool(model_flags.get("use_aggregate_branch", True)),
        }
    first_mafnet = next(c for c in candidates if c["family"] == "mafnet")
    metadata = {
        "evidence_status": EXPLORATORY_LABEL,
        "cohort_version": manifest_meta["cohort_version"],
        "manifest_sha256": manifest_meta["manifest_sha256"],
        "seeds": seed_list,
        "min_seeds": int(min_seeds),
        "split_sizes": {
            "train": first_mafnet["n_train"],
            "validation": first_mafnet["n_validation"],
            "test": int(len(labels)),
        },
        "preprocessing_scope": (
            "imputers, scalers, encoders and feature selection fit on training rows only; "
            "checkpoints and calibrators chosen on validation rows only"
        ),
        "feature_dimensions": feature_dims,
        "static_inputs": {
            "identical_across_variants": True,
            "static_dim": feature_dims[MAFNET_STATIC_ONLY]["static_dim"],
            "per_seed": static_check,
        },
        "selection": {
            "selection_split": "validation",
            "ranking_basis": frozen["ranking_basis"],
            "ranking": ranking,
            "record_path": str(selection_path),
        },
        "bootstrap": {
            "n_boot": int(n_boot),
            "seed": int(bootstrap_seed),
            "confidence": BOOTSTRAP_CONFIDENCE,
            "resampling_unit": resampling_unit,
            "resampling_unit_note": (
                "patient-grouped (subject) resampling, because at least one subject has more than one stay"
                if groups is not None
                else "stay-level resampling, because every subject has one stay"
            ),
        },
        "primary_metric": PRIMARY_METRIC_NAME,
    }
    report_paths = write_benchmark_report(
        out,
        model_rows=model_rows,
        comparison_results=comparisons,
        metadata=metadata,
    )
    return {
        "output_dir": str(out),
        "selection_path": str(selection_path),
        "report_paths": report_paths,
        "models": model_rows,
        "comparisons": comparisons,
        "metadata": metadata,
    }


def _run_row(candidate: dict, metrics: dict, labels) -> dict:
    return {
        "model": candidate["model"],
        "seed": int(candidate["seed"]),
        "split": "test",
        "average_precision": metrics["average_precision"],
        "auc_roc": metrics["auc_roc"],
        "brier_score": metrics["brier_score"],
        "positive_rate": metrics["positive_rate"],
        "n": int(len(labels)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the corrected benchmark (exploratory): LightGBM and MAFNet-S/T+S/Full over seeds"
    )
    parser.add_argument("--events-path", required=True, help="Long-form first-window event CSV")
    parser.add_argument("--cohort-path", required=True, help="Cohort CSV with stay_id and subject_id")
    parser.add_argument("--features-path", required=True, help="Extracted feature CSV, one row per stay")
    parser.add_argument(
        "--split-manifest",
        required=True,
        help="Split manifest CSV (with its .json sidecar) from tools/make_split_manifest.py",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "corrected_benchmark"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--min-seeds", type=int, default=MIN_SEEDS)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    result = run_corrected_benchmark(
        pd.read_csv(args.events_path),
        pd.read_csv(args.cohort_path),
        pd.read_csv(args.features_path),
        output_dir=args.output_dir,
        split_manifest=args.split_manifest,
        seeds=seeds,
        min_seeds=args.min_seeds,
        config_path=args.config,
        device=args.device,
        n_boot=args.n_boot,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(f"Corrected benchmark (exploratory) complete. Report: {result['report_paths']['markdown']}")


__all__ = [
    "MAFNET_VARIANT_OVERRIDES",
    "PAIRED_COMPARISONS",
    "run_corrected_benchmark",
    "variant_config",
]


if __name__ == "__main__":
    main()
