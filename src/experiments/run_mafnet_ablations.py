"""Run MAFNet architecture ablations with aggregate-only outputs.

The ablations run in two phases:

1. Train every ablation on training rows, choosing checkpoints and calibrators
   on validation rows. Rank by validation AP (then validation AUROC) and write
   `selection.json`, the frozen record. No test rows are built in this phase.
2. Only with `evaluate_test`, apply each frozen run to the test split. Checkpoint
   and calibrator hashes are checked against the record. Nothing is retrained or
   refit, and the table's test columns are added after the ranking is fixed.
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.split_manifest import load_split_manifest
from evaluation.selection import (
    SELECTION_FILENAME,
    build_selection_record,
    config_sha256,
    file_sha256,
    rank_candidates,
    read_selection_record,
    write_selection_record,
)
from training.train_mafnet import (
    DEFAULT_CONFIG,
    build_mafnet_temporal_bundle,
    evaluate_frozen_mafnet_run,
    load_mafnet_config,
    train_mafnet_from_bundle,
)


MAFNET_ABLATIONS: dict[str, dict] = {
    "MAFNet-T": {
        "model": {"use_static_branch": False, "use_aggregate_branch": False},
    },
    "MAFNet-T+S": {
        "model": {"use_static_branch": True, "use_aggregate_branch": False},
    },
    "MAFNet-T+S+A": {
        "model": {"use_static_branch": True, "use_aggregate_branch": True},
    },
    "NoDecay": {
        "model": {"use_decay": False},
    },
    "NoTransformer": {
        "model": {"use_transformer": False, "transformer_layers": 0},
    },
    "NoAux": {
        "loss": {"lambda_recon": 0.0, "lambda_mask": 0.0},
    },
    "NoGate": {
        "model": {"use_gated_fusion": False},
    },
    "NoPretrain": {
        "training": {"pretrain_epochs": 0},
    },
}


def _deep_merge(base: dict, override: dict | None) -> dict:
    merged = deepcopy(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def mafnet_ablation_config(base_config: dict, ablation_name: str) -> dict:
    """Return a config for one named MAFNet ablation."""
    if ablation_name not in MAFNET_ABLATIONS:
        available = ", ".join(MAFNET_ABLATIONS)
        raise ValueError(f"Unknown MAFNet ablation `{ablation_name}`. Available: {available}")
    cfg = _deep_merge(base_config, MAFNET_ABLATIONS[ablation_name])
    cfg.setdefault("experiment", {})["ablation_name"] = ablation_name
    return cfg


def _metric_record(name: str, result) -> dict:
    """Validation-phase record. Test columns are added only after selection is frozen."""
    return {
        "ablation": name,
        "output_dir": str(result.output_dir),
        "best_checkpoint_path": str(result.best_checkpoint_path),
        "validation_average_precision": result.validation_metrics.get("average_precision"),
        "validation_auc_roc": result.validation_metrics.get("auc_roc"),
        "validation_brier_score": result.validation_metrics.get("brier_score"),
        "validation_probability_source": result.validation_metrics.get("probability_source"),
    }


def _test_record(test_metrics: dict) -> dict:
    return {
        "test_average_precision": test_metrics.get("average_precision"),
        "test_auc_roc": test_metrics.get("auc_roc"),
        "test_brier_score": test_metrics.get("brier_score"),
        "test_probability_source": test_metrics.get("probability_source"),
    }


def _relative(path, root) -> str:
    return Path(path).relative_to(Path(root)).as_posix()


def _candidate_entry(name: str, result, ablation_cfg: dict) -> dict:
    """Frozen per-candidate facts. Only validation-derived values and artifact hashes."""
    if result.calibration_model_path is None:
        calibrator_entry, calibration = None, {"method": "none"}
    else:
        fitted = joblib.load(result.calibration_model_path)
        calibration = fitted.to_metadata()
        calibrator_entry = {
            "path": _relative(result.calibration_model_path, result.output_dir),
            "sha256": file_sha256(result.calibration_model_path),
        }
    run_summary = json.loads(Path(result.summary_path).read_text(encoding="utf-8"))
    return {
        "name": name,
        "config_sha256": config_sha256(ablation_cfg),
        "validation": {
            "average_precision": result.validation_metrics.get("average_precision"),
            "auc_roc": result.validation_metrics.get("auc_roc"),
            "brier_score": result.validation_metrics.get("brier_score"),
        },
        "calibration": calibration,
        "checkpoint": {
            "path": _relative(result.best_checkpoint_path, result.output_dir),
            "sha256": file_sha256(result.best_checkpoint_path),
        },
        "calibrator": calibrator_entry,
        "n_train": int(run_summary["n_train"]),
        "n_validation": int(run_summary["n_validation"]),
    }


def _ranked(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table
    return rank_candidates(table, name_col="ablation")


def run_mafnet_ablations_from_frames(
    events: pd.DataFrame,
    cohort: pd.DataFrame,
    feature_frame: pd.DataFrame,
    *,
    output_dir,
    config: dict | None = None,
    config_path=DEFAULT_CONFIG,
    ablations: list[str] | tuple[str, ...] | None = None,
    device: str = "cpu",
    evaluate_test: bool = False,
    split_manifest=None,
) -> dict:
    """Run selected MAFNet ablations and save aggregate comparison artifacts.

    `split_manifest` is an optional path to a split manifest, shared by every ablation.
    The ranking and `selection.json` depend only on validation metrics.
    """
    base_config = load_mafnet_config(config_path, config)
    selected = list(ablations or MAFNET_ABLATIONS)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    split_record = None
    manifest_metadata = None
    if split_manifest is not None:
        _, manifest_metadata = load_split_manifest(split_manifest)
        split_record = {
            "manifest_path": str(split_manifest),
            "manifest_sha256": manifest_metadata["manifest_sha256"],
            "cohort_version": manifest_metadata["cohort_version"],
            "split_seed": manifest_metadata["seed"],
        }
    seed = int(
        base_config.get("training", {}).get(
            "seed", base_config.get("project", {}).get("random_seed", 42)
        )
    )
    raw_bundle = build_mafnet_temporal_bundle(events, cohort, config=base_config, config_path=config_path)

    # Phase 1: train and choose on validation only.
    records = []
    candidates: dict[str, dict] = {}
    statuses = []
    for name in selected:
        run_out = out / _safe_name(name)
        status = {"ablation": name, "status": "started"}
        try:
            ablation_cfg = mafnet_ablation_config(base_config, name)
            result = train_mafnet_from_bundle(
                raw_bundle,
                feature_frame,
                output_dir=run_out,
                config=ablation_cfg,
                config_path=config_path,
                device=device,
                evaluate_test=False,
                split_manifest=split_manifest,
            )
            records.append(_metric_record(name, result))
            candidates[name] = _candidate_entry(name, result, ablation_cfg)
            status.update({"status": "completed", "output_dir": str(run_out)})
        except Exception as exc:
            status.update({"status": "failed", "reason": str(exc)})
            raise
        finally:
            statuses.append(status)

    table = _ranked(pd.DataFrame(records))
    ranked_names = [str(name) for name in table["ablation"]] if not table.empty else []
    selection = build_selection_record(
        candidates=[candidates[name] for name in ranked_names],
        selected=ranked_names[0] if ranked_names else None,
        seed=seed,
        manifest_sha256=manifest_metadata["manifest_sha256"] if manifest_metadata else None,
        cohort_version=manifest_metadata["cohort_version"] if manifest_metadata else None,
    )
    selection_path = write_selection_record(out / SELECTION_FILENAME, selection)

    # Phase 2: apply the frozen runs to the test split. Nothing above changes.
    if evaluate_test:
        frozen = read_selection_record(selection_path)
        test_by_name: dict[str, dict] = {}
        for candidate in frozen["candidates"]:
            name = candidate["name"]
            test_metrics = evaluate_frozen_mafnet_run(
                raw_bundle,
                feature_frame,
                run_dir=out / _safe_name(name),
                config=mafnet_ablation_config(base_config, name),
                config_path=config_path,
                device=device,
                split_manifest=split_manifest,
                frozen=candidate,
            )
            test_by_name[name] = _test_record(test_metrics)
        for record in records:
            record.update(test_by_name.get(record["ablation"], {}))
        table = _ranked(pd.DataFrame(records))

    table.to_csv(out / "mafnet_ablation_results.csv", index=False)
    summary = {
        "output_dir": str(out),
        "ablations": selected,
        "statuses": statuses,
        "results_path": str(out / "mafnet_ablation_results.csv"),
        "selection_path": str(selection_path),
        "selected": selection["selected"],
        "split": split_record,
    }
    with (out / "mafnet_ablation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=True)
    return {"summary": summary, "results": table}


def _safe_name(value: str) -> str:
    return (
        str(value)
        .replace("+", "_plus_")
        .replace("-", "_")
        .replace(" ", "_")
        .lower()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MAFNet architecture ablations")
    parser.add_argument("--events-path", required=True)
    parser.add_argument("--cohort-path", required=True)
    parser.add_argument("--features-path", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "mafnet_ablations"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ablations", default=",".join(MAFNET_ABLATIONS))
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument(
        "--split-manifest",
        default=None,
        help="Split manifest CSV from tools/make_split_manifest.py (recommended)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = [item.strip() for item in args.ablations.split(",") if item.strip()]
    result = run_mafnet_ablations_from_frames(
        pd.read_csv(args.events_path),
        pd.read_csv(args.cohort_path),
        pd.read_csv(args.features_path),
        output_dir=args.output_dir,
        config_path=args.config,
        ablations=selected,
        device=args.device,
        evaluate_test=args.evaluate_test,
        split_manifest=args.split_manifest,
    )
    print(f"MAFNet ablations complete. Results: {result['summary']['results_path']}")


__all__ = [
    "MAFNET_ABLATIONS",
    "mafnet_ablation_config",
    "run_mafnet_ablations_from_frames",
]


if __name__ == "__main__":
    main()
