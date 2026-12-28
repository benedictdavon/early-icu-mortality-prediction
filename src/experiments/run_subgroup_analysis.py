"""Subgroup performance of the two final models by age group, sex and first ICU unit.

Two stages:

``predict`` replays the frozen bedside ensemble and trajectory hybrid on the
validation and test splits, checks that the overall test scores match the
recorded ``test_metrics.json`` files, and writes row-level predictions to a
local (git-ignored) directory. Nothing is refitted.

``report`` reads those predictions and writes aggregate subgroup results only.
The screening threshold is chosen on validation (the score that flags 80% of
validation deaths) and then applied unchanged to the test split. Groups of fewer
than 10 patients are suppressed, as are counts below 10.

    python src/experiments/run_subgroup_analysis.py predict \
        --bedside-dir results/bedside --trajectory-dir results/trajectory \
        --benchmark-dir results/repro_main/corrected_benchmark \
        --output-dir results/subgroups
    python src/experiments/run_subgroup_analysis.py report \
        --predictions-dir results/subgroups --output-dir report
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.selection import file_sha256
from evaluation.subgroups import (
    MIN_PUBLISHED_GROUP_SIZE, demographic_groups, sensitivity_threshold, subgroup_table,
)

MODELS = {"trajectory_hybrid": "Trajectory hybrid", "bedside_ensemble": "Bedside ensemble"}
GROUP_COLUMNS = ["age", "gender_numeric", "first_careunit"]
TARGET_SENSITIVITY = 0.80


def _trajectory_probabilities(out, bedside, frame, split, benchmark):
    """Replay the frozen trajectory selection on one split (mirrors its evaluate step)."""
    import joblib
    from experiments.run_bedside_benchmark import encoded, mean_probabilities
    from experiments.run_trajectory_benchmark import incumbent, series_for

    frozen = json.loads((out / "selection.json").read_text())
    if file_sha256(bedside / "selection.json") != frozen["previous_sha256"]:
        raise ValueError("Bedside selection changed after trajectory selection")
    probs = {"previous": incumbent(bedside, frame, split, benchmark=benchmark if split == "test" else None)}
    for name in frozen["weights"]:
        if name == "previous":
            continue
        path = out / f"{name}.joblib"
        if file_sha256(path) != frozen["artifacts"][name]:
            raise ValueError(f"Changed model: {name}")
        fitted = joblib.load(path)
        x = encoded(frame, fitted["columns"], fitted["categories"])
        if name == "gru":
            seq = series_for(pd.read_parquet(out / "sequence.parquet"), frame)
            probs[name] = fitted["models"][0].predict(x, seq)
        else:
            probs[name] = mean_probabilities(fitted["models"], x)
    combined = sum(w * probs[k] for k, w in frozen["weights"].items())
    return combined, probs["previous"]


def predict(bedside, trajectory, benchmark, output):
    from experiments.run_bedside_benchmark import metrics
    from experiments.run_trajectory_benchmark import inputs

    if file_sha256(trajectory / "inputs.json") != json.loads(
            (trajectory / "selection.json").read_text())["inputs_sha256"]:
        raise ValueError("Trajectory inputs changed after model selection")
    matrix, _ = inputs(trajectory, bedside)
    output.mkdir(parents=True, exist_ok=True)
    recorded = {
        "bedside_ensemble": json.loads((bedside / "test_metrics.json").read_text())["metrics"],
        "trajectory_hybrid": json.loads((trajectory / "test_metrics.json").read_text())["test"],
    }
    provenance = {"bedside_selection_sha256": file_sha256(bedside / "selection.json"),
                  "trajectory_selection_sha256": file_sha256(trajectory / "selection.json")}
    for split in ("validation", "test"):
        frame = matrix.loc[matrix.split == split]
        hybrid, ensemble = _trajectory_probabilities(trajectory, bedside, frame, split, benchmark)
        rows = frame[["mortality", *GROUP_COLUMNS]].copy()
        rows["trajectory_hybrid"] = hybrid
        rows["bedside_ensemble"] = ensemble
        if split == "test":
            for name, expected in recorded.items():
                got = metrics(frame, rows[name].to_numpy())
                for key, value in expected.items():
                    if abs(got[key] - value) > 1e-9:
                        raise ValueError(f"{name} {key} {got[key]} differs from recorded {value}")
                print(name, "matches recorded test metrics", got, flush=True)
        path = output / f"{split}_subgroup_predictions.parquet"
        rows.to_parquet(path)
        provenance[f"{split}_sha256"] = file_sha256(path)
    (output / "subgroup_predictions.json").write_text(json.dumps(provenance, indent=2))


def report(predictions, output, n_boot):
    provenance = json.loads((predictions / "subgroup_predictions.json").read_text())
    frames = {}
    for split in ("validation", "test"):
        path = predictions / f"{split}_subgroup_predictions.parquet"
        if file_sha256(path) != provenance[f"{split}_sha256"]:
            raise ValueError(f"{split} predictions changed")
        frames[split] = pd.read_parquet(path)
    valid, test = frames["validation"], frames["test"]
    groups = demographic_groups(test)
    results = {
        "description": ("Aggregate subgroup results on the test split. Thresholds were set on "
                        f"validation to flag {TARGET_SENSITIVITY:.0%} of deaths. Groups or counts "
                        f"below {MIN_PUBLISHED_GROUP_SIZE} patients are suppressed."),
        "n_test": int(len(test)),
        "n_boot": int(n_boot),
        "target_sensitivity": TARGET_SENSITIVITY,
        "provenance": provenance,
        "models": {},
    }
    for model, label in MODELS.items():
        threshold = sensitivity_threshold(valid.mortality, valid[model], TARGET_SENSITIVITY)
        comparator = "bedside_ensemble" if model == "trajectory_hybrid" else None
        table = subgroup_table(
            test.mortality, test[model], groups, threshold=threshold, n_boot=n_boot,
            comparator=None if comparator is None else test[comparator],
        )
        results["models"][model] = {"label": label, "threshold": threshold, "rows": table}
        print(label, f"threshold={threshold:.4f}", flush=True)
        print(pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))}
                            for r in table]).to_string(index=False), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "subgroup_results.json").write_text(json.dumps(results, indent=2, allow_nan=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    pred = stages.add_parser("predict")
    pred.add_argument("--bedside-dir", type=Path, required=True)
    pred.add_argument("--trajectory-dir", type=Path, required=True)
    pred.add_argument("--benchmark-dir", type=Path, required=True)
    pred.add_argument("--output-dir", type=Path, required=True)
    rep = stages.add_parser("report")
    rep.add_argument("--predictions-dir", type=Path, required=True)
    rep.add_argument("--output-dir", type=Path, required=True)
    rep.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    if args.stage == "predict":
        predict(args.bedside_dir, args.trajectory_dir, args.benchmark_dir, args.output_dir)
    else:
        report(args.predictions_dir, args.output_dir, args.n_boot)


if __name__ == "__main__":
    main()
