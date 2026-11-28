"""Compare time-resolved six-hour inputs with the previously frozen bedside ensemble."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.split_manifest import apply_split_manifest, load_split_manifest
from evaluation.bootstrap import paired_bootstrap_metric_difference
from evaluation.calibration import reporting_calibration
from evaluation.curves import summary_curves
from evaluation.selection import file_sha256, write_selection_record
from experiments.run_bedside_benchmark import (
    encoded, fit_family, frozen_probabilities, load_features, mean_probabilities, metrics,
)
from feature_extraction.bedside_signals import CONTEXT_COLUMNS, KEYS
from feature_extraction.bedside_trajectories import (
    chart_indicators, extract_observations, make_trajectory_features, numeric_observations, sedation_starts,
    structured_entries,
)


def prepare(raw, bedside, out):
    base, original = load_features(bedside)
    processed = raw / "processed"
    manifest, meta = load_split_manifest(processed / "split_manifest.csv")
    cohort = pd.read_csv(processed / "final_cohort.csv", usecols=[*KEYS, "intime"])
    apply_split_manifest(cohort, manifest)
    if meta["manifest_sha256"] != original["manifest_sha256"]:
        raise ValueError("Trajectory and bedside feature cohorts differ")
    events = numeric_observations(extract_observations(raw, cohort))
    events = pd.concat([events, sedation_starts(raw, cohort)], ignore_index=True)
    wide, sequence = make_trajectory_features(events)
    out.mkdir(parents=True, exist_ok=True)
    wide.reindex(base.index).to_parquet(out / "course.parquet")
    sequence.to_parquet(out / "sequence.parquet")
    chart_indicators(structured_entries(raw, cohort), base.index).to_parquet(out / "chart.parquet")
    (out / "inputs.json").write_text(json.dumps({
        "manifest_sha256": meta["manifest_sha256"], "previous_matrix": original["matrix_sha256"],
        "course": file_sha256(out / "course.parquet"), "sequence": file_sha256(out / "sequence.parquet"),
        "chart": file_sha256(out / "chart.parquet"),
    }, indent=2))


def inputs(out, bedside):
    matrix, meta = load_features(bedside)
    info = json.loads((out / "inputs.json").read_text())
    if info["previous_matrix"] != meta["matrix_sha256"] or info["manifest_sha256"] != meta["manifest_sha256"]:
        raise ValueError("Frozen bedside matrix differs from prepared cohort")
    for key in ("course", "sequence", "chart"):
        if info[key] != file_sha256(out / f"{key}.parquet"):
            raise ValueError(f"Prepared {key} features changed")
    extra = pd.read_parquet(out / "course.parquet")
    chart = pd.read_parquet(out / "chart.parquet")
    if not matrix.index.equals(extra.index) or not matrix.index.equals(chart.index) or matrix.subject_id.duplicated().any():
        raise ValueError("Expected aligned first stays, one per patient")
    base = sum(meta["groups"].values(), [])
    timing = [c for c in extra if c.startswith("timing__")]
    new = [c for c in extra if c.startswith("added__") and c.rsplit("__", 1)[1] in
           {"first", "last", "min", "max", "mean", "count"}]
    sets = {"baseline": base, "timing": base + timing, "assessments": base + new, "all": base + list(extra)}
    sets["assessments_chart"] = sets["assessments"] + list(chart)
    return matrix.join([extra, chart]), sets


def design(train, valid, cols):
    cols = [c for c in cols if train[c].nunique(dropna=False) > 1]
    categories = {c: sorted(train[c].dropna().unique()) for c in CONTEXT_COLUMNS}
    return encoded(train, cols, categories), encoded(valid, cols, categories), cols, categories


def cross_validate(out, bedside):
    matrix, sets = inputs(out, bedside)
    train = matrix.loc[matrix.split == "train"]
    rows, pooled = [], {name: np.empty(len(train)) for name in sets}
    for fold, (fit_idx, val_idx) in enumerate(StratifiedKFold(3, shuffle=True, random_state=173).split(train, train.mortality), 1):
        fit, valid = train.iloc[fit_idx], train.iloc[val_idx]
        for name, cols in sets.items():
            x, xv, _, _ = design(fit, valid, cols)
            models = fit_family("lgb", x, fit.mortality, seeds=(1,))
            p = mean_probabilities(models, xv)
            pooled[name][val_idx] = p
            rows.append({"fold": fold, "features": name, **metrics(valid, p)})
    report = {"folds": rows, "pooled": {k: metrics(train, p) for k, p in pooled.items()}}
    (out / "training_cv.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["pooled"], indent=2), flush=True)


def learning_curve(out, bedside):
    matrix, sets = inputs(out, bedside)
    train = matrix.loc[matrix.split == "train"]
    pooled = {n: np.empty(len(train)) for n in ("quarter", "half", "full")}
    sizes = {}
    folds = StratifiedKFold(3, shuffle=True, random_state=173)
    for fold, (fit_idx, val_idx) in enumerate(folds.split(train, train.mortality)):
        for name, fraction in (("full", 1.), ("half", .5), ("quarter", .25)):
            if fraction != 1.:
                fit_idx, _ = train_test_split(fit_idx, train_size=.5, random_state=100 + fold,
                                              stratify=train.iloc[fit_idx].mortality)
            fit, valid = train.iloc[fit_idx], train.iloc[val_idx]
            x, xv, _, _ = design(fit, valid, sets["assessments_chart"])
            models = fit_family("lgb", x, fit.mortality, seeds=(1,))
            pooled[name][val_idx] = mean_probabilities(models, xv)
            sizes[name] = len(fit)
    result = {k: {"training_patients_per_fold": sizes[k], **metrics(train, p)} for k, p in pooled.items()}
    (out / "learning_curve.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def series_for(sequence, frame):
    order = pd.MultiIndex.from_product([frame.index, range(12)], names=["stay_id", "bin"])
    return sequence.reindex(order).to_numpy(dtype="float32").reshape(len(frame), 12, -1)


def incumbent(bedside, frame, split, benchmark=None):
    record = json.loads((bedside / "selection.json").read_text())
    if record["features_sha256"] != file_sha256(bedside / "features.json"):
        raise ValueError("Original ensemble inputs changed")
    weights = record["recipes"][record["selected"]]
    parts = frozen_probabilities(bedside, record, frame, weights, split=split, benchmark=benchmark)
    return sum(w * parts[k] for k, w in weights.items())


def select(out, bedside, device):
    from models.tabular.bedside_resnet import BedsideNeuralEnsemble
    from models.tabular.trajectory_fusion import TrajectoryEnsemble

    matrix, sets = inputs(out, bedside)
    train, valid = matrix.loc[matrix.split == "train"], matrix.loc[matrix.split == "validation"]
    sequence = pd.read_parquet(out / "sequence.parquet")
    st, sv = series_for(sequence, train), series_for(sequence, valid)
    probs = {"previous": incumbent(bedside, valid, "validation")}
    artifacts = {}
    specs = {
        "lgb": ("lgb", "all"), "xgb": ("xgb", "all"), "resnet": ("resnet", "all"),
        "gru": ("gru", "assessments"), "assessment_lgb": ("lgb", "assessments"),
        "chart_lgb": ("lgb", "assessments_chart"), "chart_xgb": ("xgb", "assessments_chart"),
        "chart_resnet": ("resnet", "assessments_chart"),
    }
    for name, (family, feature_set) in specs.items():
        cols = sets[feature_set]
        x, xv, cols, categories = design(train, valid, cols)
        if name == "gru":
            models = [TrajectoryEnsemble.fit(x, st, train.mortality, xv, sv, valid.mortality, device=device)]
            probs[name] = models[0].predict(xv, sv)
        elif family == "resnet":
            models = [BedsideNeuralEnsemble.fit(x, train.mortality, xv, valid.mortality,
                                                seeds=(1, 2, 3), device=device)]
            probs[name] = mean_probabilities(models, xv)
        else:
            models = fit_family(family, x, train.mortality)
            probs[name] = mean_probabilities(models, xv)
        path = out / f"{name}.joblib"
        joblib.dump({"models": models, "columns": cols, "categories": categories}, path)
        artifacts[name] = file_sha256(path)
        print(name, metrics(valid, probs[name]), flush=True)

    recipes = {k: {k: 1.} for k in probs}
    recipes.update({
        "trees": {"lgb": .5, "xgb": .5},
        "summary_ensemble": {"lgb": .3, "xgb": .3, "resnet": .4},
        "sequence_ensemble": {"lgb": .25, "xgb": .25, "resnet": .25, "gru": .25},
        "with_previous": {"previous": .25, "lgb": .20, "xgb": .20, "resnet": .15, "gru": .20},
        "chart_trees": {"chart_lgb": .5, "chart_xgb": .5},
        "chart_ensemble": {"chart_lgb": .35, "chart_xgb": .35, "chart_resnet": .30},
        "chart_with_previous": {"chart_lgb": .25, "chart_xgb": .25, "chart_resnet": .25, "previous": .25},
        "chart_with_trajectory": {"chart_lgb": .25, "chart_xgb": .25, "chart_resnet": .20,
                                  "previous": .15, "gru": .15},
    })
    scores = {k: metrics(valid, sum(w * probs[m] for m, w in weights.items())) for k, weights in recipes.items()}
    # Keep the previous winner as a candidate and require both objectives to hold.
    eligible = [k for k, values in scores.items() if all(values[m] >= v for m, v in scores["previous"].items())]
    selected = max(eligible, key=lambda k: (scores[k]["average_precision"], scores[k]["auc_roc"]))
    write_selection_record(out / "selection.json", {
        "selected": selected, "weights": recipes[selected], "validation": scores,
        "artifacts": artifacts, "inputs_sha256": file_sha256(out / "inputs.json"),
        "previous_sha256": file_sha256(bedside / "selection.json"),
    })
    print(f"Selected {selected}", json.dumps(scores, indent=2), flush=True)


def evaluate(out, bedside, benchmark):
    frozen = json.loads((out / "selection.json").read_text())
    if (file_sha256(out / "inputs.json") != frozen["inputs_sha256"] or
            file_sha256(bedside / "selection.json") != frozen["previous_sha256"]):
        raise ValueError("Experiment inputs changed after model selection")
    matrix, _ = inputs(out, bedside)
    test = matrix.loc[matrix.split == "test"]
    previous = incumbent(bedside, test, "test", benchmark=benchmark)
    probs = {"previous": previous}
    for name in frozen["weights"]:
        if name == "previous":
            continue
        path = out / f"{name}.joblib"
        if file_sha256(path) != frozen["artifacts"][name]:
            raise ValueError(f"Changed model: {name}")
        fitted = joblib.load(path)
        x = encoded(test, fitted["columns"], fitted["categories"])
        if name == "gru":
            seq = series_for(pd.read_parquet(out / "sequence.parquet"), test)
            probs[name] = fitted["models"][0].predict(x, seq)
        else:
            probs[name] = mean_probabilities(fitted["models"], x)
    p = sum(w * probs[k] for k, w in frozen["weights"].items())
    result = {"selected": frozen["selected"], "test": metrics(test, p), "previous": metrics(test, previous),
              "n": len(test), "selection_sha256": file_sha256(out / "selection.json"),
              "calibration": {"selected": reporting_calibration(test.mortality, p),
                              "previous": reporting_calibration(test.mortality, previous)},
              "curves": {"selected": summary_curves(test.mortality, p),
                         "previous": summary_curves(test.mortality, previous)},
              "paired": [paired_bootstrap_metric_difference(
                  test.mortality, p, previous, metric_name=metric, model_a_name=frozen["selected"],
                  model_b_name="previous", seed=42, n_boot=1000,
              ) for metric in ("average_precision", "auc_roc")]}
    (out / "test_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--data-dir", type=Path, required=True)
    cv = subs.add_parser("cv")
    curve = subs.add_parser("learning-curve")
    fit = subs.add_parser("select")
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    score = subs.add_parser("evaluate")
    score.add_argument("--benchmark-dir", type=Path, required=True)
    for p in [prep, cv, curve, fit, score]:
        p.add_argument("--bedside-dir", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.data_dir, args.bedside_dir, args.output_dir)
    elif args.stage == "cv":
        cross_validate(args.output_dir, args.bedside_dir)
    elif args.stage == "learning-curve":
        learning_curve(args.output_dir, args.bedside_dir)
    elif args.stage == "select":
        select(args.output_dir, args.bedside_dir, args.device)
    else:
        evaluate(args.output_dir, args.bedside_dir, args.benchmark_dir)


if __name__ == "__main__":
    main()
