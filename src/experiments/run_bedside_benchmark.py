"""Prepare six-hour bedside features, select on validation, then score frozen models."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.split_manifest import apply_split_manifest, load_split_manifest
from evaluation.bootstrap import paired_bootstrap_metric_difference
from evaluation.calibration import reporting_calibration
from evaluation.curves import summary_curves
from evaluation.selection import file_sha256, rank_candidates, write_selection_record
from feature_extraction.bedside_signals import (
    CONTEXT_COLUMNS, KEYS, STATIC_COLUMNS, additional_signals, admission_context,
    exam_records, infusion_records, summarize_events,
)
from feature_extraction.expanded_features import LAB_ITEMIDS, VITAL_ITEMIDS
from feature_extraction.observation_eligibility import observation_rule_metadata


SEEDS = (1, 2, 3)
BASELINE = "base_lgb"


def read_base_events(processed, cohort):
    events = pd.read_csv(processed / "first6h_events.csv", parse_dates=["charttime", "storetime", "event_time"])
    intime = events.stay_id.map(cohort.set_index("stay_id").intime)
    is_lab = events.source.eq("lab") & events.variable.isin(LAB_ITEMIDS)
    is_vital = events.source.eq("vital") & events.variable.isin(VITAL_ITEMIDS)
    eligible = (
        (is_lab | is_vital) & (events.charttime >= intime)
        & (events.storetime >= events.charttime)
        & (events.storetime <= intime + pd.Timedelta(hours=6))
        & events.event_time.eq(events.storetime.where(is_lab, events.charttime))
    )
    if not eligible.all():
        raise ValueError("Invalid source, stay, or availability time in corrected event file")
    return summarize_events(events)


def prepare(raw, out):
    processed = raw / "processed"
    if json.loads((processed / "observation_rules.json").read_text()) != observation_rule_metadata():
        raise ValueError("Expected the corrected zero-lookback observation rules")
    manifest, meta = load_split_manifest(processed / "split_manifest.csv")
    cohort = pd.read_csv(processed / "final_cohort.csv", usecols=[*KEYS, "intime"], parse_dates=["intime"])
    apply_split_manifest(cohort, manifest)
    if cohort.subject_id.duplicated().any():
        raise ValueError("This benchmark requires the corrected first-stay-per-patient cohort")
    static = pd.read_csv(processed / "extracted_features.csv",
                         usecols=["stay_id", "mortality", *STATIC_COLUMNS]).set_index("stay_id")
    if not static.index.is_unique or set(static.index) != set(cohort.stay_id):
        raise ValueError("Static feature stays do not match the cohort")
    if not static.mortality.isin([0, 1]).all():
        raise ValueError("Expected binary corrected labels")
    labels = static.pop("mortality")
    admissions = pd.read_csv(raw / "hosp/_admissions.csv", usecols=["subject_id", "hadm_id", "hospital_expire_flag"])
    checked = cohort.merge(admissions, on=["subject_id", "hadm_id"], how="left", validate="many_to_one")
    if not np.array_equal(checked.hospital_expire_flag, checked.stay_id.map(labels)):
        raise ValueError("Labels disagree with index admission mortality")
    base = static.join(read_base_events(processed, cohort))
    bedside = additional_signals(cohort, raw).join(infusion_records(cohort, raw), how="outer")
    exams = exam_records(cohort, raw)
    context = admission_context(cohort, raw)
    matrix = manifest.set_index("stay_id").join([labels, base, context, bedside, exams])
    groups = {"base": list(base), "context": list(context), "bedside": list(bedside), "exam": list(exams)}
    out.mkdir(parents=True, exist_ok=True)
    path = out / "features.parquet"
    matrix.to_parquet(path)
    (out / "features.json").write_text(json.dumps({
        "groups": groups, "manifest_sha256": meta["manifest_sha256"],
        "cohort_version": meta["cohort_version"], "matrix_sha256": file_sha256(path),
    }, indent=2))


def encoded(frame, columns, categories):
    """Use fixed training vocabularies. Unseen and missing levels have all-zero indicators."""
    x = frame[columns].copy()
    for name, levels in categories.items():
        if name in x:
            values = x.pop(name)
            for i, level in enumerate(levels):
                x[f"{name}__{i}"] = values.eq(level).fillna(False)
    return x.astype("float32").replace([np.inf, -np.inf], np.nan)


def fit_family(family, x, y, seeds=SEEDS):
    models = []
    for seed in seeds:
        if family == "lgb":
            model = LGBMClassifier(
                n_estimators=550, learning_rate=0.035, num_leaves=15, min_child_samples=45,
                subsample=0.85, subsample_freq=1, colsample_bytree=0.8, reg_lambda=8,
                verbosity=-1, n_jobs=4, random_state=seed,
            )
        else:
            model = XGBClassifier(
                n_estimators=700, learning_rate=0.035, max_depth=3, min_child_weight=8,
                subsample=0.85, colsample_bytree=0.8, reg_lambda=8, tree_method="hist",
                n_jobs=4, random_state=seed,
            )
        models.append(model.fit(x, y))
    return models


def mean_probabilities(models, x):
    return np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)


def aligned_probabilities(path, frame):
    rows = pd.read_csv(path).set_index("stay_id", verify_integrity=True)
    if set(rows.index) != set(frame.index):
        raise ValueError("Reference stays do not match this split")
    rows = rows.loc[frame.index]
    if not np.array_equal(rows.label, frame.mortality) or not rows.probability.between(0, 1).all():
        raise ValueError("Invalid reference labels or probabilities")
    return rows.probability.to_numpy()


def metrics(frame, prob):
    return {"average_precision": float(average_precision_score(frame.mortality, prob)),
            "auc_roc": float(roc_auc_score(frame.mortality, prob))}


def load_features(out):
    meta = json.loads((out / "features.json").read_text())
    path = out / "features.parquet"
    if file_sha256(path) != meta["matrix_sha256"]:
        raise ValueError("Prepared features changed")
    return pd.read_parquet(path), meta


def select(out, mafnet_validation=None, *, neural=False, device="cpu"):
    matrix, meta = load_features(out)
    train = matrix.loc[matrix.split == "train"]
    valid = matrix.loc[matrix.split == "validation"]
    categories = {c: sorted(train[c].dropna().unique()) for c in CONTEXT_COLUMNS}
    groups = meta["groups"]
    artifacts, probs, recipes = {}, {}, {}
    reference = None
    if mafnet_validation:
        reference = json.loads(mafnet_validation.with_suffix(".json").read_text())
        if (reference["manifest_sha256"] != meta["manifest_sha256"]
                or reference["validation_sha256"] != file_sha256(mafnet_validation)):
            raise ValueError("MAFNet validation provenance mismatch")
        probs["mafnet"] = aligned_probabilities(mafnet_validation, valid)
    for feature_set, block in {
        "base": [], "context": ["context"], "bedside": ["bedside"], "context_bedside": ["context", "bedside"],
        "full": ["context", "bedside", "exam"],
    }.items():
        columns = [c for g in ["base", *block] for c in groups[g] if train[c].nunique(dropna=False) > 1]
        x = encoded(train, columns, categories)
        xv = encoded(valid, columns, categories)
        families = ["lgb"]
        if feature_set == "full":
            families.append("xgb")
            if neural:
                families.append("resnet")
        for family in families:
            name = f"{feature_set}_{family}"
            if family == "resnet":
                from models.tabular.bedside_resnet import BedsideNeuralEnsemble
                models = [BedsideNeuralEnsemble.fit(
                    x, train.mortality, xv, valid.mortality, seeds=SEEDS, device=device,
                )]
            else:
                models = fit_family(family, x, train.mortality)
            probs[name] = mean_probabilities(models, xv)
            path = out / f"{name}.joblib"
            joblib.dump({"models": models, "columns": columns, "categories": categories}, path)
            artifacts[name] = file_sha256(path)
            recipes[name] = {name: 1.0}
            print(name, metrics(valid, probs[name]), flush=True)
    recipes["trees"] = {"full_lgb": 0.5, "full_xgb": 0.5}
    if neural:
        recipes["trees_resnet"] = {"full_lgb": 0.25, "full_xgb": 0.25, "full_resnet": 0.5}
    if reference:
        recipes["mafnet"] = {"mafnet": 1.0}
        recipes["hybrid"] = {"full_lgb": 0.375, "full_xgb": 0.375, "mafnet": 0.25}
        if neural:
            recipes["hybrid_resnet"] = {"full_lgb": 0.25, "full_xgb": 0.25, "full_resnet": 0.35, "mafnet": 0.15}
    rows = []
    for name, weights in recipes.items():
        score = sum(weight * probs[part] for part, weight in weights.items())
        rows.append({"name": name, **{f"validation_{k}": v for k, v in metrics(valid, score).items()}})
    ranking = rank_candidates(pd.DataFrame(rows), name_col="name")
    record = {"selected": ranking.iloc[0]["name"], "candidates": ranking.to_dict("records"),
              "recipes": recipes, "artifacts": artifacts, "reference": reference, "seeds": SEEDS,
              "manifest_sha256": meta["manifest_sha256"], "features_sha256": file_sha256(out / "features.json")}
    write_selection_record(out / "selection.json", record)
    print(ranking.to_string(index=False), flush=True)


def frozen_probabilities(out, frozen, frame, components, *, split, benchmark=None):
    """Replay named components of the recorded bedside selection on aligned stays."""
    parts = {}
    reference = frozen["reference"]
    if split not in {"validation", "test"} or not frame.split.eq(split).all():
        raise ValueError("Frozen predictions require a matching validation or test split")
    if "mafnet" in components:
        if split == "validation":
            path = out / "mafnet_validation.csv"
            if file_sha256(path) != reference["validation_sha256"]:
                raise ValueError("Frozen MAFNet validation probabilities changed")
        else:
            if benchmark is None or file_sha256(benchmark / "selection.json") != reference["benchmark_selection_sha256"]:
                raise ValueError("Supply the same corrected benchmark used for MAFNet validation")
            path = benchmark / "runs" / reference["run"] / "test_stay_predictions.csv"
        parts["mafnet"] = aligned_probabilities(path, frame)
    for part in components:
        if part == "mafnet":
            continue
        path = out / f"{part}.joblib"
        if file_sha256(path) != frozen["artifacts"][part]:
            raise ValueError(f"Frozen artifact changed: {part}")
        fitted = joblib.load(path)
        x = encoded(frame, fitted["columns"], fitted["categories"])
        parts[part] = mean_probabilities(fitted["models"], x)
    return parts


def evaluate(out, benchmark=None):
    frozen = json.loads((out / "selection.json").read_text())
    matrix, meta = load_features(out)
    if (meta["manifest_sha256"] != frozen["manifest_sha256"]
            or file_sha256(out / "features.json") != frozen["features_sha256"]):
        raise ValueError("Frozen model and input provenance differ")
    test = matrix.loc[matrix.split == "test"]
    name = frozen["selected"]
    weights = frozen["recipes"][name]
    reference = frozen["reference"]
    components = set(weights) | {BASELINE}
    if reference:
        components.add("mafnet")
    parts = frozen_probabilities(out, frozen, test, components, split="test", benchmark=benchmark)
    winner = sum(w * parts[part] for part, w in weights.items())
    score = {"selected": name, "selection_sha256": file_sha256(out / "selection.json"),
             "manifest_sha256": meta["manifest_sha256"], "n": len(test),
             "n_positive": int(test.mortality.sum()), "metrics": metrics(test, winner),
             "calibration": reporting_calibration(test.mortality, winner),
             "curves": summary_curves(test.mortality, winner),
             "comparisons": {}}
    for comparator in ([BASELINE, "mafnet"] if reference else [BASELINE]):
        score["comparisons"][comparator] = {
            "metrics": metrics(test, parts[comparator]),
            "calibration": reporting_calibration(test.mortality, parts[comparator]),
            "curves": summary_curves(test.mortality, parts[comparator]),
            "paired_differences": [paired_bootstrap_metric_difference(
                test.mortality, winner, parts[comparator], metric_name=m,
                model_a_name=name, model_b_name=comparator, n_boot=1000, seed=42,
            ) for m in ["average_precision", "auc_roc"]],
        }
    (out / "test_metrics.json").write_text(json.dumps(score, indent=2))
    print(json.dumps(score, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data-dir", type=Path, required=True)
    fit = commands.add_parser("select")
    fit.add_argument("--mafnet-validation", type=Path)
    fit.add_argument("--neural", action="store_true", help="Include the residual bedside MLP")
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    score = commands.add_parser("evaluate")
    score.add_argument("--benchmark-dir", type=Path)
    for command in (prep, fit, score):
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.data_dir, args.output_dir)
    elif args.stage == "select":
        select(args.output_dir, args.mafnet_validation, neural=args.neural, device=args.device)
    else:
        evaluate(args.output_dir, args.benchmark_dir)


if __name__ == "__main__":
    main()
