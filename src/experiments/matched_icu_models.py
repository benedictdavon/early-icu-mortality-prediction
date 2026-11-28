"""Fit and compare the same three chart model families in every condition."""

import numpy as np
import pandas as pd

from frozen_icu_ensemble import align_stays


SEEDS = (1, 2, 3)
FAMILIES = ("lgb", "xgb", "resnet")
METRICS = ("average_precision", "auc_roc")
CONTRASTS = (("B", "A"), ("C", "A"), ("D", "B"), ("D", "A"), ("M", "A"), ("M", "incumbent"))


def reason_features(frame, levels):
    """Keep a distinct missing indicator and learn categories only on fit rows."""
    features = {}
    for name, categories in levels.items():
        reason = frame[name]
        features[f"{name}__missing"] = reason.isna()
        for i, level in enumerate(categories):
            features[f"{name}__level_{i}"] = reason.eq(level).fillna(False)
    return pd.DataFrame(features, index=frame.index).astype("float32")


def encode(frame, columns, context, reasons):
    from experiments.run_bedside_benchmark import encoded

    return encoded(frame.reindex(columns=columns), columns, context).join(reason_features(frame, reasons))


def fit_condition(train, valid, columns, reason_columns, device):
    from experiments.run_bedside_benchmark import fit_family
    from feature_extraction.bedside_signals import CONTEXT_COLUMNS
    from models.tabular.bedside_resnet import BedsideNeuralEnsemble

    columns = [column for column in columns if train[column].nunique(dropna=False) > 1]
    context = {column: sorted(train[column].dropna().unique()) for column in CONTEXT_COLUMNS}
    reasons = {column: sorted(train[column].dropna().unique()) for column in reason_columns}
    x = encode(train, columns, context, reasons)
    xv = encode(valid, columns, context, reasons)
    models = {}
    for family in FAMILIES:
        if family == "resnet":
            models[family] = [BedsideNeuralEnsemble.fit(
                x, train.mortality, xv, valid.mortality, seeds=SEEDS, device=device,
            )]
        else:
            models[family] = fit_family(family, x, train.mortality, seeds=SEEDS)
    return {"columns": columns, "context": context, "reasons": reasons, "models": models}


def score_condition(model, frame, *, previous=None, weights=None):
    from experiments.run_bedside_benchmark import mean_probabilities

    required_orders = [col for col in model["columns"] if col == "verified_order_count" or col.startswith("order__")]
    if any(col not in frame or frame[col].isna().any() for col in required_orders):
        raise ValueError("Missing verified medication-order features")
    x = encode(frame, model["columns"], model["context"], model["reasons"])
    parts = {f: mean_probabilities(model["models"][f], x) for f in FAMILIES}
    if weights is None:
        values = np.mean(list(parts.values()), axis=0)
    else:
        values = weights["previous"] * align_stays(previous, frame.index)
        for family in FAMILIES:
            values = values + weights["chart_" + family] * parts[family]
    return align_stays(pd.Series(values, index=frame.index), frame.index)


def compare(frame, predictions, comparisons):
    from evaluation.bootstrap import paired_bootstrap_metric_difference
    from experiments.run_bedside_benchmark import metrics

    if not frame.subject_id.is_unique or frame.subject_id.isna().any():
        raise ValueError("Patient bootstrap requires one row per patient")
    aligned = {name: align_stays(values, frame.index) for name, values in predictions.items()}
    return {
        "metrics": {name: metrics(frame, values) for name, values in aligned.items()},
        "paired": {
            f"{left}-{right}": [
                paired_bootstrap_metric_difference(frame.mortality, aligned[left], aligned[right],
                                                   metric_name=metric, model_a_name=left, model_b_name=right,
                                                   seed=42, n_boot=1000, confidence=0.95)
                for metric in METRICS
            ]
            for left, right in dict.fromkeys(comparisons) if left in aligned and right in aligned
        },
    }
