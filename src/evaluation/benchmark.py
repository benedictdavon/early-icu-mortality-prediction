"""Aggregate helpers for the corrected benchmark: alignment, seeds, paired comparisons, reports.

Per-stay frames are read, aligned and passed to the paired bootstrap. Only summary
numbers reach the report writers, which take no per-stay rows.

Seed handling. Each neural configuration is trained once per seed and each seed's
checkpoint and calibrator are fit on train and validation rows only. Paired
comparisons are computed two ways:

- per seed: the paired bootstrap on seed s of model A against seed s of model B,
  using the same bootstrap draws for every seed;
- seed-averaged: the paired bootstrap on the mean probability across seeds, for each model.

The headline interval is the seed-averaged one. The seed-to-seed spread is reported
from the per-seed differences, and a difference is flagged when it is smaller than
the spread of either variant.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.bootstrap import paired_bootstrap_metric_difference


ALIGNMENT_COLUMNS = ("stay_id", "label", "probability")
PAIRED_METRICS = ("average_precision", "auc_roc", "brier_score")
SEED_VARIANCE_FLAG = "within seed variance"
BEYOND_SEED_VARIANCE = "beyond seed variance"
SEED_VARIANCE_RULE = (
    "A paired difference is flagged 'within seed variance' when its absolute value is "
    "smaller than the seed-to-seed range (max - min across seeds) of either variant. "
    "The difference used is the mean of the per-seed differences."
)
EXPLORATORY_LABEL = "exploratory"
EXPLORATORY_NOTE = (
    "Every patient in this cohort has already been seen in a test partition whose scores "
    "were inspected during development. No independent holdout exists, so these results "
    "are exploratory and do not confirm a prior finding."
)


def align_stay_predictions(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Check that every frame covers the same stays with the same labels, then reorder them.

    Each frame needs `stay_id`, `label` and `probability`, with one row per stay. The first
    frame defines the stay order. Raises when a stay is missing or extra, when a stay id
    repeats, or when labels (or subject ids, if present) differ on a matched stay. Returns
    the frames in the reference order, with a clean index.
    """
    if not frames:
        raise ValueError("no prediction frames to align")
    names = list(frames)
    reference_name = names[0]
    reference = _keyed(frames[reference_name], reference_name)
    aligned = {reference_name: reference.reset_index(drop=True)}
    reference_ids = reference.index
    for name in names[1:]:
        other = _keyed(frames[name], name)
        missing = reference_ids.difference(other.index)
        extra = other.index.difference(reference_ids)
        if len(missing) or len(extra):
            raise ValueError(
                f"{name}: stay keys do not match {reference_name} "
                f"({len(missing)} missing, {len(extra)} extra)"
            )
        matched = other.loc[reference_ids]
        if not np.array_equal(
            matched["label"].to_numpy().astype(int),
            reference["label"].to_numpy().astype(int),
        ):
            raise ValueError(f"{name}: labels differ from {reference_name} on matched stays")
        if "subject_id" in reference.columns and "subject_id" in matched.columns:
            same_subject = (
                matched["subject_id"].fillna(-1).to_numpy()
                == reference["subject_id"].fillna(-1).to_numpy()
            )
            if not same_subject.all():
                raise ValueError(f"{name}: subject ids differ from {reference_name} on matched stays")
        aligned[name] = matched.reset_index(drop=True)
    return aligned


def _keyed(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = [col for col in ALIGNMENT_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{name}: predictions are missing columns {missing}")
    if frame["stay_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate stay_id rows")
    return frame.set_index("stay_id", drop=False)


def resampling_groups(subject_ids) -> np.ndarray | None:
    """Subject ids for grouped resampling when any subject has several stays, else None.

    Stay-level resampling is used when every subject has one stay, or when no subject ids
    are available. Missing subject ids on some stays raise, because they would silently
    change the resampling unit.
    """
    if subject_ids is None:
        return None
    values = pd.Series(np.asarray(subject_ids))
    if values.isna().all():
        return None
    if values.isna().any():
        raise ValueError("subject_id must be present for every stay or for none")
    if (values.value_counts() > 1).any():
        return values.to_numpy()
    return None


def assert_identical_static_inputs(static_inputs: dict[str, dict]) -> dict:
    """Raise unless every variant reports the same static feature names and dimension.

    `static_inputs` maps variant name -> {"static_feature_names": [...], "static_dim": int}.
    The static-only, temporal + static and full variants must consume identical static
    columns, so a comparison between them isolates the temporal and aggregate inputs.
    """
    if len(static_inputs) < 2:
        raise ValueError("static input check needs at least two variants")
    names = {variant: [str(n) for n in info["static_feature_names"]] for variant, info in static_inputs.items()}
    reference_variant = next(iter(names))
    reference = names[reference_variant]
    for variant, got in names.items():
        if got != reference:
            missing = sorted(set(reference) - set(got))
            extra = sorted(set(got) - set(reference))
            raise ValueError(
                f"static features differ between {reference_variant} and {variant}: "
                f"missing {missing[:5]}, extra {extra[:5]}, "
                f"order_equal={sorted(got) == sorted(reference)}"
            )
        dim = static_inputs[variant].get("static_dim", len(got))
        if int(dim) != len(reference):
            raise ValueError(
                f"static dimension for {variant} is {dim}; expected {len(reference)}"
            )
    return {
        "variants": list(names),
        "static_dim": len(reference),
        "static_feature_names": list(reference),
        "identical": True,
    }


def summarize_across_seeds(values_by_seed: dict) -> dict:
    """Mean, min, max and range of finite values across seeds."""
    finite = [float(v) for v in values_by_seed.values() if v is not None and math.isfinite(float(v))]
    if not finite:
        return {"n_seeds": 0, "mean": math.nan, "min": math.nan, "max": math.nan, "range": math.nan}
    return {
        "n_seeds": len(finite),
        "mean": float(np.mean(finite)),
        "min": float(min(finite)),
        "max": float(max(finite)),
        "range": float(max(finite) - min(finite)),
    }


def seed_variance_flag(difference: float, range_a: float, range_b: float) -> str:
    """Flag a paired difference that the seed-to-seed spread of either variant can explain."""
    if not all(math.isfinite(float(v)) for v in (difference, range_a, range_b)):
        return "not assessable"
    if abs(float(difference)) < max(float(range_a), float(range_b)):
        return SEED_VARIANCE_FLAG
    return BEYOND_SEED_VARIANCE


def compare_variants(
    y_true,
    probabilities_a: dict,
    probabilities_b: dict,
    *,
    metric: str,
    model_a: str,
    model_b: str,
    comparison: str,
    groups=None,
    n_boot: int = 1000,
    bootstrap_seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """Paired comparison of two variants over seeds. Both dicts map seed -> probabilities.

    Every seed of A is paired with the same seed of B. Per-seed and seed-averaged
    intervals use the same bootstrap seed, so the draws match across rows.
    """
    seeds = sorted(probabilities_a)
    if sorted(probabilities_b) != seeds:
        raise ValueError("both variants must have predictions for the same seeds")
    y = np.asarray(y_true).astype(int)
    for seed in seeds:
        if len(probabilities_a[seed]) != len(y) or len(probabilities_b[seed]) != len(y):
            raise ValueError("probabilities must cover the same rows as the labels")

    common = dict(
        metric_name=metric,
        model_a_name=model_a,
        model_b_name=model_b,
        n_boot=n_boot,
        seed=bootstrap_seed,
        confidence=confidence,
        groups=groups,
    )
    per_seed_results = {
        str(seed): paired_bootstrap_metric_difference(
            y, probabilities_a[seed], probabilities_b[seed], **common
        )
        for seed in seeds
    }
    ensemble_a = np.mean([probabilities_a[seed] for seed in seeds], axis=0)
    ensemble_b = np.mean([probabilities_b[seed] for seed in seeds], axis=0)
    ensemble = paired_bootstrap_metric_difference(y, ensemble_a, ensemble_b, **common)

    per_seed_diffs = {key: res["difference"] for key, res in per_seed_results.items()}
    range_a = summarize_across_seeds({k: r["estimate_a"] for k, r in per_seed_results.items()})["range"]
    range_b = summarize_across_seeds({k: r["estimate_b"] for k, r in per_seed_results.items()})["range"]
    diff_summary = summarize_across_seeds(per_seed_diffs)
    flag = seed_variance_flag(diff_summary["mean"], range_a, range_b)
    return {
        "comparison": comparison,
        "metric": metric,
        "model_a": model_a,
        "model_b": model_b,
        "resampling_unit": ensemble["resampling_unit"],
        "n_rows": int(len(y)),
        "n_seeds": len(seeds),
        "seed_averaged": {
            "difference": ensemble["difference"],
            "ci_lower": ensemble["ci_lower"],
            "ci_upper": ensemble["ci_upper"],
            "estimate_a": ensemble["estimate_a"],
            "estimate_b": ensemble["estimate_b"],
            "n_success": ensemble["n_success"],
        },
        "per_seed": {
            key: {
                "difference": res["difference"],
                "ci_lower": res["ci_lower"],
                "ci_upper": res["ci_upper"],
            }
            for key, res in per_seed_results.items()
        },
        "per_seed_difference": diff_summary,
        "seed_range_a": range_a,
        "seed_range_b": range_b,
        "seed_variance_flag": flag,
    }


def comparison_csv_row(result: dict) -> dict:
    """Flatten one comparison into the summary columns of the aggregate CSV."""
    return {
        "comparison": result["comparison"],
        "metric": result["metric"],
        "model_a": result["model_a"],
        "model_b": result["model_b"],
        "resampling_unit": result["resampling_unit"],
        "n_seeds": result["n_seeds"],
        "seed_averaged_difference": result["seed_averaged"]["difference"],
        "seed_averaged_ci_lower": result["seed_averaged"]["ci_lower"],
        "seed_averaged_ci_upper": result["seed_averaged"]["ci_upper"],
        "per_seed_difference_mean": result["per_seed_difference"]["mean"],
        "per_seed_difference_min": result["per_seed_difference"]["min"],
        "per_seed_difference_max": result["per_seed_difference"]["max"],
        "seed_range_a": result["seed_range_a"],
        "seed_range_b": result["seed_range_b"],
        "seed_variance_flag": result["seed_variance_flag"],
    }


def summarize_model_runs(runs: list[dict]) -> list[dict]:
    """One aggregate row per (model, split): seed mean, min, max and range per metric.

    Each run dict has `model`, `seed`, `split`, the metric fields, `positive_rate` and `n`.
    """
    frame = pd.DataFrame(runs)
    rows = []
    for (model, split), group in frame.groupby(["model", "split"], sort=False):
        row = {"model": model, "split": split, "n_seeds": int(group["seed"].nunique())}
        for field, label in (
            ("average_precision", "ap"),
            ("auc_roc", "auroc"),
            ("brier_score", "brier"),
        ):
            summary = summarize_across_seeds(dict(zip(group["seed"], group[field])))
            row[f"{label}_mean"] = summary["mean"]
            row[f"{label}_min"] = summary["min"]
            row[f"{label}_max"] = summary["max"]
            row[f"{label}_range"] = summary["range"]
        row["positive_rate"] = float(group["positive_rate"].iloc[0])
        row["n_rows"] = int(group["n"].iloc[0])
        rows.append(row)
    return rows


def write_benchmark_report(out_dir, *, model_rows: list[dict], comparison_results: list[dict], metadata: dict) -> dict:
    """Write the aggregate CSV, JSON and markdown report. Contains no per-stay rows."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    comparison_rows = [comparison_csv_row(result) for result in comparison_results]
    csv_rows = [{"section": "model", **row} for row in model_rows] + [
        {"section": "paired", **row} for row in comparison_rows
    ]
    csv_path = out / "benchmark_report.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    payload = {
        **metadata,
        "models": model_rows,
        "paired_comparisons": comparison_results,
    }
    json_path = out / "benchmark_report.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)

    md_path = out / "benchmark_report.md"
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return {"csv": str(csv_path), "json": str(json_path), "markdown": str(md_path)}


def _fmt(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{float(value):.{digits}f}"


def render_markdown(payload: dict) -> str:
    lines = [
        "# Corrected MAFNet benchmark (aggregate report)",
        "",
        f"**Evidence status: {payload['evidence_status']}.** {EXPLORATORY_NOTE}",
        "",
        f"- Cohort version: `{payload['cohort_version']}`",
        f"- Split manifest SHA-256: `{payload['manifest_sha256']}`",
        f"- Seeds: {', '.join(str(s) for s in payload['seeds'])} (minimum {payload['min_seeds']})",
        f"- Split sizes: {payload['split_sizes']}",
        f"- Preprocessing scope: {payload['preprocessing_scope']}",
        f"- Selection: frozen before the test phase; ranking by {payload['selection']['ranking_basis']}; "
        f"ranked {', '.join(payload['selection']['ranking'])}",
        f"- Resampling: {payload['bootstrap']['resampling_unit_note']}",
        "",
        "## Models (test; mean [min, max] across seeds)",
        "",
        "| Model | Seeds | AP (primary) | AUROC | Brier | Prevalence | Test rows |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["models"]:
        if row["split"] != "test":
            continue
        lines.append(
            f"| {row['model']} | {row['n_seeds']} | "
            f"{_fmt(row['ap_mean'])} [{_fmt(row['ap_min'])}, {_fmt(row['ap_max'])}] | "
            f"{_fmt(row['auroc_mean'])} [{_fmt(row['auroc_min'])}, {_fmt(row['auroc_max'])}] | "
            f"{_fmt(row['brier_mean'])} [{_fmt(row['brier_min'])}, {_fmt(row['brier_max'])}] | "
            f"{_fmt(row['positive_rate'])} | {row['n_rows']} |"
        )
    lines += [
        "",
        "## Paired differences (95% paired bootstrap)",
        "",
        "| Comparison | Metric | Seed-averaged difference [CI] | Per-seed mean (min, max) | Seed range (A, B) | Flag |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in payload["paired_comparisons"]:
        sa = result["seed_averaged"]
        ps = result["per_seed_difference"]
        lines.append(
            f"| {result['model_a']} − {result['model_b']} | {result['metric']} | "
            f"{_fmt(sa['difference'])} [{_fmt(sa['ci_lower'])}, {_fmt(sa['ci_upper'])}] | "
            f"{_fmt(ps['mean'])} ({_fmt(ps['min'])}, {_fmt(ps['max'])}) | "
            f"{_fmt(result['seed_range_a'])}, {_fmt(result['seed_range_b'])} | "
            f"{result['seed_variance_flag']} |"
        )
    lines += [
        "",
        f"Seed-variance rule: {SEED_VARIANCE_RULE}",
        "",
        "Only aggregate numbers are written here. Per-stay probabilities stay in the run "
        "directories and are not part of this report.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "ALIGNMENT_COLUMNS",
    "EXPLORATORY_LABEL",
    "EXPLORATORY_NOTE",
    "PAIRED_METRICS",
    "SEED_VARIANCE_FLAG",
    "SEED_VARIANCE_RULE",
    "align_stay_predictions",
    "assert_identical_static_inputs",
    "compare_variants",
    "comparison_csv_row",
    "render_markdown",
    "resampling_groups",
    "seed_variance_flag",
    "summarize_across_seeds",
    "summarize_model_runs",
    "write_benchmark_report",
]
