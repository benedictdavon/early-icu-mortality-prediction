"""Corrected benchmark: static-input identity, seed aggregation, alignment, bootstrap grouping,
report contents, and one end-to-end run on tiny synthetic data.

The unit tests are instant. The end-to-end test trains three MAFNet variants and LightGBM for
three seeds on about 90 synthetic stays with one-epoch, tiny-width configs, and is the only
slow part of this file.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import build_first6h_events  # noqa: E402
from data.split_manifest import build_split_manifest, save_split_manifest  # noqa: E402
from evaluation.benchmark import (  # noqa: E402
    EXPLORATORY_LABEL,
    SEED_VARIANCE_FLAG,
    align_stay_predictions,
    assert_identical_static_inputs,
    compare_variants,
    resampling_groups,
    summarize_across_seeds,
    summarize_model_runs,
    write_benchmark_report,
)
from evaluation.selection import SELECTION_FILENAME  # noqa: E402
from experiments import run_corrected_benchmark as bench  # noqa: E402


PER_STAY_COLUMNS = {"stay_id", "subject_id", "label", "probability"}
MAFNET_MODELS = ("MAFNet-S", "MAFNet-T+S", "MAFNet-Full")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _per_stay(stay_ids, labels, probabilities, subjects=None) -> pd.DataFrame:
    # A stay's subject is a function of the stay, so reordering a frame keeps subjects matched.
    return pd.DataFrame(
        {
            "stay_id": list(stay_ids),
            "subject_id": list(subjects) if subjects is not None else [9000 + s for s in stay_ids],
            "label": list(labels),
            "probability": list(probabilities),
        }
    )


def _metadata() -> dict:
    return {
        "evidence_status": EXPLORATORY_LABEL,
        "cohort_version": "synthetic-test",
        "manifest_sha256": "0" * 64,
        "seeds": [1, 2, 3],
        "min_seeds": 3,
        "split_sizes": {"train": 10, "validation": 4, "test": 60},
        "preprocessing_scope": "train rows only",
        "selection": {"ranking_basis": "validation AP", "ranking": ["a_seed1"]},
        "bootstrap": {"resampling_unit_note": "stay-level resampling"},
    }


def _report_inputs(n_rows: int = 60, seeds=(1, 2, 3), n_boot: int = 20):
    """Two models with noisy per-seed probabilities: their seed spread swamps the difference."""
    rng = np.random.default_rng(3)
    y = np.array([i % 3 == 0 for i in range(n_rows)], dtype=int)
    probs_a = {s: np.clip(rng.random(n_rows), 0.01, 0.99) for s in seeds}
    probs_b = {s: np.clip(probs_a[s] + rng.normal(0, 0.01, n_rows), 0.01, 0.99) for s in seeds}
    comparison = compare_variants(
        y,
        probs_a,
        probs_b,
        metric="average_precision",
        model_a="MAFNet-T+S",
        model_b="MAFNet-S",
        comparison="MAFNet-T+S minus MAFNet-S",
        groups=None,
        n_boot=n_boot,
    )
    runs = []
    for model in ("MAFNet-S", "MAFNet-T+S"):
        for s in seeds:
            p = probs_a[s] if model == "MAFNet-T+S" else probs_b[s]
            runs.append(
                {
                    "model": model,
                    "seed": s,
                    "split": "test",
                    "average_precision": float(np.mean(y)) + 0.01 * s,
                    "auc_roc": 0.6 + 0.01 * s,
                    "brier_score": float(np.mean((p - y) ** 2)),
                    "positive_rate": float(np.mean(y)),
                    "n": n_rows,
                }
            )
    return summarize_model_runs(runs), [comparison]


# ---------------------------------------------------------------------------
# 1. Static inputs are identical across variants
# ---------------------------------------------------------------------------


def test_identical_static_inputs_pass_and_are_reported():
    names = ["age", "gender_numeric", "prior_metastatic_cancer"]
    inputs = {m: {"static_feature_names": names, "static_dim": 3} for m in MAFNET_MODELS}

    result = assert_identical_static_inputs(inputs)

    assert result["identical"] is True
    assert result["static_dim"] == 3
    assert result["static_feature_names"] == names
    assert result["variants"] == list(MAFNET_MODELS)


def test_mismatched_static_feature_names_raise():
    base = ["age", "gender_numeric", "prior_metastatic_cancer"]
    inputs = {
        "MAFNet-S": {"static_feature_names": base, "static_dim": 3},
        "MAFNet-T+S": {"static_feature_names": base, "static_dim": 3},
        "MAFNet-Full": {"static_feature_names": base[:2] + ["lactate_max"], "static_dim": 3},
    }
    with pytest.raises(ValueError, match="static features differ"):
        assert_identical_static_inputs(inputs)


def test_mismatched_static_dimension_raises():
    names = ["age", "gender_numeric"]
    inputs = {
        "MAFNet-S": {"static_feature_names": names, "static_dim": 2},
        "MAFNet-T+S": {"static_feature_names": names, "static_dim": 5},
    }
    with pytest.raises(ValueError, match="static dimension"):
        assert_identical_static_inputs(inputs)


def test_static_check_needs_two_variants():
    with pytest.raises(ValueError, match="at least two variants"):
        assert_identical_static_inputs({"MAFNet-S": {"static_feature_names": ["age"]}})


# ---------------------------------------------------------------------------
# 2. Seed aggregation: mean and range
# ---------------------------------------------------------------------------


def test_seed_summary_gives_mean_min_max_and_range():
    summary = summarize_across_seeds({1: 0.50, 2: 0.70, 3: 0.60})

    assert summary["n_seeds"] == 3
    assert summary["mean"] == pytest.approx(0.60)
    assert summary["min"] == pytest.approx(0.50)
    assert summary["max"] == pytest.approx(0.70)
    assert summary["range"] == pytest.approx(0.20)


def test_seed_summary_ignores_non_finite_seeds():
    summary = summarize_across_seeds({1: 0.5, 2: float("nan"), 3: None})

    assert summary["n_seeds"] == 1
    assert summary["range"] == pytest.approx(0.0)


def test_model_rows_hold_one_mean_and_range_per_metric():
    runs = [
        {"model": m, "seed": s, "split": "test", "average_precision": ap, "auc_roc": 0.7,
         "brier_score": 0.2, "positive_rate": 0.3, "n": 50}
        for m, aps in (("MAFNet-S", (0.4, 0.5, 0.6)), ("LightGBM", (0.6, 0.6, 0.6)))
        for s, ap in zip((1, 2, 3), aps)
    ]

    rows = {r["model"]: r for r in summarize_model_runs(runs)}

    assert rows["MAFNet-S"]["n_seeds"] == 3
    assert rows["MAFNet-S"]["ap_mean"] == pytest.approx(0.5)
    assert rows["MAFNet-S"]["ap_min"] == pytest.approx(0.4)
    assert rows["MAFNet-S"]["ap_max"] == pytest.approx(0.6)
    assert rows["MAFNet-S"]["ap_range"] == pytest.approx(0.2)
    assert rows["LightGBM"]["ap_range"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. Alignment before comparison
# ---------------------------------------------------------------------------


def test_alignment_reorders_to_the_reference_and_keeps_labels():
    a = _per_stay([10, 11, 12], [1, 0, 1], [0.9, 0.2, 0.7])
    b = _per_stay([12, 10, 11], [1, 1, 0], [0.8, 0.5, 0.1])
    b["label"] = b["stay_id"].map({10: 1, 11: 0, 12: 1})

    aligned = align_stay_predictions({"a": a, "b": b})

    assert aligned["b"]["stay_id"].tolist() == [10, 11, 12]
    assert aligned["b"]["probability"].tolist() == [0.5, 0.1, 0.8]


def test_alignment_raises_on_a_missing_stay():
    a = _per_stay([10, 11, 12], [1, 0, 1], [0.9, 0.2, 0.7])
    b = _per_stay([10, 11], [1, 0], [0.8, 0.1])
    with pytest.raises(ValueError, match="stay keys do not match"):
        align_stay_predictions({"a": a, "b": b})


def test_alignment_raises_on_an_extra_stay():
    a = _per_stay([10, 11], [1, 0], [0.9, 0.2])
    b = _per_stay([10, 11, 99], [1, 0, 1], [0.8, 0.1, 0.5])
    with pytest.raises(ValueError, match="stay keys do not match"):
        align_stay_predictions({"a": a, "b": b})


def test_alignment_raises_on_mismatched_labels():
    a = _per_stay([10, 11, 12], [1, 0, 1], [0.9, 0.2, 0.7])
    b = _per_stay([10, 11, 12], [1, 1, 1], [0.8, 0.1, 0.5])
    with pytest.raises(ValueError, match="labels differ"):
        align_stay_predictions({"a": a, "b": b})


def test_alignment_raises_on_duplicate_stay_ids():
    a = _per_stay([10, 10, 12], [1, 0, 1], [0.9, 0.2, 0.7])
    b = _per_stay([10, 11, 12], [1, 0, 1], [0.8, 0.1, 0.5])
    with pytest.raises(ValueError, match="duplicate stay_id"):
        align_stay_predictions({"a": a, "b": b})


# ---------------------------------------------------------------------------
# 4. Grouped versus ungrouped bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_resamples_stays_when_every_subject_has_one_stay():
    assert resampling_groups([1, 2, 3, 4]) is None


def test_bootstrap_resamples_subjects_when_any_subject_repeats():
    groups = resampling_groups([1, 1, 2, 3])
    assert groups is not None
    assert groups.tolist() == [1, 1, 2, 3]


def test_bootstrap_without_subject_ids_is_stay_level():
    assert resampling_groups(None) is None
    assert resampling_groups([None, None]) is None


def test_partly_missing_subject_ids_raise():
    with pytest.raises(ValueError, match="present for every stay"):
        resampling_groups([1, None, 2])


def test_compare_variants_reports_the_resampling_unit_it_used():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 20)
    probs_a = {s: rng.random(40) for s in (1, 2, 3)}
    probs_b = {s: rng.random(40) for s in (1, 2, 3)}
    kwargs = dict(metric="auc_roc", model_a="A", model_b="B", comparison="A minus B", n_boot=10)

    stay_level = compare_variants(y, probs_a, probs_b, groups=None, **kwargs)
    subject_level = compare_variants(y, probs_a, probs_b, groups=np.repeat(np.arange(20), 2), **kwargs)

    assert stay_level["resampling_unit"] == "stay"
    assert subject_level["resampling_unit"] == "subject"


# ---------------------------------------------------------------------------
# 5. Report: no per-stay rows, exploratory label, variance flag
# ---------------------------------------------------------------------------


def test_report_has_no_per_stay_columns_and_is_labelled(tmp_path):
    model_rows, comparisons = _report_inputs()

    paths = write_benchmark_report(
        tmp_path, model_rows=model_rows, comparison_results=comparisons, metadata=_metadata()
    )

    with open(paths["csv"], newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert not PER_STAY_COLUMNS & set(header)

    payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))

    def _keys(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                yield key
                yield from _keys(value)
        elif isinstance(obj, list):
            for value in obj:
                yield from _keys(value)

    assert not PER_STAY_COLUMNS & set(_keys(payload))
    assert payload["evidence_status"] == EXPLORATORY_LABEL

    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "Evidence status: exploratory" in markdown
    assert "exploratory" in markdown.lower()
    assert "Only aggregate numbers are written here" in markdown


def test_report_flags_a_difference_smaller_than_seed_spread(tmp_path):
    _, comparisons = _report_inputs()
    assert comparisons[0]["seed_variance_flag"] == SEED_VARIANCE_FLAG

    paths = write_benchmark_report(
        tmp_path, model_rows=[], comparison_results=comparisons, metadata=_metadata()
    )

    assert "within seed variance" in Path(paths["markdown"]).read_text(encoding="utf-8")
    with open(paths["csv"], newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["seed_variance_flag"] == SEED_VARIANCE_FLAG


# ---------------------------------------------------------------------------
# 6. Entry-point guards
# ---------------------------------------------------------------------------


def test_fewer_than_the_minimum_seeds_are_rejected():
    with pytest.raises(ValueError, match="at least 3 seeds"):
        bench._check_selection_size([1, 2], 3)
    with pytest.raises(ValueError, match="distinct"):
        bench._check_selection_size([1, 1, 2], 3)
    assert bench._check_selection_size([1, 2, 3], 3) == [1, 2, 3]


def test_benchmark_requires_a_split_manifest(tmp_path):
    with pytest.raises(ValueError, match="requires a split manifest"):
        bench.run_corrected_benchmark(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), output_dir=tmp_path, split_manifest=None
        )


def test_variant_configs_only_differ_by_branch_flags_and_seed():
    base = {"model": {"temporal_hidden_dim": 8}, "training": {"pretrain_epochs": 2, "seed": 99}}

    static_only = bench.variant_config(base, "MAFNet-S", 5)
    full = bench.variant_config(base, "MAFNet-Full", 5)

    assert static_only["model"]["use_temporal_branch"] is False
    assert static_only["training"]["pretrain_epochs"] == 0
    assert static_only["training"]["seed"] == 5
    assert full["model"]["use_aggregate_branch"] is True
    assert full["model"]["temporal_hidden_dim"] == 8
    assert "use_temporal_branch" not in full["model"]
    assert base["training"]["seed"] == 99  # the base config is not mutated


# ---------------------------------------------------------------------------
# 7. End to end on tiny synthetic data
# ---------------------------------------------------------------------------


def _synthetic_inputs(tmp_path: Path):
    """About 90 stays across 60 subjects. Subjects with two stays exercise grouped resampling."""
    rows = []
    stay_id = 1000
    for subject in range(60):
        for _ in range(1 + subject % 2):
            rows.append(
                {
                    "stay_id": stay_id,
                    "subject_id": 5000 + subject,
                    "hadm_id": 7000 + stay_id,
                    "mortality": int(stay_id % 3 == 0),
                    "prior_metastatic_cancer": int(subject % 6 == 0),
                    "age": 60.0 + (stay_id % 17),
                    "gender_numeric": float(stay_id % 2),
                    "prev_dx_count_total": subject % 4,
                    "lactate_max": 1.0 + (stay_id % 5) * 0.5,
                    "map_min": 60.0 + (stay_id % 9),
                    "urine_output_total": 100.0 + (stay_id % 7) * 10.0,
                }
            )
            stay_id += 1
    features = pd.DataFrame(rows)
    features["intime"] = "2026-01-01 00:00:00"
    features["window_end"] = "2026-01-01 06:00:00"
    features.loc[features.index % 7 == 0, "lactate_max"] = np.nan

    cohort = pd.DataFrame(
        {
            "stay_id": features["stay_id"],
            "subject_id": features["subject_id"],
            "hadm_id": features["hadm_id"],
            "intime": "2026-01-01 00:00:00",
            "outtime": "2026-01-02 06:00:00",
        }
    )
    events = []
    for idx, stay in enumerate(features["stay_id"].iloc[:-1]):
        for minutes, variable, value in [
            (5, "heart_rate", 70.0 + idx % 6),
            (10, "sbp", 110.0 - idx % 4),
            (60, "lactate", 1.0 + (idx % 5) * 0.5),
        ]:
            event_time = pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=minutes)
            events.append(
                {
                    "stay_id": stay,
                    "charttime": event_time,
                    "storetime": event_time,
                    "event_time": event_time,
                    "variable": variable,
                    "source": "chartevents",
                    "valuenum": value,
                }
            )
    events = pd.DataFrame(events, columns=build_first6h_events.EVENT_COLUMNS)

    manifest, metadata = build_split_manifest(
        features[["stay_id", "subject_id", "mortality"]],
        seed=42,
        cohort_version="synthetic-test",
    )
    manifest_path = tmp_path / "data" / "split_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    save_split_manifest(manifest, metadata, manifest_path)
    return events, cohort, features, manifest_path


FAST_CONFIG = {
    "model": {
        "temporal_hidden_dim": 8,
        "transformer_heads": 2,
        "transformer_ff_dim": 16,
        "static_hidden_dim": 8,
        "aggregate_hidden_dim_1": 8,
        "aggregate_hidden_dim_2": 4,
        "fusion_dim": 8,
        "classifier_hidden_1": 8,
        "classifier_hidden_2": 4,
    },
    "training": {
        "batch_size": 16,
        "pretrain_epochs": 1,
        "max_epochs": 1,
        "early_stopping_patience": 1,
    },
}
FAST_LIGHTGBM = {"n_estimators": 10, "num_leaves": 4, "min_child_samples": 2, "n_jobs": 1}


def test_end_to_end_benchmark_on_tiny_synthetic_data(tmp_path, monkeypatch):
    started = time.perf_counter()
    events, cohort, features, manifest_path = _synthetic_inputs(tmp_path)
    out = tmp_path / "benchmark"

    # The selection record must exist on disk before any test-phase call starts.
    real_mafnet_eval = bench.evaluate_frozen_mafnet_run
    real_lgbm_eval = bench._score_lightgbm_test
    scored_after_selection = []

    def _spy_mafnet(*args, **kwargs):
        scored_after_selection.append((kwargs["run_dir"].name, (out / SELECTION_FILENAME).exists()))
        return real_mafnet_eval(*args, **kwargs)

    def _spy_lgbm(*args, **kwargs):
        scored_after_selection.append((kwargs["run_dir"].name, (out / SELECTION_FILENAME).exists()))
        return real_lgbm_eval(*args, **kwargs)

    monkeypatch.setattr(bench, "evaluate_frozen_mafnet_run", _spy_mafnet)
    monkeypatch.setattr(bench, "_score_lightgbm_test", _spy_lgbm)

    result = bench.run_corrected_benchmark(
        events,
        cohort,
        features,
        output_dir=out,
        split_manifest=manifest_path,
        seeds=(1, 2, 3),
        min_seeds=3,
        config=FAST_CONFIG,
        lightgbm_params=FAST_LIGHTGBM,
        n_boot=20,
    )

    # Selection came first, and every test-phase call saw it.
    assert len(scored_after_selection) == 12
    assert all(seen for _, seen in scored_after_selection)

    # Selection record: validation-only values, all 12 runs frozen, no test columns.
    selection = json.loads((out / SELECTION_FILENAME).read_text(encoding="utf-8"))
    assert len(selection["candidates"]) == 12
    assert selection["selected"] is None
    assert "test" not in json.dumps(selection["candidates"][0]["validation"]).lower()

    # Static inputs: identical across the three MAFNet variants at every seed.
    static_dims = {
        model: result["metadata"]["feature_dimensions"][model]["static_dim"] for model in MAFNET_MODELS
    }
    assert len(set(static_dims.values())) == 1
    assert result["metadata"]["static_inputs"]["identical_across_variants"] is True
    dims = result["metadata"]["feature_dimensions"]
    assert dims["MAFNet-S"]["uses_temporal_branch"] is False
    assert dims["MAFNet-S"]["uses_aggregate_branch"] is False
    assert dims["MAFNet-T+S"]["uses_temporal_branch"] is True
    assert dims["MAFNet-T+S"]["uses_aggregate_branch"] is False
    assert dims["MAFNet-Full"]["uses_aggregate_branch"] is True
    assert dims["MAFNet-Full"]["aggregate_dim"] >= 1

    # Per-stay test outputs exist for every run, all with the same stay keys and labels.
    per_stay_files = sorted((out / "runs").glob("*/test_stay_predictions.csv"))
    assert len(per_stay_files) == 12
    stay_sets = {tuple(pd.read_csv(p)["stay_id"]) for p in per_stay_files}
    assert len(stay_sets) == 1

    # Six paired comparisons (three metrics, two pairs), each over three seeds.
    assert len(result["comparisons"]) == 6
    assert {c["n_seeds"] for c in result["comparisons"]} == {3}
    assert {c["resampling_unit"] for c in result["comparisons"]} == {"subject"}
    for comparison in result["comparisons"]:
        assert comparison["seed_variance_flag"] in {"within seed variance", "beyond seed variance"}

    # Model rows: three seeds per configuration, mean inside [min, max].
    test_rows = [row for row in result["models"] if row["split"] == "test"]
    assert {row["model"] for row in test_rows} == set(MAFNET_MODELS) | {bench.LIGHTGBM}
    for row in test_rows:
        assert row["n_seeds"] == 3
        assert row["ap_min"] <= row["ap_mean"] <= row["ap_max"]

    # Report files exist, and none of them carries per-stay rows.
    report = result["report_paths"]
    for key in ("csv", "json", "markdown"):
        assert Path(report[key]).exists()
    with open(report["csv"], newline="", encoding="utf-8") as handle:
        assert not PER_STAY_COLUMNS & set(next(csv.reader(handle)))
    markdown = Path(report["markdown"]).read_text(encoding="utf-8")
    assert "Evidence status: exploratory" in markdown
    assert "within seed variance" in markdown or "beyond seed variance" in markdown

    elapsed = time.perf_counter() - started
    assert elapsed < 120, f"end-to-end benchmark took {elapsed:.1f}s"
