"""Aggregate curves and README figures, on synthetic predictions only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from evaluation.calibration import reporting_calibration  # noqa: E402
from evaluation.curves import summary_curves  # noqa: E402


def _synthetic(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.beta(1.2, 5, size=n)
    y = rng.binomial(1, p)
    return y, p


def test_summary_curves_are_on_a_fixed_grid():
    y, p = _synthetic()
    curves = summary_curves(y, p, n_points=101)
    assert len(curves["roc"]["fpr"]) == len(curves["roc"]["tpr"]) == 101
    assert len(curves["precision_recall"]["recall"]) == 101
    tpr = curves["roc"]["tpr"]
    assert tpr == sorted(tpr) and tpr[-1] == 1.0
    precision = curves["precision_recall"]["precision"]
    assert precision == sorted(precision, reverse=True)
    assert 0.5 < curves["auc_roc"] < 1.0
    assert curves["n"] == len(y)


def test_summary_curves_need_both_classes():
    with pytest.raises(ValueError):
        summary_curves(np.zeros(20), np.linspace(0, 1, 20))


def _metrics_files(tmp_path):
    entries = {}
    for name, seed in [("hybrid", 1), ("bedside", 2), ("base", 3), ("mafnet", 4)]:
        y, p = _synthetic(seed=seed)
        entries[name] = {"curves": summary_curves(y, p), "calibration": reporting_calibration(y, p)}
    bedside = {
        "selected": "hybrid_resnet",
        **entries["bedside"],
        "comparisons": {"base_lgb": entries["base"], "mafnet": entries["mafnet"]},
    }
    trajectory = {
        "curves": {"selected": entries["hybrid"]["curves"], "previous": entries["bedside"]["curves"]},
        "calibration": {"selected": entries["hybrid"]["calibration"],
                        "previous": entries["bedside"]["calibration"]},
    }
    flow = {"prediction_hours": 6, "patients_in_extract": 500, "patients_with_icu_stays": 400,
            "first_icu_stays": 300, "excluded_repeat_icu_stays": 100, "excluded_no_records": 10,
            "excluded_left_icu_before_prediction": 20, "excluded_died_before_prediction": 15,
            "final_cohort": 255}
    meta = {"splits": {"train": {"n_rows": 153}, "validation": {"n_rows": 51}, "test": {"n_rows": 51}}}
    paths = {}
    for name, payload in [("bedside", bedside), ("trajectory", trajectory), ("flow", flow), ("meta", meta)]:
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(payload), encoding="utf-8")
    return paths


def test_make_figures_writes_light_and_dark_images(tmp_path):
    import make_figures

    paths = _metrics_files(tmp_path)
    out = tmp_path / "figures"
    make_figures.main([
        "--bedside-metrics", str(paths["bedside"]),
        "--trajectory-metrics", str(paths["trajectory"]),
        "--cohort-flow", str(paths["flow"]),
        "--split-manifest-meta", str(paths["meta"]),
        "--output-dir", str(out),
    ])
    for name in ("roc_pr", "calibration", "cohort_flow"):
        for mode in ("light", "dark"):
            image = out / f"{name}_{mode}.png"
            assert image.exists() and image.stat().st_size > 10_000
    data = json.loads((out / "figure_data.json").read_text(encoding="utf-8"))
    assert set(data["series"]) == {"trajectory_hybrid", "bedside_ensemble", "lightgbm_baseline", "mafnet"}
    assert data["split_counts"] == {"train": 153, "validation": 51, "test": 51}


def test_make_figures_rejects_metrics_without_curves(tmp_path):
    import make_figures

    paths = _metrics_files(tmp_path)
    stale = json.loads(paths["bedside"].read_text(encoding="utf-8"))
    del stale["curves"]
    paths["bedside"].write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="rerun the evaluate step"):
        make_figures.load_series(paths["bedside"], paths["trajectory"])


def test_small_exclusions_are_merged_so_they_cannot_be_recovered():
    import make_figures

    flow = {"prediction_hours": 6, "patients_with_icu_stays": 900, "first_icu_stays": 900,
            "excluded_repeat_icu_stays": 100, "final_cohort": 797, "excluded_no_records": 4,
            "excluded_left_icu_before_prediction": 60, "excluded_died_before_prediction": 39}
    shown = make_figures.publishable_flow(flow)
    assert [g["count"] for g in shown["exclusions"]] == [64, 39]
    assert not any(key in shown for key in make_figures.EXCLUSIONS)
    text = make_figures.flow_steps(shown, None)[2][1]
    assert text == ("64 excluded: no charted records\n  or left the ICU before hour 6\n"
                    "39 excluded: died before hour 6")
    last_small = make_figures.pool_small_exclusions({**flow, "excluded_no_records": 40,
                                                     "excluded_died_before_prediction": 3})
    assert [g["count"] for g in last_small] == [40, 63]


def test_flow_counts_below_ten_are_suppressed():
    import make_figures

    flow = {"prediction_hours": 6, "excluded_no_records": 3, "excluded_died_before_prediction": 42,
            "excluded_left_icu_before_prediction": 0}
    shown = make_figures.suppress_small_counts(flow)
    assert shown == {"prediction_hours": 6, "excluded_no_records": "<10",
                     "excluded_died_before_prediction": 42, "excluded_left_icu_before_prediction": 0}
    assert make_figures._count(shown["excluded_no_records"]) == "fewer than 10"


def _implied_cells(entry):
    """Every count, and every difference between neighbours, that a reader can work out."""
    curves = entry["curves"]
    deaths = round(curves["n"] * curves["prevalence"])
    survivors = curves["n"] - deaths
    cells = []
    for row in entry["calibration"]["reliability_curve"]:
        died = row["n"] * row["observed_event_rate"]
        cells += [died, row["n"] - died]
    roc, pr = curves["roc"], curves["precision_recall"]
    caught = [r * deaths for r in pr["recall"]]
    tracks = [
        ([t * deaths for t in roc["tpr"]], deaths),
        ([f * survivors for f in roc["fpr"]], survivors),
        (caught, deaths),
        ([c * (1 - p) / p for c, p in zip(caught, pr["precision"])], survivors),
    ]
    for track, total in tracks:
        cells += track + [total - value for value in track] + list(np.diff(track))
    return np.array(cells)


@pytest.mark.parametrize("seed", range(6))
def test_published_series_imply_no_small_cells(seed):
    import make_figures

    rng = np.random.default_rng(seed)
    p = rng.beta(0.6, 6, size=2000)
    y = rng.binomial(1, p)
    raw = {"model": {"curves": summary_curves(y, p), "calibration": reporting_calibration(y, p)}}
    small = lambda cells: ((cells >= 0.5) & (cells < 9.5)).sum()  # noqa: E731
    assert small(_implied_cells(raw["model"])) > 0

    shown = make_figures.publishable_series(raw)
    assert small(_implied_cells(shown["model"])) == 0
    bins = shown["model"]["calibration"]["reliability_curve"]
    assert sum(row["n"] for row in bins) == 2000 and len(bins) >= 2
    assert sum(row["n"] * row["observed_event_rate"] for row in bins) == pytest.approx(y.sum())
    assert len(shown["model"]["curves"]["roc"]["fpr"]) > 5
    assert len(shown["model"]["curves"]["precision_recall"]["recall"]) > 3
    for key in ("n", "prevalence", "auc_roc", "average_precision"):
        assert shown["model"]["curves"][key] == raw["model"]["curves"][key]


def test_committed_figure_data_implies_no_small_cells():
    data = json.loads((ROOT / "figures/figure_data.json").read_text(encoding="utf-8"))
    for name, entry in data["series"].items():
        cells = _implied_cells(entry)
        assert not ((cells >= 0.5) & (cells < 9.5)).any(), name


def test_redrawing_from_published_numbers_changes_nothing(tmp_path):
    import make_figures

    source = ROOT / "figures/figure_data.json"
    make_figures.main(["--figure-data", str(source), "--output-dir", str(tmp_path)])
    assert json.loads((tmp_path / "figure_data.json").read_text(encoding="utf-8")) == json.loads(
        source.read_text(encoding="utf-8"))
