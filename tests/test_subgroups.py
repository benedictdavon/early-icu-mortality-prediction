from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.robustness import summarize_seed_stability
from evaluation.subgroups import derive_subgroup_columns, evaluate_subgroups


def _feature_frame() -> pd.DataFrame:
    n = 16
    return pd.DataFrame(
        {
            "age": [42, 55, 70, 84] * 4,
            "sex": ["F", "M"] * 8,
            "major_diagnosis_group": ["cardiac", "respiratory", "sepsis", "cardiac"] * 4,
            "lactate_max_0_6h": [np.nan, 1.2, 2.0, np.nan] * 4,
            "panel_missing_count_0_6h": np.arange(n),
            "total_lab_count": np.tile([1, 2, 4, 8], 4),
            "total_vital_count": np.tile([3, 4, 6, 7], 4),
            "icu_unit_type": ["MICU", "SICU"] * 8,
            "ventilation_status": [0, 1, 0, 1] * 4,
        }
    )


def test_derive_subgroup_columns_covers_supported_groups():
    groups = derive_subgroup_columns(_feature_frame())

    assert set(groups["age_group"].dropna()) == {"<50", "50-64", "65-79", "80+"}
    assert "sex" in groups
    assert "major_diagnosis_group" in groups
    assert "lactate_measured" in groups
    assert "missingness_level" in groups
    assert "measurement_intensity_quartile" in groups
    assert "icu_unit_type" in groups
    assert "ventilation_status" in groups


def test_evaluate_subgroups_returns_required_metrics_and_flags_small_groups():
    y = np.asarray([0, 0, 1, 1] * 4)
    p = np.asarray([0.05, 0.30, 0.70, 0.95] * 4)

    report = evaluate_subgroups(
        y,
        p,
        _feature_frame(),
        threshold=0.5,
        min_n=5,
        n_bins=4,
    )

    required = {
        "subgroup_variable",
        "subgroup",
        "n",
        "mortality_rate",
        "auc_roc",
        "average_precision",
        "brier_score",
        "calibration_slope",
        "calibration_intercept",
        "recall_at_screening_threshold",
        "precision_at_screening_threshold",
        "specificity_at_screening_threshold",
        "small_subgroup",
    }
    assert required.issubset(report.columns)
    assert report["small_subgroup"].any()
    assert (report["n"] > 0).all()


def test_seed_stability_summary_is_aggregate():
    summary = summarize_seed_stability(
        [
            {"seed": 1, "average_precision": 0.40, "auc_roc": 0.70},
            {"seed": 2, "average_precision": 0.44, "auc_roc": 0.72},
            {"seed": 3, "average_precision": 0.42, "auc_roc": 0.71},
        ],
        ["average_precision", "auc_roc"],
    )

    assert set(summary["metric"]) == {"average_precision", "auc_roc"}
    assert (summary["n_seeds"] == 3).all()
    assert "std" in summary


# Age, sex and first-ICU-unit analysis helpers.
from evaluation.subgroups import (  # noqa: E402
    demographic_groups, publishable_reliability_curve, sensitivity_threshold, subgroup_table,
)


def _cohort(n=600, seed=0):
    rng = np.random.default_rng(seed)
    units = (["Medical Intensive Care Unit (MICU)"] * 300 + ["Coronary Care Unit (CCU)"] * 285
             + ["Neuro Stepdown"] * 9 + ["Some New Unit"] * 6)
    frame = pd.DataFrame({
        "age": rng.integers(18, 91, n),
        "gender_numeric": rng.integers(0, 2, n),
        "first_careunit": units[:n],
    })
    risk = 1 / (1 + np.exp(-(frame.age - 70) / 8))
    y = (rng.random(n) < risk).astype(int)
    p = np.clip(risk + rng.normal(0, 0.1, n), 0.01, 0.99)
    return frame, y, p


def test_demographic_groups_labels_and_pools_small_units():
    frame, _, _ = _cohort()
    groups = demographic_groups(frame)
    assert set(groups["Sex"]) == {"Female", "Male"}
    assert set(groups["Age group"]) <= {"<50", "50-64", "65-79", "80+"}
    # Neuro Stepdown (9 stays) and an unknown unit (6 stays) pool into "Other" (15 stays).
    assert set(groups["First ICU unit"]) == {"MICU", "CCU", "Other"}
    assert (groups["First ICU unit"] == "Other").sum() == 15


def test_demographic_groups_drops_unit_label_when_other_is_too_small():
    frame, _, _ = _cohort()
    frame = frame.loc[frame.first_careunit != "Some New Unit"]
    groups = demographic_groups(frame)
    assert groups["First ICU unit"].isna().sum() == 9
    assert "Other" not in set(groups["First ICU unit"].dropna())


def test_sensitivity_threshold_reaches_target():
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    threshold = sensitivity_threshold(y, p, 0.8)
    assert threshold == 0.6
    assert (p[y == 1] >= threshold).mean() >= 0.8


def test_subgroup_table_suppresses_small_groups_and_counts():
    frame, y, p = _cohort()
    groups = demographic_groups(frame)
    rows = subgroup_table(y, p, groups, threshold=0.5, n_boot=20, comparator=p * 0.9)
    assert rows[0]["variable"] == "Overall" and rows[0]["n"] == len(y)
    for row in rows:
        assert row["n"] >= 10
        if row["estimable"]:
            assert row["deaths"] >= 10 and row["n"] - row["deaths"] >= 10
            assert row["auc_roc_ci"][0] <= row["auc_roc"] <= row["auc_roc_ci"][1]
            assert "auc_roc_vs_comparator" in row
            for b in row.get("reliability_curve", []):
                assert b["n"] >= 50
        else:
            assert row["deaths"] is None and "auc_roc" not in row


def test_subgroup_table_withholds_screening_metrics_with_small_cells():
    y = np.array([1] * 40 + [0] * 60)
    p = np.array([0.9] * 35 + [0.1] * 5 + [0.05] * 60)  # 5 missed deaths at threshold 0.5
    groups = pd.DataFrame({"Sex": ["Female"] * 100})
    rows = subgroup_table(y, p, groups, threshold=0.5, n_boot=10)
    assert rows[0]["sensitivity"] is None and rows[0]["ppv"] is None
    assert "sensitivity_ci" not in rows[0]
    assert rows[0]["auc_roc"] is not None


def test_publishable_reliability_curve_requires_deaths_in_every_bin():
    y = np.array([0] * 190 + [1] * 10)
    p = np.linspace(0.01, 0.5, 200)
    assert publishable_reliability_curve(y, p) is None
    y = np.array(([0] * 30 + [1] * 20) * 4)
    curve = publishable_reliability_curve(y, np.linspace(0.01, 0.9, 200))
    assert curve and all(b["n"] >= 50 for b in curve)


def _units(sizes_and_deaths):
    """Labels, outcomes and scores for groups given as name: (patients, deaths)."""
    labels, y = [], []
    for name, (n, deaths) in sizes_and_deaths.items():
        labels += [name] * n
        y += [1] * deaths + [0] * (n - deaths)
    y = np.array(y)
    p = np.where(np.arange(len(y)) % 2 == 0, 0.8, 0.2) + np.linspace(0, 0.1, len(y))
    return pd.DataFrame({"Unit": labels}), y, p


def test_hidden_deaths_cannot_be_recovered_by_subtraction():
    groups, y, p = _units({"A": (400, 80), "B": (200, 60), "C": (100, 40), "D": (120, 6)})
    rows = {r["group"]: r for r in subgroup_table(y, p, groups, threshold=0.5, n_boot=5)}
    # D has 6 deaths. If only D were hidden, total minus A, B and C would reveal them,
    # so C, the smallest published group, is hidden as well.
    assert [g for g in "ABCD" if not rows[g]["estimable"]] == ["C", "D"]
    assert set(rows["C"]) == {"variable", "group", "n", "deaths", "estimable", "note"}
    recovered = rows["All patients"]["deaths"] - rows["A"]["deaths"] - rows["B"]["deaths"]
    assert recovered >= 10


def test_no_extra_group_is_hidden_when_every_count_is_publishable():
    groups, y, p = _units({"A": (400, 80), "B": (200, 60), "C": (100, 40)})
    rows = subgroup_table(y, p, groups, threshold=0.5, n_boot=5)
    assert all(r["estimable"] and r["sensitivity"] is not None for r in rows)


def test_hidden_screening_counts_cannot_be_recovered_by_subtraction():
    groups, y, p = _units({"A": (400, 80), "B": (200, 60), "C": (100, 40)})
    in_c = (groups["Unit"] == "C").to_numpy()
    p[in_c & (y == 1)] = 0.9
    p[np.flatnonzero(in_c & (y == 1))[:4]] = 0.1  # 4 missed deaths in C
    rows = {r["group"]: r for r in subgroup_table(y, p, groups, threshold=0.5, n_boot=5)}
    assert rows["C"]["sensitivity"] is None
    assert rows["B"]["sensitivity"] is None and "sensitivity_ci" not in rows["B"]
    assert rows["B"]["auc_roc"] is not None
    assert rows["A"]["sensitivity"] is not None
