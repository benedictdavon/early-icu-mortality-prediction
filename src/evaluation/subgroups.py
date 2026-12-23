"""Subgroup evaluation helpers for aggregate clinical ML reporting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from evaluation.calibration import (
    calibration_intercept_slope, calibration_summary,
)
from evaluation.metrics import compute_binary_metrics


AGE_LABELS = ["<50", "50-64", "65-79", "80+"]


def derive_subgroup_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive supported subgroup labels from available non-identifier columns."""
    groups = pd.DataFrame(index=frame.index)
    if "age" in frame.columns:
        groups["age_group"] = pd.cut(
            frame["age"],
            bins=[-np.inf, 49, 64, 79, np.inf],
            labels=AGE_LABELS,
        ).astype("object")
    sex_col = _first_present(frame, ["sex", "gender"])
    if sex_col:
        groups["sex"] = frame[sex_col].astype("object")
    diagnosis_col = _first_present(
        frame,
        ["major_diagnosis_group", "diagnosis_group", "admission_diagnosis_group"],
    )
    if diagnosis_col:
        groups["major_diagnosis_group"] = frame[diagnosis_col].astype("object")
    groups["lactate_measured"] = _lactate_measured(frame)

    missingness = _missingness_score(frame)
    if missingness is not None:
        threshold = float(missingness.median())
        groups["missingness_level"] = np.where(
            missingness > threshold,
            "high_missingness",
            "low_missingness",
        )

    intensity = _measurement_intensity(frame)
    if intensity is not None and intensity.nunique(dropna=True) >= 2:
        groups["measurement_intensity_quartile"] = pd.qcut(
            intensity.rank(method="first"),
            q=min(4, intensity.nunique(dropna=True)),
            labels=False,
            duplicates="drop",
        ).map(lambda value: f"Q{int(value) + 1}" if pd.notna(value) else np.nan)

    unit_col = _first_present(frame, ["icu_unit_type", "first_careunit", "careunit"])
    if unit_col:
        groups["icu_unit_type"] = frame[unit_col].astype("object")
    ventilation_col = _first_present(
        frame,
        ["ventilation_status", "mechanical_ventilation", "ventilated", "ventilation_flag"],
    )
    if ventilation_col:
        groups["ventilation_status"] = frame[ventilation_col].map(
            lambda value: "ventilated" if bool(value) else "not_ventilated"
        )
    return groups


def evaluate_subgroups(
    y_true,
    p_pred,
    feature_frame: pd.DataFrame,
    *,
    threshold: float,
    min_n: int = 30,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute required aggregate metrics for every available subgroup."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_pred, dtype=float)
    if len(y) != len(p) or len(y) != len(feature_frame):
        raise ValueError("y_true, p_pred, and feature_frame must have the same row count")

    subgroup_frame = derive_subgroup_columns(feature_frame)
    records = []
    for variable in subgroup_frame.columns:
        labels = subgroup_frame[variable]
        for subgroup in sorted(labels.dropna().unique(), key=str):
            mask = labels == subgroup
            if not np.any(mask):
                continue
            y_sub = y[mask.to_numpy()]
            p_sub = p[mask.to_numpy()]
            metrics = compute_binary_metrics(y_sub, p_sub, threshold=threshold)
            cal = calibration_summary(y_sub, p_sub, n_bins=n_bins)
            records.append(
                {
                    "subgroup_variable": variable,
                    "subgroup": str(subgroup),
                    "small_subgroup": bool(len(y_sub) < min_n),
                    "interpretation_note": (
                        "small subgroup; interpret cautiously"
                        if len(y_sub) < min_n
                        else "aggregate subgroup estimate"
                    ),
                    "mortality_rate": metrics["positive_rate"],
                    "auc_roc": metrics["auc_roc"],
                    "average_precision": metrics["average_precision"],
                    "brier_score": metrics["brier_score"],
                    "calibration_slope": cal["calibration_slope"],
                    "calibration_intercept": cal["calibration_intercept"],
                    "recall_at_screening_threshold": metrics["recall"],
                    "precision_at_screening_threshold": metrics["precision"],
                    "specificity_at_screening_threshold": metrics["specificity"],
                    "threshold": float(threshold),
                    "n": metrics["n"],
                }
            )
    return pd.DataFrame(records)


def save_subgroup_report(report: pd.DataFrame, output_dir) -> dict:
    """Save aggregate subgroup report as CSV and JSON."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "subgroup_report.csv"
    json_path = output / "subgroup_report.json"
    report.to_csv(csv_path, index=False)
    report.to_json(json_path, orient="records", indent=2)
    return {"csv": str(csv_path), "json": str(json_path)}


def _first_present(frame: pd.DataFrame, columns: list[str]) -> str | None:
    for column in columns:
        if column in frame.columns:
            return column
    return None


def _lactate_measured(frame: pd.DataFrame) -> pd.Series:
    if "lactate_measured" in frame.columns:
        measured = frame["lactate_measured"].astype(bool)
    else:
        lactate_cols = [col for col in frame.columns if "lactate" in col.lower()]
        if lactate_cols:
            measured = frame[lactate_cols].notna().any(axis=1)
        else:
            measured = pd.Series(False, index=frame.index)
    return measured.map(lambda value: "lactate_measured" if value else "lactate_not_measured")


def _missingness_score(frame: pd.DataFrame) -> pd.Series | None:
    columns = [
        col
        for col in frame.columns
        if "missing" in col.lower() or "panel_missing_count" in col.lower()
    ]
    if not columns:
        return None
    return frame[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1)


def _measurement_intensity(frame: pd.DataFrame) -> pd.Series | None:
    columns = [
        col
        for col in frame.columns
        if "measurement_count" in col.lower()
        or "event_count" in col.lower()
        or col.lower() in {"total_lab_count", "total_vital_count"}
    ]
    if not columns:
        return None
    return frame[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1)




# ---------------------------------------------------------------------------
# Age, sex and first-ICU-unit analysis of the final models.

# Smallest group or count a published table or figure may describe.
MIN_PUBLISHED_GROUP_SIZE = 10

SEX_LABELS = {1: "Male", 0: "Female"}
# Short names for MIMIC-IV first care units. The neuro intermediate and stepdown
# units are pooled because each holds very few deaths.
UNIT_LABELS = {
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)": "MICU/SICU",
    "Surgical Intensive Care Unit (SICU)": "SICU",
    "Trauma SICU (TSICU)": "TSICU",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "CVICU",
    "Coronary Care Unit (CCU)": "CCU",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)": "Neuro SICU",
    "Neuro Intermediate": "Neuro intermediate/stepdown",
    "Neuro Stepdown": "Neuro intermediate/stepdown",
}
GROUP_ORDER = {
    "Age group": AGE_LABELS,
    "Sex": ["Female", "Male"],
    "First ICU unit": ["MICU", "MICU/SICU", "SICU", "TSICU", "CVICU", "CCU", "Neuro SICU",
                       "Neuro intermediate/stepdown", "Other"],
}


def demographic_groups(frame: pd.DataFrame, min_size: int = MIN_PUBLISHED_GROUP_SIZE) -> pd.DataFrame:
    """Age group, sex and first ICU unit labels, one row per stay.

    Unknown units and any unit with fewer than ``min_size`` stays are pooled as
    "Other"; if "Other" is itself too small its stays get no unit label.
    """
    groups = pd.DataFrame(index=frame.index)
    groups["Age group"] = pd.cut(
        frame["age"], bins=[-np.inf, 49, 64, 79, np.inf], labels=AGE_LABELS
    ).astype("object")
    groups["Sex"] = frame["gender_numeric"].map(SEX_LABELS)
    unit = frame["first_careunit"].map(UNIT_LABELS)
    unit = unit.where(unit.notna(), np.where(frame["first_careunit"].notna(), "Other", None))
    counts = unit.value_counts()
    unit = unit.where(~unit.isin(counts[counts < min_size].index), "Other")
    if (unit == "Other").sum() < min_size:
        unit = unit.where(unit != "Other", None)
    groups["First ICU unit"] = unit
    return groups


def sensitivity_threshold(y_true, p_pred, target: float) -> float:
    """Highest score threshold whose sensitivity is at least ``target``."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_pred, dtype=float)
    positives = np.sort(p[y == 1])[::-1]
    if positives.size == 0:
        raise ValueError("threshold selection needs at least one positive")
    k = int(np.ceil(target * positives.size))
    return float(positives[k - 1])


def _ci(values) -> list[float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return [float("nan"), float("nan")]
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def _point_metrics(y, p, threshold, comparator=None) -> dict:
    flagged = p >= threshold
    out = {
        "auc_roc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "observed_mortality": float(y.mean()),
        "mean_predicted_risk": float(p.mean()),
        "observed_to_expected": float(y.mean() / p.mean()),
        "calibration_slope": calibration_intercept_slope(y, p)["calibration_slope"],
        "sensitivity": float(flagged[y == 1].mean()),
        "specificity": float((~flagged[y == 0]).mean()),
        "ppv": float(y[flagged].mean()) if flagged.any() else float("nan"),
        "alert_rate": float(flagged.mean()),
        "smallest_screening_cell": int(_screening_cells(y, p, threshold).min()),
    }
    if comparator is not None:
        out["auc_roc_vs_comparator"] = out["auc_roc"] - float(roc_auc_score(y, comparator))
        out["average_precision_vs_comparator"] = (
            out["average_precision"] - float(average_precision_score(y, comparator))
        )
    return out


SCREENING_METRICS = ["sensitivity", "specificity", "ppv", "alert_rate"]


def publishable_reliability_curve(
    y, p, *, min_size: int = MIN_PUBLISHED_GROUP_SIZE, min_bin_size: int = 50, max_bins: int = 5,
) -> list[dict] | None:
    """Reliability bins of predicted risk that are safe to publish.

    Starts from up to ``max_bins`` equal-count bins (each at least ``min_bin_size``
    patients) and merges any bin holding fewer than ``min_size`` deaths or
    survivors into its smaller neighbour, so no bin rate implies a count below
    ``min_size``. Returns None when fewer than two bins remain.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n_bins = min(max_bins, len(y) // min_bin_size)
    if n_bins < 2:
        return None
    order = np.argsort(p, kind="mergesort")
    bins = [list(m) for m in np.array_split(order, n_bins)]

    def ok(members):
        deaths = int(y[members].sum())
        return deaths >= min_size and len(members) - deaths >= min_size

    while len(bins) > 1:
        failing = [i for i, m in enumerate(bins) if not ok(m)]
        if not failing:
            break
        i = failing[0]
        if i == 0:
            j = 1
        elif i == len(bins) - 1:
            j = i - 1
        else:
            j = i - 1 if len(bins[i - 1]) <= len(bins[i + 1]) else i + 1
        lo, hi = sorted((i, j))
        bins[lo:hi + 1] = [bins[lo] + bins[hi]]
    if len(bins) < 2:
        return None
    return [
        {
            "bin": index,
            "n": int(len(m)),
            "mean_predicted_probability": float(p[m].mean()),
            "observed_event_rate": float(y[m].mean()),
        }
        for index, m in enumerate(bins)
    ]


def _screening_cells(y, p, threshold) -> np.ndarray:
    flagged = p >= threshold
    return np.array([(flagged & (y == 1)).sum(), (~flagged & (y == 1)).sum(),
                     (flagged & (y == 0)).sum(), (~flagged & (y == 0)).sum()])


def _withhold_screening(row: dict, note: str) -> None:
    for name in SCREENING_METRICS:
        row[name] = None
        row.pop(f"{name}_ci", None)
    row["note"] = note


def _suppress_recoverable_counts(rows, masks, y, p, threshold, min_size) -> None:
    """Withhold extra groups when hidden counts could be recovered by subtraction.

    The levels of a variable add up to the whole split, so subtracting the
    published groups from the total gives the combined counts of the hidden ones.
    While such a combined count is below ``min_size``, the smallest group still
    published is hidden too. Stays without a label count as hidden.
    """
    everyone = np.ones(len(y), dtype=bool)
    for variable in {row["variable"] for row in rows} - {"Overall"}:
        members = [i for i, row in enumerate(rows) if row["variable"] == variable]

        def hidden(shown):
            return everyone & ~np.logical_or.reduce([masks[i] for i in shown] or [~everyone])

        def recoverable(shown, counts):
            left = hidden(shown)
            return left.any() and counts(y[left], p[left]).min() < min_size

        def class_counts(y_left, _):
            return np.array([(y_left == 1).sum(), (y_left == 0).sum()])

        def cells(y_left, p_left):
            return _screening_cells(y_left, p_left, threshold)

        shown = [i for i in members if rows[i]["estimable"]]
        while shown and recoverable(shown, class_counts):
            smallest = min(shown, key=lambda i: rows[i]["n"])
            shown.remove(smallest)
            rows[smallest] = {
                **{key: rows[smallest][key] for key in ("variable", "group", "n")},
                "deaths": None, "estimable": False,
                "note": "withheld so that a smaller group's counts cannot be recovered; metrics not reported",
            }
        shown = [i for i in shown if rows[i]["sensitivity"] is not None]
        while shown and recoverable(shown, cells):
            smallest = min(shown, key=lambda i: rows[i]["n"])
            shown.remove(smallest)
            _withhold_screening(rows[smallest], "withheld so that another group's screening counts "
                                                "cannot be recovered; screening metrics not reported")


CI_METRICS = [
    "auc_roc", "average_precision", "observed_to_expected", "calibration_slope", "sensitivity",
    "auc_roc_vs_comparator", "average_precision_vs_comparator",
]


def subgroup_table(
    y_true,
    p_pred,
    groups: pd.DataFrame,
    *,
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
    comparator=None,
    min_size: int = MIN_PUBLISHED_GROUP_SIZE,
    reliability_bin_size: int = 50,
) -> list[dict]:
    """Aggregate discrimination, calibration and screening metrics per subgroup.

    Rows: the whole split, then every level of every column in ``groups``.
    Confidence intervals are percentile intervals over ``n_boot`` patient
    resamples drawn within the group. A group of fewer than ``min_size``
    patients is left out entirely. A group with fewer than ``min_size`` deaths
    or survivors reports only its size, because its death count and any metric
    would describe too few patients. More groups are withheld if a hidden count
    could be recovered by subtracting published groups from the total. ``comparator`` gives paired differences
    (this model minus the comparator) on the same resamples.
    """
    y_all = np.asarray(y_true, dtype=int)
    p_all = np.asarray(p_pred, dtype=float)
    c_all = None if comparator is None else np.asarray(comparator, dtype=float)
    selections = [("Overall", "All patients", np.ones(len(y_all), dtype=bool))]
    for variable in groups.columns:
        labels = groups[variable]
        order = GROUP_ORDER.get(variable, sorted(labels.dropna().unique(), key=str))
        for level in [lv for lv in order if (labels == lv).any()]:
            selections.append((variable, str(level), (labels == level).to_numpy()))

    rng = np.random.default_rng(seed)
    rows, masks = [], []
    for variable, level, mask in selections:
        n = int(mask.sum())
        if n < min_size:
            continue
        masks.append(mask)
        y, p = y_all[mask], p_all[mask]
        c = None if c_all is None else c_all[mask]
        deaths = int(y.sum())
        row = {"variable": variable, "group": level, "n": n}
        if deaths < min_size or n - deaths < min_size:
            row.update({"deaths": None, "estimable": False,
                        "note": f"fewer than {min_size} deaths or survivors; metrics not reported"})
            rows.append(row)
            continue
        row.update({"deaths": deaths, "estimable": True, **_point_metrics(y, p, threshold, c)})
        draws = {name: [] for name in CI_METRICS if name in row}
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            boot = _point_metrics(yb, p[idx], threshold, None if c is None else c[idx])
            for name in draws:
                draws[name].append(boot[name])
        for name, values in draws.items():
            row[f"{name}_ci"] = _ci(values)
        # Sensitivity, specificity and PPV imply the four screening counts, so
        # they are withheld when any of those counts is below ``min_size``.
        if row.pop("smallest_screening_cell") < min_size:
            _withhold_screening(row, f"screening counts below {min_size}; screening metrics not reported")
        curve = publishable_reliability_curve(y, p, min_size=min_size, min_bin_size=reliability_bin_size)
        if curve:
            row["reliability_curve"] = curve
        rows.append(row)
    _suppress_recoverable_counts(rows, masks, y_all, p_all, threshold, min_size)
    return rows


__all__ = [
    "MIN_PUBLISHED_GROUP_SIZE", "demographic_groups", "derive_subgroup_columns", "evaluate_subgroups",
    "save_subgroup_report", "sensitivity_threshold", "subgroup_table",
]
