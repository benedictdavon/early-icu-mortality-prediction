"""Observation-window and availability rules for tabular feature extraction.

Every tabular extractor (hour-window features, labs, INR, urine output, vitals,
BMI and the expanded event path) classifies its rows with
``classify_observation_events``, so one rule decides which measurements a
stay may use:

* Window: ``intime - lookback_hours <= charttime <= prediction_time``, where
  ``prediction_time = intime + OBSERVATION_HOURS`` (see ``prediction_time.py``).
  ``lookback_hours`` is one configurable value and defaults to 0, so the
  window starts at ICU admission. The lower bound is always applied.
* Availability, for sources that carry ``storetime`` (labs and chartevents):
  ``storetime`` must be present and parseable, ``charttime <= storetime`` and
  ``storetime <= prediction_time``. Rows that fail are excluded and counted.
* Admission key: when an event has an ``hadm_id`` column and the value is
  non-null, it must equal the stay's index ``hadm_id``. A non-null event
  admission cannot match a stay with no index admission, so it is excluded.
  A null event ``hadm_id`` is kept if the time rules pass, because some rows
  carry no admission key. Events without an ``hadm_id`` column skip this check.

Availability-time convention: lab rows are placed at ``storetime``, the time
the result was released. Charted rows are placed at ``charttime``. The
``availability_time`` column holds the placement time, and
``hours_from_admit`` is measured from it. Charted rows are filtered on
``storetime`` but not moved.

Each excluded row is counted once, under the first rule it fails, in this
order: ``missing_charttime``, ``admission_mismatch``, ``outside_window``,
``missing_storetime``, ``storetime_before_charttime``, ``available_after_cutoff``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .prediction_time import OBSERVATION_HOURS, prediction_time


DEFAULT_LOOKBACK_HOURS = 0.0
SOURCES = ("lab", "chart")
EXCLUSION_REASONS = (
    "missing_charttime",
    "admission_mismatch",
    "outside_window",
    "missing_storetime",
    "storetime_before_charttime",
    "available_after_cutoff",
)
COUNT_COLUMNS = ("input", "eligible", *EXCLUSION_REASONS)


def validate_lookback_hours(lookback_hours) -> float:
    """Return ``lookback_hours`` as a float, rejecting negative or non-finite values."""
    value = float(lookback_hours)
    if not np.isfinite(value) or value < 0:
        raise ValueError(
            f"lookback_hours must be a finite value >= 0, got {lookback_hours!r}"
        )
    return value


def lookback_hours_from_config(config: dict | None) -> float:
    """Read ``observation_window.lookback_hours`` from a feature config, default 0."""
    observation = (config or {}).get("observation_window") or {}
    return validate_lookback_hours(
        observation.get("lookback_hours", DEFAULT_LOOKBACK_HOURS)
    )


def observation_rule_metadata(lookback_hours: float = DEFAULT_LOOKBACK_HOURS) -> dict:
    """Describe the observation rules in use, for run metadata."""
    lookback = validate_lookback_hours(lookback_hours)
    return {
        "observation_hours": OBSERVATION_HOURS,
        "lookback_hours": lookback,
        "window": (
            f"intime - {lookback:g}h <= charttime <= intime + {OBSERVATION_HOURS}h"
        ),
        "availability": (
            "labs and chartevents: storetime present, "
            "charttime <= storetime <= prediction_time"
        ),
        "availability_time": "storetime for labs; charttime for chartevents",
        "admission_key": (
            "non-null event hadm_id must equal the index hadm_id; null is kept"
        ),
    }


def classify_observation_events(
    events: pd.DataFrame,
    cohort: pd.DataFrame,
    *,
    key_col: str,
    source: str,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
) -> pd.DataFrame:
    """Join events to the cohort and mark which rows are eligible.

    ``events`` needs ``key_col``, ``charttime`` and ``storetime``, plus
    ``hadm_id`` when the admission check should run. ``key_col`` is
    ``stay_id`` for chartevents and ``subject_id`` for labs. A subject key
    expands to every cohort stay of that subject, and the time and admission
    rules are then applied per stay.

    ``cohort`` needs ``stay_id``, ``intime`` and ``key_col``, plus ``hadm_id``
    when the events carry one. Returns every input row joined to its stay,
    with ``availability_time``, ``hours_from_admit`` and ``exclusion_reason``
    (``None`` when the row is eligible).
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    lookback = validate_lookback_hours(lookback_hours)

    missing_events = {key_col, "charttime", "storetime"} - set(events.columns)
    if missing_events:
        raise ValueError(f"events missing columns: {sorted(missing_events)}")
    missing_cohort = {key_col, "stay_id", "intime"} - set(cohort.columns)
    if missing_cohort:
        raise ValueError(f"cohort missing columns: {sorted(missing_cohort)}")

    has_hadm = "hadm_id" in events.columns
    if has_hadm and "hadm_id" not in cohort.columns:
        raise ValueError(
            "cohort missing columns: ['hadm_id'] (needed to check event admissions)"
        )

    index_cols = [key_col, "stay_id", "intime"] + (["hadm_id"] if has_hadm else [])
    index = (
        cohort[list(dict.fromkeys(index_cols))]
        .drop_duplicates()
        .rename(columns={"hadm_id": "index_hadm_id"})
    )
    index["intime"] = pd.to_datetime(index["intime"])

    if key_col != "stay_id":
        events = events.drop(columns=["stay_id"], errors="ignore")
    merged = events.merge(index, on=key_col, how="inner").reset_index(drop=True)

    charttime = pd.to_datetime(merged["charttime"], errors="coerce")
    storetime = pd.to_datetime(merged["storetime"], errors="coerce")
    intime = merged["intime"]
    cutoff = prediction_time(intime)
    window_start = intime - pd.Timedelta(hours=lookback)

    if has_hadm:
        event_hadm = pd.to_numeric(merged["hadm_id"], errors="coerce").astype("float64")
        index_hadm = pd.to_numeric(merged["index_hadm_id"], errors="coerce").astype(
            "float64"
        )
        admission_mismatch = event_hadm.notna() & (
            index_hadm.isna() | (event_hadm != index_hadm)
        )
    else:
        admission_mismatch = pd.Series(False, index=merged.index)

    conditions = [
        charttime.isna(),
        admission_mismatch,
        (charttime < window_start) | (charttime > cutoff),
        storetime.isna(),
        storetime < charttime,
        storetime > cutoff,
    ]
    reason = np.select(
        [np.asarray(condition, dtype=bool) for condition in conditions],
        EXCLUSION_REASONS,
        default="",
    )

    merged["charttime"] = charttime
    merged["storetime"] = storetime
    merged["availability_time"] = storetime if source == "lab" else charttime
    merged["hours_from_admit"] = (
        merged["availability_time"] - intime
    ).dt.total_seconds() / 3600.0
    merged["exclusion_reason"] = pd.Series(reason, index=merged.index).where(
        pd.Series(reason, index=merged.index) != ""
    )
    return merged


def select_observation_events(
    events: pd.DataFrame,
    cohort: pd.DataFrame,
    *,
    key_col: str,
    source: str,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return ``(eligible_rows, counts)`` under the observation rules.

    ``counts`` holds ``input``, ``eligible`` and one count per exclusion reason.
    Eligible rows keep the input columns plus ``stay_id``, ``intime``,
    ``availability_time`` and ``hours_from_admit``.
    """
    classified = classify_observation_events(
        events,
        cohort,
        key_col=key_col,
        source=source,
        lookback_hours=lookback_hours,
    )
    totals = exclusion_counts(classified)
    counts = {column: int(totals[column].sum()) for column in COUNT_COLUMNS}
    eligible = (
        classified.loc[classified["exclusion_reason"].isna()]
        .drop(columns=["exclusion_reason"])
        .reset_index(drop=True)
    )
    return eligible, counts


def exclusion_counts(classified: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Count input, eligible and excluded rows, optionally per ``by`` group.

    Returns one row per group (a single ``all`` row when ``by`` is None) and
    the columns in ``COUNT_COLUMNS``. Counts only; no rows are returned.
    """
    reason = classified["exclusion_reason"].fillna("eligible")
    if by is None:
        groups = pd.Series("all", index=classified.index)
    else:
        groups = classified[by]
    table = pd.crosstab(groups, reason)
    table = table.reindex(columns=list(COUNT_COLUMNS[1:]), fill_value=0)
    table.insert(0, "input", table.sum(axis=1))
    return table


def combine_exclusion_counts(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Sum count tables from several chunks or calls by group."""
    if not tables:
        return pd.DataFrame(columns=list(COUNT_COLUMNS), dtype="int64")
    combined = pd.concat(tables).groupby(level=0).sum()
    return combined.reindex(columns=list(COUNT_COLUMNS), fill_value=0)


def format_exclusion_table(table: pd.DataFrame) -> list[str]:
    """Return one printable line per group, for extractor logs."""
    lines = []
    for group, row in table.iterrows():
        parts = ", ".join(
            f"{column}={int(row[column])}"
            for column in COUNT_COLUMNS
            if column in table.columns
        )
        lines.append(f"{group}: {parts}")
    return lines
