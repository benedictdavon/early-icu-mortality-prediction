"""Build long-form first-6-hour event CSV for MAFNet training.

Each measurement is kept only if it passes the shared observation rules in
``feature_extraction.observation_eligibility``: the charttime window, the
``storetime`` availability rule for labs and charted rows, and the admission
key. Eligible rows carry ``storetime`` and ``event_time`` (the availability
time). The temporal tensor builder bins on ``event_time``. Temperature item
223761 (Fahrenheit) is converted to Celsius before any rule or binning.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from feature_extraction.expanded_features import LAB_ITEMIDS, VITAL_ITEMIDS
from feature_extraction.expanded_features import _flatten_item_map
from feature_extraction.observation_eligibility import (
    DEFAULT_LOOKBACK_HOURS,
    classify_observation_events,
    combine_exclusion_counts,
    exclusion_counts,
    format_exclusion_table,
    observation_rule_metadata,
    validate_lookback_hours,
)
from temperature_units import format_temperature_counts, normalize_temperature_units

COHORT_COLUMNS = ["subject_id", "stay_id", "intime", "hadm_id"]
CHART_USECOLS = ["stay_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"]
LAB_USECOLS = ["subject_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"]
EVENT_COLUMNS = [
    "stay_id",
    "charttime",
    "storetime",
    "event_time",
    "variable",
    "source",
    "valuenum",
]


def require_temporal_lookback(lookback_hours) -> float:
    """Return 0.0, the only lookback the six-hour temporal tensor supports."""
    value = validate_lookback_hours(lookback_hours)
    if value != 0.0:
        raise ValueError(
            "build_first6h_events does not support lookback_hours > 0 yet; the "
            f"temporal tensor is built on the 0-hour window (got {lookback_hours!r})."
        )
    return value


def load_observation_cohort(cohort_path: Path) -> pd.DataFrame:
    """Return one row per cohort stay with the keys the observation rules need."""
    cohort = pd.read_csv(cohort_path)
    missing = set(COHORT_COLUMNS) - set(cohort.columns)
    if missing:
        raise ValueError(f"cohort missing columns: {sorted(missing)}")
    cohort["intime"] = pd.to_datetime(cohort["intime"])
    return cohort[COHORT_COLUMNS].drop_duplicates()


def _classified_chunks(
    path: Path,
    cohort: pd.DataFrame,
    *,
    label: str,
    source: str,
    key_col: str,
    usecols: list[str],
    item_to_variable: dict[int, str],
    source_label: str,
    chunksize: int,
    lookback_hours: float,
    temperature_counts: Counter | None = None,
):
    """Yield one classified frame per chunk of mapped, valued, cohort rows.

    Rows with a missing charttime, storetime or hadm_id are kept, so the rules
    count them. Only a missing key, itemid or value is dropped before counting.
    Temperature rows are converted to Celsius before variable mapping, and
    their conversion counts are added to ``temperature_counts``.
    """
    if temperature_counts is None:
        temperature_counts = Counter()
    key_values = set(cohort[key_col])
    print(f"Reading {label} events from {path}")
    for i, chunk in enumerate(
        pd.read_csv(path, usecols=usecols, chunksize=chunksize),
        start=1,
    ):
        chunk = chunk.dropna(subset=[key_col, "itemid", "valuenum"]).copy()
        chunk["itemid"] = chunk["itemid"].astype(int)
        filtered = chunk[
            chunk[key_col].isin(key_values) & chunk["itemid"].isin(item_to_variable)
        ].copy()
        filtered, chunk_temperature = normalize_temperature_units(filtered)
        temperature_counts.update(chunk_temperature)
        if not filtered.empty:
            filtered["variable"] = filtered["itemid"].map(item_to_variable)
            filtered["source"] = source_label
            classified = classify_observation_events(
                filtered,
                cohort,
                key_col=key_col,
                source=source,
                lookback_hours=lookback_hours,
            )
            if not classified.empty:
                yield classified
        if i % 25 == 0:
            print(f"  {label} chunks processed={i}")


def chart_observation_chunks(
    chart_path: Path,
    cohort: pd.DataFrame,
    *,
    chunksize: int = 1_000_000,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
    temperature_counts: Counter | None = None,
):
    """Yield classified chartevent chunks for the vital item map."""
    return _classified_chunks(
        chart_path,
        cohort,
        label="chart",
        source="chart",
        key_col="stay_id",
        usecols=CHART_USECOLS,
        item_to_variable=_flatten_item_map(VITAL_ITEMIDS),
        source_label="vital",
        chunksize=chunksize,
        lookback_hours=lookback_hours,
        temperature_counts=temperature_counts,
    )


def lab_observation_chunks(
    lab_path: Path,
    cohort: pd.DataFrame,
    *,
    chunksize: int = 1_000_000,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
):
    """Yield classified lab-event chunks for the lab item map.

    Labs join the cohort on ``subject_id``. The helper expands each lab row to
    every cohort stay of that subject before it applies the rules.
    """
    return _classified_chunks(
        lab_path,
        cohort,
        label="lab",
        source="lab",
        key_col="subject_id",
        usecols=LAB_USECOLS,
        item_to_variable=_flatten_item_map(LAB_ITEMIDS),
        source_label="lab",
        chunksize=chunksize,
        lookback_hours=lookback_hours,
    )


def _collect_eligible(classified_chunks) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(eligible_events, counts_by_variable)`` from classified chunks."""
    eligible_parts = []
    count_tables = []
    for classified in classified_chunks:
        count_tables.append(exclusion_counts(classified, by="variable"))
        kept = classified.loc[classified["exclusion_reason"].isna()]
        eligible_parts.append(
            kept.assign(event_time=kept["availability_time"])[EVENT_COLUMNS]
        )
    counts = combine_exclusion_counts(count_tables)
    if not eligible_parts:
        return pd.DataFrame(columns=EVENT_COLUMNS), counts
    return pd.concat(eligible_parts, ignore_index=True), counts


def _read_filtered_chart_events(
    chart_path: Path,
    cohort: pd.DataFrame,
    *,
    chunksize: int,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    temperature_counts: Counter = Counter()
    events, counts = _collect_eligible(
        chart_observation_chunks(
            chart_path,
            cohort,
            chunksize=chunksize,
            lookback_hours=lookback_hours,
            temperature_counts=temperature_counts,
        )
    )
    print(format_temperature_counts(temperature_counts))
    return events, counts


def _read_filtered_lab_events(
    lab_path: Path,
    cohort: pd.DataFrame,
    *,
    chunksize: int,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return _collect_eligible(
        lab_observation_chunks(
            lab_path,
            cohort,
            chunksize=chunksize,
            lookback_hours=lookback_hours,
        )
    )


def print_exclusion_counts(source_name: str, counts: pd.DataFrame) -> None:
    """Print the source total and one line per variable."""
    if counts.empty:
        print(f"{source_name} exclusions: no in-cohort rows")
        return
    total = pd.DataFrame([counts.sum(axis=0)], index=["all"])
    for line in format_exclusion_table(pd.concat([total, counts])):
        print(f"{source_name} exclusions {line}")


def exclusion_summary(counts: pd.DataFrame) -> dict:
    """Return plain-int totals and per-variable counts. Aggregate only."""
    variables = {
        str(variable): {column: int(row[column]) for column in counts.columns}
        for variable, row in counts.iterrows()
    }
    total = {column: int(counts[column].sum()) for column in counts.columns}
    return {"total": total, "variables": variables}


def exclusion_report_path(output_path: Path) -> Path:
    """Return the JSON path written next to the events file."""
    return output_path.with_name(f"{output_path.stem}_exclusions.json")


def write_exclusion_json(
    path: Path,
    counts_by_source: dict[str, pd.DataFrame],
    *,
    lookback_hours: float,
) -> None:
    payload = {
        "observation_rules": observation_rule_metadata(lookback_hours),
        "sources": {
            name: exclusion_summary(counts) for name, counts in counts_by_source.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_first6h_events(
    *,
    cohort_path: Path,
    icu_dir: Path,
    hosp_dir: Path,
    output_path: Path,
    chunksize: int = 1_000_000,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
) -> pd.DataFrame:
    lookback = require_temporal_lookback(lookback_hours)
    cohort = load_observation_cohort(cohort_path)

    chart_events, chart_counts = _read_filtered_chart_events(
        icu_dir / "_chartevents.csv",
        cohort,
        chunksize=chunksize,
        lookback_hours=lookback,
    )
    lab_events, lab_counts = _read_filtered_lab_events(
        hosp_dir / "_labevents.csv",
        cohort,
        chunksize=chunksize,
        lookback_hours=lookback,
    )
    print_exclusion_counts("chart", chart_counts)
    print_exclusion_counts("lab", lab_counts)

    exclusion_path = exclusion_report_path(output_path)
    write_exclusion_json(
        exclusion_path,
        {"chart": chart_counts, "lab": lab_counts},
        lookback_hours=lookback,
    )
    print(f"Wrote exclusion counts to {exclusion_path}")

    events = pd.concat([chart_events, lab_events], ignore_index=True)
    if events.empty:
        raise ValueError("No eligible MAFNet events found")
    events = events.sort_values(["stay_id", "event_time", "variable"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(output_path, index=False)
    print(f"Wrote {len(events)} first-6-hour events to {output_path}")
    return events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MAFNet first-6-hour event CSV")
    parser.add_argument("--cohort-path", default=str(ROOT / "data" / "processed" / "final_cohort.csv"))
    parser.add_argument("--icu-dir", default=str(ROOT / "data" / "icu"))
    parser.add_argument("--hosp-dir", default=str(ROOT / "data" / "hosp"))
    parser.add_argument("--output-path", default=str(ROOT / "data" / "processed" / "first6h_events.csv"))
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument(
        "--lookback-hours",
        type=float,
        default=DEFAULT_LOOKBACK_HOURS,
        help="Must be 0; the temporal tensor is built on the 0-hour window.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_first6h_events(
        cohort_path=Path(args.cohort_path),
        icu_dir=Path(args.icu_dir),
        hosp_dir=Path(args.hosp_dir),
        output_path=Path(args.output_path),
        chunksize=args.chunksize,
        lookback_hours=args.lookback_hours,
    )


if __name__ == "__main__":
    main()
