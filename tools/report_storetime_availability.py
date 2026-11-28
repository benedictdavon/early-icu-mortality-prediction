"""Report how often in-window lab and chart rows lack a usable storetime.

Reads the cohort CSV and the lab and chartevent CSVs in chunks, applies the
shared observation rules (the same chunk readers as build_first6h_events.py)
and writes aggregate counts and shares per source and variable. No row-level
output is written.

Shares use two denominators:
* ``share_of_input_*``: the rows read for that variable.
* ``share_of_in_window_*``: rows that pass the charttime, admission and window
  checks. The storetime reasons are judged only on these rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
SRC = ROOT / "src"
for path in (SRC, TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_first6h_events import (
    chart_observation_chunks,
    lab_observation_chunks,
    load_observation_cohort,
)
from feature_extraction.observation_eligibility import (
    COUNT_COLUMNS,
    EXCLUSION_REASONS,
    combine_exclusion_counts,
    exclusion_counts,
    observation_rule_metadata,
)

PRE_STORETIME_REASONS = ("missing_charttime", "admission_mismatch", "outside_window")
STORETIME_REASONS = (
    "missing_storetime",
    "storetime_before_charttime",
    "available_after_cutoff",
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "storetime_availability"


def _share(count: int, denominator: int) -> float | None:
    return round(count / denominator, 6) if denominator else None


def availability_row(source: str, variable: str, counts: pd.Series) -> dict:
    """Return one aggregate row with counts, in-window size and shares."""
    values = {column: int(counts[column]) for column in COUNT_COLUMNS}
    in_window = values["input"] - sum(values[r] for r in PRE_STORETIME_REASONS)
    row = {"source": source, "variable": variable, **values, "in_window": in_window}
    for reason in ("eligible", *EXCLUSION_REASONS):
        row[f"share_of_input_{reason}"] = _share(values[reason], values["input"])
    for reason in ("eligible", *STORETIME_REASONS):
        row[f"share_of_in_window_{reason}"] = _share(values[reason], in_window)
    return row


def availability_rows(source: str, counts: pd.DataFrame) -> list[dict]:
    """One row per variable, then an ``all`` row for the source."""
    rows = [
        availability_row(source, str(variable), row)
        for variable, row in counts.iterrows()
    ]
    rows.append(availability_row(source, "all", counts.sum(axis=0)))
    return rows


def count_source(classified_chunks) -> pd.DataFrame:
    """Sum per-variable exclusion counts over classified chunks."""
    return combine_exclusion_counts(
        [exclusion_counts(classified, by="variable") for classified in classified_chunks]
    )


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def build_availability_report(
    *,
    cohort_path: Path,
    icu_dir: Path,
    hosp_dir: Path,
    output_dir: Path,
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    """Compute, print and write the aggregate storetime availability report."""
    cohort = load_observation_cohort(Path(cohort_path))
    chart_counts = count_source(
        chart_observation_chunks(Path(icu_dir) / "_chartevents.csv", cohort, chunksize=chunksize)
    )
    lab_counts = count_source(
        lab_observation_chunks(Path(hosp_dir) / "_labevents.csv", cohort, chunksize=chunksize)
    )
    rows = availability_rows("chart", chart_counts) + availability_rows("lab", lab_counts)

    for row in rows:
        print(
            f"{row['source']} {row['variable']}: input={row['input']}, "
            f"in_window={row['in_window']}, eligible={row['eligible']}, "
            f"missing_storetime={row['missing_storetime']} "
            f"({_fmt(row['share_of_in_window_missing_storetime'])} of in-window), "
            f"available_after_cutoff={row['available_after_cutoff']} "
            f"({_fmt(row['share_of_in_window_available_after_cutoff'])} of in-window)"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(rows)
    report.to_csv(output_dir / "storetime_availability.csv", index=False)
    payload = {
        "observation_rules": observation_rule_metadata(),
        "population": (
            "rows with a cohort key, a mapped item and a non-null value; lab rows "
            "are counted once per cohort stay of the subject"
        ),
        "rows": rows,
    }
    json_path = output_dir / "storetime_availability.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote storetime availability report to {output_dir}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report storetime availability among in-window lab and chart rows"
    )
    parser.add_argument("--cohort-path", default=str(ROOT / "data" / "processed" / "final_cohort.csv"))
    parser.add_argument("--icu-dir", default=str(ROOT / "data" / "icu"))
    parser.add_argument("--hosp-dir", default=str(ROOT / "data" / "hosp"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_availability_report(
        cohort_path=Path(args.cohort_path),
        icu_dir=Path(args.icu_dir),
        hosp_dir=Path(args.hosp_dir),
        output_dir=Path(args.output_dir),
        chunksize=args.chunksize,
    )


if __name__ == "__main__":
    main()
