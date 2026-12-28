"""Validation-only candidate selection and the frozen selection record.

Selection is decided once, from validation metrics, and written to
`selection.json` before any labelled test row is read. Test evaluation then
applies the frozen choices and never feeds back into them.

Ranking helpers refuse any column that is not a validation column, so a
selection code path cannot silently rank by test metrics.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


SELECTION_FILENAME = "selection.json"
SELECTION_SCHEMA_VERSION = 1
SELECTION_SPLIT = "validation"
PRIMARY_METRIC = "average_precision"
TIEBREAK_METRIC = "auc_roc"
VALIDATION_PREFIX = "validation_"


def assert_validation_column(column: str) -> None:
    """Raise unless `column` is a validation metric column."""
    name = str(column)
    if "test" in name.lower():
        raise ValueError(f"selection must not rank by a test column: {name!r}")
    if not name.startswith(VALIDATION_PREFIX):
        raise ValueError(
            f"selection must rank by validation columns (prefix {VALIDATION_PREFIX!r}); got {name!r}"
        )


def rank_candidates(
    table: pd.DataFrame,
    *,
    name_col: str,
    primary: str = f"{VALIDATION_PREFIX}{PRIMARY_METRIC}",
    tiebreak: str = f"{VALIDATION_PREFIX}{TIEBREAK_METRIC}",
) -> pd.DataFrame:
    """Sort wide candidate rows by validation AP (then validation AUROC), best first."""
    assert_validation_column(primary)
    assert_validation_column(tiebreak)
    missing = [col for col in (name_col, primary, tiebreak) if col not in table.columns]
    if missing:
        raise ValueError(f"candidate table is missing selection columns: {missing}")
    return table.sort_values(
        [primary, tiebreak, name_col],
        ascending=[False, False, True],
        kind="mergesort",
        na_position="last",
    )


def rank_long_validation_rows(
    results: pd.DataFrame,
    *,
    name_col: str = "model_name",
    policy: str | None = None,
    metric: str = PRIMARY_METRIC,
    tiebreak: str = TIEBREAK_METRIC,
) -> pd.DataFrame:
    """Rank candidates from long-format results using only their validation rows.

    Raises rather than falling back to test rows when no validation rows exist.
    """
    assert_validation_column(f"{VALIDATION_PREFIX}{metric}")
    assert_validation_column(f"{VALIDATION_PREFIX}{tiebreak}")
    if "split" not in results.columns:
        raise ValueError("long-format results need a `split` column to select on validation")
    rows = results[results["split"] == SELECTION_SPLIT]
    if policy is not None and "threshold_policy" in rows.columns:
        rows = rows[rows["threshold_policy"] == policy]
    if rows.empty:
        raise ValueError(
            "no validation rows available for selection; refusing to fall back to test rows"
        )
    rows = rows.drop_duplicates(subset=[name_col], keep="first")
    return rows.sort_values(
        [metric, tiebreak, name_col],
        ascending=[False, False, True],
        kind="mergesort",
        na_position="last",
    )


def validation_model_order(results: pd.DataFrame, policy: str | None = None) -> list[str]:
    """Model names ordered by validation rank from long-format results."""
    ranked = rank_long_validation_rows(results, policy=policy)
    return [str(name) for name in ranked["model_name"]]


def config_sha256(config) -> str:
    """Stable hash of a JSON-serialisable configuration."""
    payload = json.dumps(config, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_selection_record(
    *,
    candidates: list[dict],
    selected: str | None,
    seed: int | None,
    manifest_sha256: str | None,
    cohort_version: str | None,
    **extra,
) -> dict:
    """Assemble the frozen record. It must hold no test-derived values."""
    return {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "selection_split": SELECTION_SPLIT,
        "selection_metric": f"{VALIDATION_PREFIX}{PRIMARY_METRIC}",
        "tiebreak_metric": f"{VALIDATION_PREFIX}{TIEBREAK_METRIC}",
        "seed": None if seed is None else int(seed),
        "manifest_sha256": manifest_sha256,
        "cohort_version": cohort_version,
        "selected": selected,
        "candidates": candidates,
        **extra,
    }


def write_selection_record(path, record: dict) -> Path:
    """Write the frozen record with sorted keys, so identical inputs give identical bytes."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=True)
    out.write_text(text + "\n", encoding="utf-8")
    return out


def read_selection_record(path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "SELECTION_FILENAME",
    "PRIMARY_METRIC",
    "TIEBREAK_METRIC",
    "assert_validation_column",
    "build_selection_record",
    "config_sha256",
    "file_sha256",
    "rank_candidates",
    "rank_long_validation_rows",
    "read_selection_record",
    "validation_model_order",
    "write_selection_record",
]
