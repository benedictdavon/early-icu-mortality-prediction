"""Temperature unit handling for charted vitals.

MIMIC-IV records body temperature under two chartevents item IDs:

* ``223761`` is Fahrenheit and is converted with ``(F - 32) * 5 / 9``.
* ``223762`` is Celsius and is kept unchanged.

Every ingestion path converts by item ID before the item is mapped to a
variable, so downstream code can treat ``temperature`` as Celsius. After
conversion, a temperature value outside ``PLAUSIBLE_TEMPERATURE_C`` (25 to 45
degrees C, inclusive) is dropped and counted. A wrong unit assumption, such as a
Fahrenheit reading charted under the Celsius item, falls outside that range.

This module has no project imports on purpose, so the tabular extractors, the
event builders and the preprocessing checks can all import it without a cycle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


TEMPERATURE_FAHRENHEIT_ITEMID = 223761
TEMPERATURE_CELSIUS_ITEMID = 223762
TEMPERATURE_ITEMIDS = (TEMPERATURE_FAHRENHEIT_ITEMID, TEMPERATURE_CELSIUS_ITEMID)
PLAUSIBLE_TEMPERATURE_C = (25.0, 45.0)
TEMPERATURE_COUNT_KEYS = ("fahrenheit_rows", "celsius_rows", "implausible_dropped")


def normalize_temperature_units(
    events: pd.DataFrame,
    *,
    itemid_col: str = "itemid",
    value_col: str = "valuenum",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return ``(events, counts)`` with temperature rows in Celsius.

    The input frame is not modified. Rows with other item IDs pass through
    unchanged. Converted temperature rows outside ``PLAUSIBLE_TEMPERATURE_C``
    are dropped. A missing value is kept and never counted as implausible.

    ``counts`` holds ``fahrenheit_rows`` (223761 rows), ``celsius_rows``
    (223762 rows) and ``implausible_dropped`` (temperature rows removed by the
    range check). These are integers only, with no row data.
    """
    out = events.copy()
    out[value_col] = out[value_col].astype(float)
    is_fahrenheit = out[itemid_col].eq(TEMPERATURE_FAHRENHEIT_ITEMID)
    is_celsius = out[itemid_col].eq(TEMPERATURE_CELSIUS_ITEMID)

    out.loc[is_fahrenheit, value_col] = (
        out.loc[is_fahrenheit, value_col] - 32.0
    ) * 5.0 / 9.0

    low, high = PLAUSIBLE_TEMPERATURE_C
    value = out[value_col]
    implausible = (is_fahrenheit | is_celsius) & value.notna() & ~value.between(low, high)

    counts = {
        "fahrenheit_rows": int(is_fahrenheit.sum()),
        "celsius_rows": int(is_celsius.sum()),
        "implausible_dropped": int(implausible.sum()),
    }
    return out.loc[~implausible].reset_index(drop=True), counts


def format_temperature_counts(counts: dict[str, int]) -> str:
    """Return one printable line for temperature conversion counts."""
    parts = ", ".join(
        f"{key}={int(counts.get(key, 0))}" for key in TEMPERATURE_COUNT_KEYS
    )
    low, high = PLAUSIBLE_TEMPERATURE_C
    return (
        f"Temperature units (223761 F converted, 223762 C kept, "
        f"plausible {low:g}-{high:g} C): {parts}"
    )


def check_celsius_temperature_column(values, column: str) -> None:
    """Raise if a column defined as Celsius holds values on the Fahrenheit scale.

    Temperature is Celsius after ingestion, so any value above the plausible
    Celsius maximum means the 223761 conversion was skipped upstream. This check
    does not rescale: it fails so that the features are rebuilt.
    """
    numeric = pd.Series(np.asarray(values, dtype=float))
    too_high = int((numeric > PLAUSIBLE_TEMPERATURE_C[1]).sum())
    if too_high:
        raise ValueError(
            f"{column} has {too_high} values above {PLAUSIBLE_TEMPERATURE_C[1]:g} C. "
            "Temperature is Celsius after ingestion; values this high usually mean "
            "Fahrenheit readings reached the features unconverted. Rebuild the "
            "features from the current chartevents path (item 223761 is Fahrenheit)."
        )
