"""Derived clinical features must not rely on chained in-place assignment.

Under pandas copy-on-write (pandas 3), `df["col"].fillna(..., inplace=True)` updates
a temporary copy and silently leaves `df` unchanged. These tests fail if that
pattern returns.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feature_extraction.clinical_features import (  # noqa: E402
    add_clinical_derived_features,
    create_clinical_interaction_features,
)

def _no_chained_assignment_warnings(func, frame):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(frame)
    chained = [
        w for w in caught
        if "chained assignment" in str(w.message).lower()
        or type(w.message).__name__ == "ChainedAssignmentError"
    ]
    assert not chained, [str(w.message) for w in chained]
    return result


def test_sirs_count_is_assigned_without_chained_inplace():
    frame = pd.DataFrame(
        {
            "heart_rate_mean": [120.0, 70.0, np.nan],
            "resp_rate_mean": [25.0, 14.0, np.nan],
            "wbc_mean": [15.0, 8.0, np.nan],
        }
    )
    result = _no_chained_assignment_warnings(add_clinical_derived_features, frame)
    assert "sirs_criteria_count" in result.columns
    assert result["sirs_criteria_count"].notna().all()


def test_hr_sbp_ratio_has_no_infinities():
    frame = pd.DataFrame(
        {
            "heart_rate_max": [110.0, np.inf, 90.0],
            "sbp_min": [100.0, 95.0, 0.0],
        }
    )
    result = _no_chained_assignment_warnings(create_clinical_interaction_features, frame)
    ratio = result["hr_sbp_ratio"]
    assert not np.isinf(ratio).any()
    assert ratio.iloc[0] == 1.1
    assert np.isnan(ratio.iloc[1]) and np.isnan(ratio.iloc[2])
