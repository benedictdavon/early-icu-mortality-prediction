"""Shared prediction time for cohort eligibility and feature observation windows."""

import pandas as pd

from observation_constants import OBSERVATION_HOURS


def prediction_time(intime):
    """Return the prediction time for ICU admission time(s) ``intime``.

    Accepts a scalar Timestamp, a Series or a DatetimeIndex. Cohort eligibility
    and feature windows are both anchored to this value.
    """
    return intime + pd.Timedelta(hours=OBSERVATION_HOURS)
