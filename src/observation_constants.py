"""Observation-window length shared by the tabular and temporal feature paths.

This module has no project imports on purpose. ``features`` and
``feature_extraction`` both import it, and importing ``feature_extraction`` from
``features`` would create a cycle.
"""

OBSERVATION_HOURS = 6
