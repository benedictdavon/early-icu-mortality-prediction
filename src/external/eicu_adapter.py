"""Map eICU-CRD minute offsets onto the repository's cohort and observation rules.

eICU stores no absolute times. Every offset is minutes from the unit admission
of ``patientunitstayid``. The adapter puts each unit stay on a pseudo clock with
``intime = ANCHOR`` and converts offsets to timestamps. It then calls the same
functions the MIMIC pipeline uses (``filter_eligible_stays`` and
``classify_observation_events``), so the six-hour boundary rules are identical
by construction:

* the stay is kept when ``unitdischargeoffset >= 360`` (``outtime < cutoff``
  excludes; exactly 360 is kept),
* the stay is dropped when death occurs before minute 360,
* an observation is eligible when ``0 <= offset <= 360`` and
  ``offset <= entry offset <= 360``.

This module only builds cohorts, labels and eligible observations. It never
loads a model or computes a score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cohort_selection import filter_eligible_stays
from feature_extraction.observation_eligibility import classify_observation_events
from observation_constants import OBSERVATION_HOURS

ANCHOR = pd.Timestamp("2000-01-01")
CUTOFF_MINUTES = OBSERVATION_HOURS * 60

# Every eICU ``unittype`` value is an ICU. The full release removed patients with
# only step-down or low-acuity stays (PhysioNet eICU-CRD v2.0 description).
ICU_UNIT_TYPES = frozenset({
    "Med-Surg ICU", "MICU", "SICU", "Cardiac ICU", "CCU-CTICU", "CSICU", "CTICU", "Neuro ICU",
})

# Entry-time policies for tables without a documented availability time.
ENTRY_POLICIES = ("entry_column", "observation_time", "exclude")


def minutes(offset) -> pd.Series:
    """Offsets in minutes to pseudo timestamps on the stay clock."""
    return ANCHOR + pd.to_timedelta(pd.to_numeric(offset, errors="coerce"), unit="min")


def select_index_stays(patient: pd.DataFrame, *, unit_types=ICU_UNIT_TYPES,
                       exclude_stay_types=()) -> tuple[pd.DataFrame, dict]:
    """Choose each patient's first ICU unit stay before any six-hour rule.

    Hospitalizations are ordered by ``hospitaldischargeyear`` (the only
    cross-hospitalization chronology eICU provides). A patient whose earliest
    year holds more than one hospitalization cannot be ordered and is flagged
    ``ambiguous_hospital_order``. Within the index hospitalization, unit stays
    are ordered by minutes from hospital admission (``-hospitaladmitoffset``),
    then ``unitvisitnumber``. Returns one row per patient with flags, and counts.
    """
    stays = patient.loc[patient["unittype"].isin(unit_types)].copy()
    if exclude_stay_types:
        stays = stays.loc[~stays["unitstaytype"].isin(exclude_stay_types)]
    stays["unit_start_from_hospital"] = -pd.to_numeric(stays["hospitaladmitoffset"], errors="coerce")
    year = stays.groupby("patienthealthsystemstayid")["hospitaldischargeyear"].first()
    first_year = year.groupby(stays.groupby("patienthealthsystemstayid")["uniquepid"].first()).min()
    stays["hs_year"] = stays["patienthealthsystemstayid"].map(year)
    stays["first_year"] = stays["uniquepid"].map(first_year)
    in_first_year = stays.loc[stays["hs_year"].eq(stays["first_year"])]
    n_hs_first_year = in_first_year.groupby("uniquepid")["patienthealthsystemstayid"].nunique()

    ordered = in_first_year.sort_values(
        ["uniquepid", "patienthealthsystemstayid", "unit_start_from_hospital", "unitvisitnumber"]
    )
    # With one hospitalization in the first year the choice is unique; otherwise the
    # lowest hospitalization ID is a placeholder and the patient is flagged.
    first_hs = ordered.groupby("uniquepid")["patienthealthsystemstayid"].first()
    index_rows = ordered.loc[ordered["patienthealthsystemstayid"].eq(ordered["uniquepid"].map(first_hs))]
    index = index_rows.groupby("uniquepid").head(1).set_index("uniquepid")
    tie_start = index_rows.groupby("uniquepid")["unit_start_from_hospital"].apply(
        lambda s: bool(len(s) > 1 and s.iloc[0] == s.iloc[1])
    )
    index = index.assign(
        n_hospitalizations_first_year=n_hs_first_year.reindex(index.index),
        ambiguous_hospital_order=n_hs_first_year.reindex(index.index).gt(1),
        index_visit_not_1=index["unitvisitnumber"].ne(1),
        tied_unit_start=tie_start.reindex(index.index).fillna(False).astype(bool),
    )
    counts = {
        "unit_stays_in_extract": int(len(patient)),
        "patients_in_extract": int(patient["uniquepid"].nunique()),
        "unit_stays_qualifying_icu_type": int(len(stays)),
        "patients_with_qualifying_stay": int(stays["uniquepid"].nunique()),
        "repeat_unit_stays_excluded": int(len(stays) - len(index)),
        "first_stays": int(len(index)),
        "ambiguous_hospital_order": int(index["ambiguous_hospital_order"].sum()),
        "index_visit_not_1": int(index["index_visit_not_1"].sum()),
        "tied_unit_start": int(index["tied_unit_start"].sum()),
    }
    return index.reset_index(), counts


def eligible_cohort(index: pd.DataFrame, stays_with_records: set) -> tuple[pd.DataFrame, dict]:
    """Apply the repository's six-hour eligibility to eICU index stays.

    Death time: an ``Expired`` hospital discharge is taken as death at
    ``hospitaldischargeoffset``. This is the only death time eICU records.
    """
    codes = {pid: i for i, pid in enumerate(sorted(index["uniquepid"].unique()))}
    first_stays = pd.DataFrame({
        "stay_id": index["patientunitstayid"].to_numpy(),
        "subject_id": index["uniquepid"].map(codes).to_numpy(),
        "hadm_id": index["patienthealthsystemstayid"].to_numpy(),
        "intime": ANCHOR,
        "outtime": minutes(index["unitdischargeoffset"]).to_numpy(),
    })
    expired = index["hospitaldischargestatus"].eq("Expired")
    admissions = pd.DataFrame({
        "hadm_id": index["patienthealthsystemstayid"].to_numpy(),
        "deathtime": minutes(index["hospitaldischargeoffset"].where(expired)).to_numpy(),
    }).drop_duplicates("hadm_id")
    records = pd.DataFrame({"stay_id": sorted(stays_with_records)})
    records["earliest_record"] = ANCHOR
    cohort, counts = filter_eligible_stays(first_stays, records, admissions, patients=None)
    status = cohort["stay_id"].map(index.set_index("patientunitstayid")["hospitaldischargestatus"])
    # Only 'Expired' and 'Alive' become labels. Anything else (NULL, other text) stays
    # unlabeled and is removed below; it is never coded as a survivor.
    cohort = cohort.assign(mortality=status.map({"Expired": 1, "Alive": 0}))
    counts["eligible_before_outcome"] = int(len(cohort))
    counts["excluded_unknown_outcome"] = int(cohort["mortality"].isna().sum())
    cohort = cohort.loc[cohort["mortality"].notna()].assign(mortality=lambda d: d.mortality.astype(int))
    counts["final_cohort"] = int(len(cohort))
    counts["deaths"] = int(cohort["mortality"].sum())
    return cohort, counts


def eligible_observations(rows: pd.DataFrame, cohort: pd.DataFrame, *, offset_col: str,
                          entry_col: str | None, policy: str = "entry_column",
                          source: str = "chart") -> pd.DataFrame:
    """Classify eICU rows with the repository's observation rule.

    ``policy`` sets the availability time:

    * ``entry_column``: ``entry_col`` is the documentation or result time.
    * ``observation_time``: the table has no entry time and the observation
      offset is assumed to be available immediately. This is an assumption to
      be reported, never a verified equivalence.
    * ``exclude``: no defensible availability time, so no row is eligible.
    """
    if policy not in ENTRY_POLICIES:
        raise ValueError(f"policy must be one of {ENTRY_POLICIES}")
    events = pd.DataFrame({
        "stay_id": rows["patientunitstayid"].to_numpy(),
        "charttime": minutes(rows[offset_col]).to_numpy(),
    }, index=rows.index)
    if policy == "entry_column":
        if entry_col is None:
            raise ValueError("entry_column policy needs entry_col")
        events["storetime"] = minutes(rows[entry_col]).to_numpy()
    elif policy == "observation_time":
        events["storetime"] = events["charttime"]
    else:
        events["storetime"] = pd.NaT
    extra = rows.drop(columns=[c for c in ("patientunitstayid",) if c in rows])
    events = events.join(extra)
    classified = classify_observation_events(
        events, cohort[["stay_id", "intime"]], key_col="stay_id", source=source,
    )
    classified["minute"] = classified["hours_from_admit"] * 60
    return classified


def half_hour_bin(hours_from_admit) -> np.ndarray:
    """Trajectory bin used by ``make_trajectory_features`` (12 half-hour bins)."""
    return (np.asarray(hours_from_admit, dtype=float) * 2).astype(int).clip(max=11)


def quarter_hour_step(hours_from_admit) -> np.ndarray:
    """MAFNet 15-minute step (24 steps); an event at exactly 6 h joins the last step."""
    return (np.asarray(hours_from_admit, dtype=float) * 4).astype(int).clip(max=23)


def fahrenheit_to_celsius(values) -> pd.Series:
    return (pd.to_numeric(values, errors="coerce") - 32) * 5 / 9


def numeric_or_nan(values) -> pd.Series:
    """Numeric chart value; text such as 'Unable to score due to medication' becomes NaN."""
    return pd.to_numeric(values, errors="coerce")


def age_years(values) -> pd.Series:
    """eICU stores ages above 89 as '> 89'; the MIMIC extract caps them at 90."""
    text = pd.Series(values, dtype="string").str.strip()
    return pd.to_numeric(text.replace({"> 89": "90"}), errors="coerce")


def paired_sedation_scores(nurse: pd.DataFrame) -> pd.DataFrame:
    """Keep a nurseCharting 'Sedation Score' only when the same stay and offset charts 'RASS' as the scale."""
    label = nurse["nursingchartcelltypevallabel"].eq("Sedation Scale/Score/Goal")
    rows = nurse.loc[label]
    scale = rows.loc[rows["nursingchartcelltypevalname"].eq("Sedation Scale"),
                     ["patientunitstayid", "nursingchartoffset", "nursingchartvalue"]]
    # Several scale rows at one time are kept only when they agree; conflicting scales drop the time.
    scale = scale.rename(columns={"nursingchartvalue": "scale"})
    agree = scale.groupby(["patientunitstayid", "nursingchartoffset"])["scale"].transform("nunique").eq(1)
    scale = scale.loc[agree].drop_duplicates(["patientunitstayid", "nursingchartoffset"])
    score = rows.loc[rows["nursingchartcelltypevalname"].eq("Sedation Score")]
    merged = score.merge(scale, on=["patientunitstayid", "nursingchartoffset"], how="left")
    merged["value"] = numeric_or_nan(merged["nursingchartvalue"]).where(merged["scale"].eq("RASS"))
    merged["value"] = merged["value"].where(merged["value"].between(-5, 4))
    return merged
