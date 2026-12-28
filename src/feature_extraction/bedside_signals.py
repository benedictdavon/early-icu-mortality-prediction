"""Additional first-six-hour observations for the corrected mortality benchmark."""

from pathlib import Path

import numpy as np
import pandas as pd

from .observation_eligibility import classify_observation_events


# Keep distinct measurement methods separate. In particular, gas specimens
# are not necessarily arterial, and a set ventilator value is not an observed one.
CHART_ITEMS = {
    220739: "gcs_eye", 223900: "gcs_verbal", 223901: "gcs_motor",
    228096: "rass", 223835: "fio2_percent", 223834: "oxygen_flow",
    220339: "peep_set", 224684: "tidal_volume_set", 224685: "tidal_volume_observed",
    224687: "minute_volume", 224695: "peak_inspiratory_pressure",
    224696: "plateau_pressure", 224690: "respiratory_rate_total",
    220050: "arterial_sbp", 220051: "arterial_dbp", 220181: "cuff_map",
}
LAB_ITEMS = {
    50802: "base_excess", 50818: "blood_gas_pco2", 50820: "blood_gas_ph",
    50821: "blood_gas_po2", 50861: "alt", 50862: "albumin", 50878: "ast",
    50893: "calcium_total", 50960: "magnesium", 50970: "phosphate",
    51003: "troponin_t", 51275: "ptt", 51277: "rdw",
}
INFUSIONS = {
    221289: "epinephrine", 221653: "dobutamine", 221662: "dopamine",
    221749: "phenylephrine", 221906: "norepinephrine", 221986: "milrinone",
    222315: "vasopressin",
}
# Closed vocabularies for structured exam entries. Unmapped text is discarded.
EXAMS = {
    227121: ("pupil_right", ("brisk", "sluggish", "nonreactive", "non-reactive", "fixed")),
    227288: ("pupil_left", ("brisk", "sluggish", "nonreactive", "non-reactive", "fixed")),
    223904: ("gag_reflex", ("present", "weak", "absent", "intact")),
    223905: ("cough_reflex", ("present", "weak", "absent", "strong", "intact")),
    223910: ("follows_commands", ("yes", "no", "intermittently", "unable to assess")),
    226104: ("consciousness", ("alert", "lethargic", "obtunded", "stuporous", "comatose",
                               "unresponsive", "sedated", "arousable", "awake")),
    226732: ("oxygen_device", ("none", "nasal cannula", "high flow nasal cannula",
                               "face tent", "aerosol-cool", "non-rebreather", "bipap mask",
                               "trach mask", "endotracheal tube", "tracheostomy tube")),
}
STATIC_COLUMNS = ["age", "gender_numeric", "prior_metastatic_cancer", "prev_dx_count_total"]
CONTEXT_COLUMNS = ["first_careunit", "admission_location", "admission_type"]
KEYS = ["subject_id", "hadm_id", "stay_id"]


def admission_context(cohort, raw_dir):
    stays = pd.read_csv(raw_dir / "icu/_icustays.csv", usecols=[*KEYS, "first_careunit"])
    admissions = pd.read_csv(
        raw_dir / "hosp/_admissions.csv",
        usecols=["subject_id", "hadm_id", "admittime", "admission_location", "admission_type"],
    )
    frame = cohort.merge(stays, on=KEYS, how="left", validate="one_to_one").merge(
        admissions, on=["subject_id", "hadm_id"], how="left", validate="many_to_one",
    )
    admit = pd.to_datetime(frame["admittime"], errors="coerce")
    hours = (frame["intime"] - admit).dt.total_seconds() / 3600
    frame["hours_in_hospital_before_icu"] = hours.where(hours >= 0)
    # Exclude admission attributes if their admission time is after the decision.
    known = admit <= frame["intime"] + pd.Timedelta(hours=6)
    frame.loc[~known, ["admission_location", "admission_type"]] = np.nan
    return frame.set_index("stay_id")[[*CONTEXT_COLUMNS, "hours_in_hospital_before_icu"]]


def clean_values(rows):
    values = pd.to_numeric(rows["valuenum"], errors="coerce").copy()
    fio2 = rows["variable"].eq("fio2_percent")
    fraction = fio2 & values.between(0.2, 1)
    values.loc[fraction] *= 100
    # Zero-coded/unassessable components are missing, never a summed GCS score.
    for channel, low, high in (
        ("gcs_eye", 1, 4), ("gcs_verbal", 1, 5), ("gcs_motor", 1, 6),
        ("rass", -5, 4), ("fio2_percent", 20, 100),
    ):
        values = values.mask(rows["variable"].eq(channel) & ~values.between(low, high))
    return values.where(np.isfinite(values))


def summarize_events(rows):
    """Median at tied timestamps, then summaries over distinct observation times."""
    timed = rows.groupby(["stay_id", "variable", "event_time"], sort=True)["valuenum"].median()
    stats = timed.dropna().groupby(level=["stay_id", "variable"]).agg(
        ["first", "last", "min", "max", "mean", "count"]
    )
    wide = stats.unstack("variable")
    wide.columns = [f"{variable}__{stat}" for stat, variable in wide.columns]
    return wide


def additional_signals(cohort, raw_dir: Path, chunksize=500_000):
    parts = []
    for source, filename, key, items in (
        ("chart", "icu/_chartevents.csv", "stay_id", CHART_ITEMS),
        ("lab", "hosp/_labevents.csv", "subject_id", LAB_ITEMS),
    ):
        cols = [key, "hadm_id", "charttime", "storetime", "itemid", "valuenum"]
        for chunk in pd.read_csv(raw_dir / filename, usecols=cols, chunksize=chunksize):
            subset = chunk.loc[chunk["itemid"].isin(items) & chunk["valuenum"].notna()]
            if subset.empty:
                continue
            classified = classify_observation_events(subset, cohort, key_col=key, source=source)
            kept = classified.loc[classified["exclusion_reason"].isna()].copy()
            kept["variable"] = kept["itemid"].map(items)
            kept["valuenum"] = clean_values(kept)
            parts.append(kept[["stay_id", "variable", "availability_time", "valuenum"]])
        print(f"Finished {source} extraction", flush=True)
    if not parts:
        raise ValueError("No allowlisted bedside or lab measurements found")
    return summarize_events(pd.concat(parts).rename(columns={"availability_time": "event_time"}))


def infusion_records(cohort, raw_dir, chunksize=500_000):
    """Whether a positive-rate start was documented inside the window, by cutoff."""
    cols = ["stay_id", "hadm_id", "starttime", "storetime", "itemid", "rate"]
    seen = []
    for chunk in pd.read_csv(raw_dir / "icu/_inputevents.csv", usecols=cols, chunksize=chunksize):
        rows = chunk.loc[chunk.itemid.isin(INFUSIONS) & (chunk.rate > 0)]
        rows = rows.rename(columns={"starttime": "charttime"})
        timed = classify_observation_events(rows, cohort, key_col="stay_id", source="chart")
        seen.append(timed.loc[timed.exclusion_reason.isna(), ["stay_id", "itemid"]].drop_duplicates())
    keys = pd.concat(seen).drop_duplicates()
    flags = pd.crosstab(keys["stay_id"], keys["itemid"])
    flags = flags.reindex(index=cohort.stay_id, columns=list(INFUSIONS), fill_value=0)
    flags.columns = [f"{INFUSIONS[i]}__start_documented" for i in flags]
    return flags


def exam_records(cohort, raw_dir, chunksize=500_000):
    """Multi-hot observations: a patient can have several states in six hours."""
    mapping = {
        (item, value): f"{name}__{value.replace(' ', '_').replace('-', '_')}"
        for item, (name, levels) in EXAMS.items() for value in levels
    }
    seen = []
    cols = ["stay_id", "hadm_id", "charttime", "storetime", "itemid", "value"]
    for chunk in pd.read_csv(raw_dir / "icu/_chartevents.csv", usecols=cols, chunksize=chunksize):
        rows = chunk.loc[chunk.itemid.isin(EXAMS)].copy()
        keys = zip(rows.itemid, rows.value.astype("string").str.strip().str.lower())
        rows["finding"] = [mapping.get(k) for k in keys]
        rows = rows.dropna(subset=["finding"])
        timed = classify_observation_events(rows, cohort, key_col="stay_id", source="chart")
        seen.append(timed.loc[timed.exclusion_reason.isna(), ["stay_id", "finding"]].drop_duplicates())
    keys = pd.concat(seen).drop_duplicates()
    flags = pd.crosstab(keys.stay_id, keys.finding)
    return flags.reindex(index=cohort.stay_id, columns=sorted(set(mapping.values())), fill_value=0)
