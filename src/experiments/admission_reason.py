"""Audit structured ICU admission diagnoses and build an optional categorical block."""

from collections import Counter

import pandas as pd


DIAGNOSIS_ITEMS = (226987, 228106, 228107, 228108, 228109, 228110)
AUDIT_ITEMS = (*DIAGNOSIS_ITEMS, 220001, 225059, 225175, 226740, 226741, 226742,
               226985, 226986, 227342, 228327, 228685, 228718)
EVENT_COLUMNS = ["subject_id", "hadm_id", "stay_id", "itemid", "charttime", "storetime", "value"]
MISSING_VALUES = {"", "unknown", "unable to assess", "not applicable", "none", "other", "n/a"}


def read_chart_items(path, stay_ids, item_ids=AUDIT_ITEMS):
    """Collect only candidate records, in bounded memory, from the local chart table."""
    parts = []
    for chunk in pd.read_csv(path, usecols=EVENT_COLUMNS, chunksize=500_000, low_memory=False):
        selected = chunk.itemid.isin(item_ids) & chunk.stay_id.isin(stay_ids)
        if selected.any():
            parts.append(chunk.loc[selected])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=EVENT_COLUMNS)


def classify(rows, cohort):
    """Use the corrected observation filter and require the chart subject to match."""
    from feature_extraction.observation_eligibility import classify_observation_events

    timed = classify_observation_events(rows, cohort, key_col="stay_id", source="chart")
    subjects = timed.stay_id.map(cohort.set_index("stay_id").subject_id)
    timed.loc[timed.subject_id.ne(subjects), "exclusion_reason"] = "subject_mismatch"
    timed["charttime"] = pd.to_datetime(timed.charttime, errors="coerce")
    timed["storetime"] = pd.to_datetime(timed.storetime, errors="coerce")
    timed["value"] = timed.value.astype("string").str.strip().str.lower()
    timed.loc[timed.value.isin(MISSING_VALUES), "value"] = pd.NA
    return timed


def structured_reasons(timed, stay_ids, item_ids):
    """Use the earliest assessment per field and its latest version available at cutoff."""
    if not set(item_ids).issubset(DIAGNOSIS_ITEMS):
        raise ValueError("Only approved structured admission-diagnosis fields may be encoded")
    result = pd.DataFrame(index=pd.Index(stay_ids, name="stay_id"))
    for item in item_ids:
        rows = timed.loc[timed.itemid.eq(item) & timed.exclusion_reason.isna()]
        first_chart = rows.groupby("stay_id").charttime.transform("min")
        rows = rows.loc[rows.charttime.eq(first_chart)]
        latest_store = rows.groupby("stay_id").storetime.transform("max")
        rows = rows.loc[rows.storetime.eq(latest_store)]
        # Contradictory values at the same version time are ambiguous.
        values = rows.groupby("stay_id").value
        result[f"admission_reason_{item}"] = values.first().where(values.nunique(dropna=False).eq(1))
    return result.astype("string")


def aggregate_audit(timed, cohort, item_ids=AUDIT_ITEMS):
    """Count coverage and exclusions without emitting chart values or patient keys."""
    summary = {}
    partitions = {split: set(part.stay_id) for split, part in cohort.groupby("split")}
    for item in item_ids:
        rows = timed.loc[timed.itemid.eq(item)]
        keep = rows.loc[rows.exclusion_reason.isna() & rows.value.notna()]
        counts = Counter(rows.exclusion_reason.dropna())
        summary[str(item)] = {
            "rows": len(rows), "patients_with_rows": int(rows.stay_id.nunique()),
            "eligible_nonempty_rows": len(keep), "distinct_eligible_values": int(keep.value.nunique()),
            "excluded_rows": dict(counts),
            "eligible_patients": {split: len(ids.intersection(keep.stay_id)) for split, ids in partitions.items()},
            "eligible_chart_hours_range": (
                [float(keep.hours_from_admit.min()), float(keep.hours_from_admit.max())] if len(keep) else None
            ),
            "eligible_store_hours_range": (
                [float(t) for t in ((keep.storetime - keep.intime).dt.total_seconds() / 3600).agg(["min", "max"])]
                if len(keep) else None
            ),
        }
    return summary


def local_sample_audit(timed):
    """Summarize a fixed development sample without reporting chart content or keys."""
    result = {}
    for item in (220001, 225059, 225175, 227342):
        rows = timed.loc[timed.itemid.eq(item)]
        subset = rows.loc[rows.exclusion_reason.eq("missing_storetime") if item == 220001
                          else rows.exclusion_reason.isna()]
        sample = subset.sample(min(20, len(subset)), random_state=173)
        result[str(item)] = {
            "sampled": len(sample),
            "missing_storage": int(sample.storetime.isna().sum()),
            "binary_or_checkbox": int(sample.value.str.fullmatch(
                r"(yes|no|done|checked|not done|on|off|0|1)", na=False,
            ).sum()),
        }
    return result
