"""Time-resolved bedside observations and additional six-hour assessment channels."""

import re

import pandas as pd

from .bedside_signals import CHART_ITEMS, EXAMS, clean_values
from .observation_eligibility import classify_observation_events


ASSESSMENTS = {
    224054: "braden_sensory", 224055: "braden_moisture", 224056: "braden_activity",
    224057: "braden_mobility", 224058: "braden_nutrition", 224059: "braden_friction",
    223907: "pupil_size_r", 224733: "pupil_size_l",
    223917: "motor_ru", 223918: "motor_rl", 223919: "motor_lu", 223920: "motor_ll",
    228409: "strength_la", 228410: "strength_ll", 228411: "strength_rl", 228412: "strength_ra",
    223991: "cough_effort", 223951: "cap_refill_r", 224308: "cap_refill_l",
}
ADDITIONAL_LABS = {
    50805: "carboxyhemoglobin", 50808: "ionized_calcium_bg", 50814: "methemoglobin",
    50817: "blood_gas_o2_sat", 50889: "crp", 50910: "ck", 50954: "ldh",
    50963: "ntprobnp", 50976: "total_protein", 51214: "fibrinogen", 51244: "lymphocytes_pct",
    51249: "mchc", 51250: "mcv", 51254: "monocytes_pct", 51256: "neutrophils_pct",
    52075: "neutrophils_abs", 52172: "rdw_sd",
}
SEDATIVES = {
    221385: "lorazepam", 221668: "midazolam", 221712: "ketamine", 221744: "fentanyl",
    225942: "fentanyl", 222168: "propofol", 225150: "dexmedetomidine", 229420: "dexmedetomidine",
    221555: "cisatracurium", 222062: "vecuronium", 229233: "rocuronium",
}
CHART_FIELDS = {
    220048: "rhythm", 223849: "vent_mode", 223898: "orientation",
    223902: "speech", 223985: "breathing_pattern", 223990: "breathing_effort",
    224027: "skin_temp", 224028: "skin_color", 224086: "activity_tolerance",
    224862: "edema", 225059: "medical_history", 225811: "cv_history",
    228399: "facial_droop", 228414: "speech",
}
CHART_STATES = {
    "activity_tolerance": ("tolerated well", "good", "fair", "poor"),
    "breathing_effort": ("normal", "shallow", "labored", "dyspneic"),
    "breathing_pattern": ("regular", "tachypneic", "irregular"),
    "cv_history": ("hypertension", "cad", "arrhythmias", "chf", "mi", "cva", "angina", "pvd", "pacemaker"),
    "medical_history": ("diabetes - insulin", "diabetes - oral agent", "copd", "smoker", "etoh",
                        "asthma", "anemia", "renal failure", "gi bleed", "hepatitis", "seizures",
                        "liver failure", "hemo or pd", "pancreatitis"),
    "edema": ("2 mm", "4 mm", "6 mm", "8 mm"),
    "facial_droop": ("no", "left", "right"),
    "orientation": ("oriented x3", "oriented x2", "oriented x1", "disoriented", "unable to assess"),
    "rhythm": ("sr (sinus rhythm)", "st (sinus tachycardia)", "af (atrial fibrillation)",
               "sb (sinus bradycardia)", "a paced", "av paced", "v paced",
               "1st av (first degree av block)", "a flut (atrial flutter)"),
    "skin_color": ("normal for race", "pale", "jaundiced", "flushed"),
    "skin_temp": ("warm", "cool", "hot"),
    "speech": ("normal", "intubated/trached", "dysarthric", "garbled", "aphasic"),
    "vent_mode": ("cmv/assist/autoflow", "cpap/psv", "cmv/assist", "standby"),
}

# These are ordered observations, used as separate channels. No summed clinical
# score is inferred, and unrelated states such as sedation are not ranked as coma.
REFLEX = ["absent", "impaired", "intact"]
PUPIL = ["non-reactive", "sluggish", "brisk"]
MOTOR = ["no movement", "moves on bed", "lifts/falls back", "lifts and holds", "normal strength"]
STRENGTH = ["no movement", "muscle contraction, but no movement", "movement, but not against gravity",
            "lifts against gravity, no resistance", "some resistance", "full resistance"]
ORDINAL = {
    "consciousness": ["unresponsive", "arouse to pain", "arouse to stimulation", "arouse to voice", "lethargic", "alert"],
    "pupil_left": PUPIL, "pupil_right": PUPIL, "gag_reflex": REFLEX, "cough_reflex": REFLEX,
    "follows_commands": ["no", "inconsistently", "consistently"], "cough_effort": ["weak", "strong"],
    "braden_sensory": ["completely limited", "very limited", "slight impairment", "no impairment"],
    "braden_activity": ["bedfast", "chairfast", "walks occasionally", "walks frequently"],
    "braden_mobility": ["completely immobile", "very limited", "slight limitations", "no limitations"],
    "braden_nutrition": ["very poor", "probably inadequate", "adequate", "excellent"],
    "braden_moisture": ["constantly moist", "moist", "occasionally moist", "rarely moist"],
    "braden_friction": ["problem", "potential problem", "no apparent problem"],
    **{f"motor_{limb}": MOTOR for limb in ("ru", "rl", "lu", "ll")},
    **{f"strength_{limb}": STRENGTH for limb in ("ra", "rl", "la", "ll")},
    **{f"cap_refill_{side}": ["abnormal >3 seconds", "normal <3 seconds"] for side in ("l", "r")},
}


def extract_observations(raw, cohort):
    """Private intermediate from a fixed item allowlist, independent of outcomes."""
    pieces = []
    chart_map = {**CHART_ITEMS, **ASSESSMENTS, **{k: v[0] for k, v in EXAMS.items()}}
    for file, source, key, items in (
        ("icu/_chartevents.csv", "chart", "stay_id", chart_map),
        ("hosp/_labevents.csv", "lab", "subject_id", ADDITIONAL_LABS),
    ):
        cols = [key, "hadm_id", "itemid", "charttime", "storetime", "valuenum"]
        if source == "chart":
            cols.append("value")
        for chunk in pd.read_csv(raw / file, usecols=cols, chunksize=500_000, low_memory=False):
            selected = chunk.loc[chunk.itemid.isin(items)]
            if selected.empty:
                continue
            rows = classify_observation_events(selected, cohort, key_col=key, source=source)
            rows = rows.loc[rows.exclusion_reason.isna()].copy()
            rows["variable"] = rows.itemid.map(items)
            rows["valuenum"] = clean_values(rows)
            rows["state"] = pd.NA
            if source == "chart":
                categorical = rows.itemid.isin([*ASSESSMENTS, *EXAMS, 223900])
                rows.loc[categorical, "state"] = rows.loc[categorical, "value"].astype("string").str.strip().str.lower()
            pieces.append(rows[["stay_id", "hours_from_admit", "variable", "valuenum", "state"]])
    return pd.concat(pieces, ignore_index=True)


def structured_entries(raw, cohort):
    cols = ["stay_id", "hadm_id", "itemid", "charttime", "storetime", "value"]
    parts = []
    for chunk in pd.read_csv(raw / "icu/_chartevents.csv", usecols=cols, chunksize=500_000, low_memory=False):
        subset = chunk.loc[chunk.itemid.isin(CHART_FIELDS)]
        if subset.empty:
            continue
        classified = classify_observation_events(subset, cohort, key_col="stay_id", source="chart")
        rows = classified.loc[classified.exclusion_reason.isna()].copy()
        rows["field"] = rows.itemid.map(CHART_FIELDS)
        rows["state"] = rows.value.astype("string").str.lower().str.strip()
        parts.append(rows[["stay_id", "field", "state"]].drop_duplicates())
    return pd.concat(parts, ignore_index=True).drop_duplicates()


def chart_indicators(entries, stay_ids):
    """Binary evidence of a documented structured state. Ignore all unlisted text."""
    mapping = {(field, state): "chart__" + field + "__" + re.sub(r"[^a-z0-9]+", "_", state).strip("_")
               for field, states in CHART_STATES.items() for state in states}
    tokens = [mapping.get(key) for key in zip(entries.field, entries.state)]
    present = entries.assign(token=tokens).dropna(subset=["token"]).drop_duplicates(["stay_id", "token"])
    return pd.crosstab(present.stay_id, present.token).reindex(
        index=stay_ids, columns=list(mapping.values()), fill_value=0,
    ).astype("uint8")


def sedation_starts(raw, cohort):
    """Positive-rate infusion entries with both start and documentation inside the window."""
    chunks = []
    cols = ["stay_id", "hadm_id", "starttime", "storetime", "itemid", "rate"]
    for chunk in pd.read_csv(raw / "icu/_inputevents.csv", usecols=cols, chunksize=500_000):
        subset = chunk.loc[chunk.itemid.isin(SEDATIVES) & chunk.rate.gt(0)]
        timed = classify_observation_events(subset.rename(columns={"starttime": "charttime"}),
                                            cohort, key_col="stay_id", source="chart")
        kept = timed.loc[timed.exclusion_reason.isna()].copy()
        kept["variable"] = kept.itemid.map(SEDATIVES) + "_start"
        kept["valuenum"] = 1.0
        chunks.append(kept[["stay_id", "variable", "hours_from_admit", "valuenum"]])
    return pd.concat(chunks, ignore_index=True)


def numeric_observations(rows):
    numeric = rows.loc[rows.variable.isin([*CHART_ITEMS.values(), *ADDITIONAL_LABS.values()])].copy()
    parts = [numeric]
    for name, group in rows.dropna(subset=["state"]).groupby("variable"):
        group = group.copy()
        if name in ORDINAL:
            group["valuenum"] = group.state.map({s: i for i, s in enumerate(ORDINAL[name])})
            group["variable"] = name + "_rank"
        elif name in {"pupil_size_l", "pupil_size_r"}:
            group["valuenum"] = pd.to_numeric(group.state.str.extract(r"^(\d+)\s*mm$", expand=False))
            group["valuenum"] = group.valuenum.where(group.valuenum.between(1, 10))
        elif name == "gcs_verbal":
            # Distinguish an unassessable intubated patient from a verbal response of one.
            vocabulary = ["no response-ett", "no response", "incomprehensible sounds",
                          "inappropriate words", "confused", "oriented"]
            group["valuenum"] = group.state.eq("no response-ett").where(group.state.isin(vocabulary))
            group["variable"] = "gcs_verbal_ett"
        else:
            continue
        parts.append(group)
    result = pd.concat(parts, ignore_index=True).dropna(subset=["valuenum"])
    result["valuenum"] = result.valuenum.astype("float32")
    return result[["stay_id", "variable", "hours_from_admit", "valuenum"]]


def make_trajectory_features(events):
    if not events.hours_from_admit.between(0, 6).all():
        raise ValueError("Trajectory contains observations outside the prediction window")
    timed = (events.groupby(["stay_id", "variable", "hours_from_admit"], sort=True).valuenum
             .median().rename("value").reset_index())
    # An event exactly six hours after ICU entry belongs to the final bin.
    timed["bin"] = (timed.hours_from_admit * 2).astype(int).clip(upper=11)
    sequence = timed.pivot_table(values="value", index=["stay_id", "bin"], columns="variable", aggfunc="median")
    observed = timed.groupby(["stay_id", "variable"])
    stats = observed.value.agg(["first", "last", "min", "max", "mean", "count"])
    stats["delta"] = stats["last"] - stats["first"]
    stats["last_hr"] = observed.hours_from_admit.max()
    windows = timed.assign(window=timed.bin // 4).pivot_table(
        index=["stay_id", "variable"], columns="window", values="value", aggfunc="median",
    ).reindex(columns=[0, 1, 2])
    windows.columns = ["h0_2", "h2_4", "h4_6"]
    stats = stats.join(windows)
    stats["late_minus_early"] = stats.h4_6 - stats.h0_2
    wide = stats.unstack("variable")
    existing = set(CHART_ITEMS.values())
    # Existing first/last/extrema/count are already in the frozen bedside matrix.
    basic = {"first", "last", "min", "max", "mean", "count"}
    wide = wide.loc[:, [(stat not in basic or channel not in existing) for stat, channel in wide]]
    wide.columns = [f"{'timing' if channel in existing else 'added'}__{channel}__{stat}" for stat, channel in wide]
    return wide.astype("float32"), sequence.astype("float32")
