"""Shared-input specification v1 for MIMIC-IV training and eICU external testing.

The frozen spec lives in ``configs/external/eicu_shared_inputs_v1.yaml``. This module
loads it, checks it, and applies its rules to event rows from either source so that
MAFNet, XGBoost and logistic regression all receive one eligible-event table per stay.
Nothing here fits a model or reads outcomes beyond the cohort label.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from feature_extraction.observation_eligibility import classify_observation_events

from .eicu_adapter import (
    eligible_cohort, eligible_observations, minutes, paired_sedation_scores, select_index_stays,
)

REPO = Path(__file__).resolve().parents[2]
SUMMARIES = ("first", "last", "min", "max", "mean")
EVENT_COLUMNS = ["stay_id", "channel", "minute", "value"]


def sha256(path) -> str:
    """SHA-256 of a text file with line endings normalized to LF (stable across Git checkouts)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ---------------------------------------------------------------------------
# Loading and checking the spec
# ---------------------------------------------------------------------------

def load_spec(path, *, check_table: bool = True) -> dict:
    path = Path(path)
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    problems = check_spec(spec)
    if problems:
        raise ValueError("Invalid shared-input spec: " + "; ".join(problems))
    spec["_path"] = str(path)
    spec["_sha256"] = sha256(path)
    table_path = REPO / spec["lab_turnaround"]["path"]
    if check_table:
        if not table_path.exists():
            raise FileNotFoundError(f"Lab turnaround table missing: {table_path}")
        if sha256(table_path) != spec["lab_turnaround"]["sha256"]:
            raise ValueError("Lab turnaround table hash does not match the frozen spec")
        spec["_turnaround"] = json.loads(table_path.read_text(encoding="utf-8"))
    return spec


def check_spec(spec: dict) -> list[str]:
    """Structural checks. Returns a list of problems (empty when valid)."""
    problems = []
    channels = spec.get("static_channels", []) + spec.get("channels", [])
    names = [c["name"] for c in channels]
    orders = [c["order"] for c in channels]
    if len(set(names)) != len(names):
        problems.append("duplicate channel names")
    if sorted(orders) != list(range(1, len(channels) + 1)):
        problems.append("channel order must be the contiguous integers 1..n")
    if orders != sorted(orders):
        problems.append("channels must be listed in order")
    excluded = {e["name"] for e in spec.get("exclusions", [])}
    clash = sorted(set(names) & excluded)
    if clash:
        problems.append(f"excluded inputs used as channels: {clash}")
    for c in spec.get("channels", []):
        lo, hi = c["valid_range"]
        if lo >= hi:
            problems.append(f"{c['name']}: empty valid range")
        if c["tier"] == 2 and c["mimic"]["table"] != "labevents":
            problems.append(f"{c['name']}: tier 2 is laboratory only")
        if c["tier"] == 1 and c["mimic"]["table"] != "chartevents":
            problems.append(f"{c['name']}: tier 1 is charted only")
    for pname, profile in spec.get("profiles", {}).items():
        unknown = sorted(set(profile["static"]) - {c["name"] for c in spec.get("static_channels", [])})
        if unknown:
            problems.append(f"profile {pname}: unknown static channels {unknown}")
        named = set(profile.get("channels", [])) | set(profile["static"])
        if named & excluded:
            problems.append(f"profile {pname}: names excluded inputs {sorted(named & excluded)}")
    return problems


def profile_channels(spec: dict, profile: str) -> list[dict]:
    """Ordered channel definitions (static first, then time-varying) for one profile."""
    p = spec["profiles"][profile]
    static = [c for c in spec["static_channels"] if c["name"] in p["static"]]
    timed = [c for c in spec["channels"] if c["tier"] in p["tiers"]]
    excluded = {e["name"] for e in spec["exclusions"]}
    chosen = sorted(static + timed, key=lambda c: c["order"])
    if {c["name"] for c in chosen} & excluded:
        raise ValueError("profile resolves to an excluded input")
    return chosen


def feature_names(spec: dict, profile: str) -> dict:
    """Deterministic tabular column order and temporal channel order for a profile."""
    chans = profile_channels(spec, profile)
    static = [c["name"] for c in chans if "tier" not in c]
    timed = [c["name"] for c in chans if "tier" in c]
    tabular = list(static) + [f"{s}__observed" for s in static]
    for name in timed:
        tabular += [f"{name}__{stat}" for stat in spec["features"]["tabular"]["summaries"]] + [f"{name}__observed"]
    return {"static": static, "temporal": timed, "tabular": tabular}


def pathway_objection(spec: dict, channel: dict, categories) -> str | None:
    """Reason a MIMIC turnaround median may not serve the eICU proxy, or None.

    categories: MIMIC d_labitems categories of the channel's items.
    """
    rejected = set(spec["lab_turnaround"].get("reject_mimic_categories_for_eicu_lab_table", []))
    hit = sorted(set(categories) & rejected)
    if hit and channel["eicu"]["table"] == "lab":
        note = channel.get("turnaround_note", "")
        return (f"pathway rule: MIMIC item category {hit} is faster than the eICU lab-table source. " + note).strip()
    return None


def mimic_static(train: pd.DataFrame, features: pd.DataFrame, admissions: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """MIMIC static channels for the given stays (index stay_id) under the frozen valid ranges."""
    rng = {c["name"]: c["valid_range"] for c in spec["static_channels"]}
    f = train[["stay_id", "hadm_id", "intime"]].merge(features[["stay_id", "age", "gender_numeric"]],
                                                     on="stay_id", how="left", validate="one_to_one")
    f = f.merge(admissions[["hadm_id", "admittime"]], on="hadm_id", how="left", validate="many_to_one")
    values = {"age": f["age"].astype(float), "sex_male": f["gender_numeric"].astype(float),
              "hours_in_hospital_before_icu": (pd.to_datetime(f["intime"]) - pd.to_datetime(f["admittime"]))
              .dt.total_seconds() / 3600}
    out = {k: v.where(v.between(*rng[k])).to_numpy() for k, v in values.items()}
    return pd.DataFrame(out, index=f.stay_id.to_numpy())


def turnaround_minutes(spec: dict) -> dict:
    """Resolved lab medians {channel: minutes}; unresolved labs are absent."""
    table = spec.get("_turnaround") or {}
    return {k: v["median_minutes"] for k, v in table.get("labs", {}).items() if v.get("status") == "resolved"}


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

def clean(channel: dict, raw, itemid=None) -> pd.Series:
    """Apply the channel's conversion and valid-value policy. Invalid -> NaN."""
    v = pd.to_numeric(pd.Series(raw), errors="coerce").astype(float).reset_index(drop=True)
    name = channel["name"]
    if name == "temperature_c" and itemid is not None:
        f = pd.Series(itemid).reset_index(drop=True).eq(223761)
        v = v.where(~f, (v - 32) * 5 / 9)
    if name == "fio2_percent":
        v = v.where(~v.between(0.2, 1), v * 100)
    if channel.get("integer"):
        v = v.where(v.eq(v.round()))
    lo, hi = channel["valid_range"]
    return v.where(v.between(lo, hi))


def age_value(raw) -> pd.Series:
    text = pd.Series(raw, dtype="string").str.strip()
    return pd.to_numeric(text.replace({"> 89": "90"}), errors="coerce")


# ---------------------------------------------------------------------------
# eICU
# ---------------------------------------------------------------------------

def eicu_cohort(spec: dict, patient: pd.DataFrame, records: set, *, exclude_stay_types=None):
    """Unambiguous eICU first-stay cohort. Returns (labeled cohort, counts)."""
    rules = spec["cohort"]["eicu"]
    types = rules["unitstaytype_excluded"] if exclude_stay_types is None else exclude_stay_types
    index, flow = select_index_stays(patient, unit_types=set(rules["qualifying_unittype"]),
                                     exclude_stay_types=tuple(types))
    drop = np.zeros(len(index), dtype=bool)
    for flag in rules["exclude_patient_when"]:
        drop |= index[flag].to_numpy(dtype=bool)
    flow["excluded_ambiguous_first_stay"] = int(drop.sum())
    flow["excluded_ambiguous_hospital_order"] = int(index["ambiguous_hospital_order"].sum())
    flow["excluded_index_visit_not_1"] = int(index["index_visit_not_1"].sum())
    flow["excluded_both_flags"] = int((index["ambiguous_hospital_order"] & index["index_visit_not_1"]).sum())
    kept = index.loc[~drop]
    flow["unambiguous_first_stays"] = int(len(kept))
    cohort, counts = eligible_cohort(kept, records)
    flow.update(counts)
    flow["labeled"] = counts["final_cohort"]
    if spec["cohort"]["eicu"]["outcome_map"] != {"Expired": 1, "Alive": 0}:
        raise ValueError("eicu_adapter.eligible_cohort implements only the frozen outcome map")
    cohort = cohort.merge(
        patient[["patientunitstayid", "hospitalid", "age", "gender", "hospitaladmitoffset"]]
        .rename(columns={"patientunitstayid": "stay_id"}), on="stay_id", how="left", validate="one_to_one")
    min_age = rules.get("min_age_years")
    if min_age is not None:
        minor = age_value(cohort["age"]).lt(min_age).fillna(False).to_numpy(dtype=bool)   # missing age is kept
        flow["excluded_recorded_age_under_min"] = int(minor.sum())
        cohort = cohort.loc[~minor].reset_index(drop=True)
        flow["labeled_adult"] = int(len(cohort))
        flow["deaths_adult"] = int(cohort["mortality"].sum())
    return cohort, flow


def eicu_lab_availability(draw, revised, median):
    """Return (available_minute, reason) under the frozen two-term proxy.

    reason is None when the row has a usable availability time. A missing median
    (unresolved lab) never gets a substitute value.
    """
    draw = pd.to_numeric(pd.Series(draw), errors="coerce").reset_index(drop=True)
    revised = pd.to_numeric(pd.Series(revised), errors="coerce").reset_index(drop=True)
    reason = pd.Series(None, index=draw.index, dtype=object)
    if median is None or not np.isfinite(median):
        return pd.Series(np.nan, index=draw.index), reason.fillna("lab_turnaround_unresolved")
    reason[draw.isna()] = "draw_missing"
    reason[reason.isna() & revised.isna()] = "revised_missing"
    reason[reason.isna() & (revised < draw)] = "revised_before_draw"
    available = np.maximum(revised, draw + float(median)).where(reason.isna())
    return available, reason


def eicu_lab_events(spec, lab, cohort, channel, *, rule="two_term"):
    """Eligible eICU lab events for one channel. rule: 'two_term' or 'revised_only'."""
    src = channel["eicu"]
    rows = lab.loc[lab.labname.eq(src["labname"]) & lab.patientunitstayid.isin(cohort.stay_id)].copy()
    counts = {"rows": int(len(rows))}
    rows = rows.drop_duplicates(["patientunitstayid", "labname", "labresultoffset", "labresultrevisedoffset", "labresult"])
    counts["after_dedup"] = int(len(rows))
    unit = rows.labmeasurenamesystem.astype("string").str.strip()
    unit_ok = unit.isna() | unit.eq("") | unit.isin(src["units"])
    counts["wrong_unit"] = int((~unit_ok).sum())
    rows = rows.loc[unit_ok.to_numpy()]
    median = turnaround_minutes(spec).get(channel["name"]) if rule == "two_term" else 0.0
    available, reason = eicu_lab_availability(rows.labresultoffset, rows.labresultrevisedoffset, median)
    draw = pd.to_numeric(rows.labresultoffset, errors="coerce").to_numpy()
    reason = reason.to_numpy(dtype=object)
    cutoff = spec["prediction"]["cutoff_minutes"]
    outside = (draw < 0) | (draw > cutoff)
    reason = np.where(pd.isna(reason) & outside, "outside_window", reason)
    reason = np.where(pd.isna(reason) & (available.to_numpy() > cutoff), "available_after_cutoff", reason)
    value = clean(channel, rows.labresult).to_numpy()
    reason = np.where(pd.isna(reason) & np.isnan(value), "invalid_value", reason)
    for r in pd.Series(reason).dropna().unique():
        counts[str(r)] = int((reason == r).sum())
    ok = pd.isna(reason)
    events = pd.DataFrame({"stay_id": rows.patientunitstayid.to_numpy()[ok], "channel": channel["name"],
                           "minute": available.to_numpy()[ok], "value": value[ok],
                           "draw_minute": draw[ok]})
    counts["eligible"] = int(len(events))
    return events, counts


def eicu_chart_events(spec, tables, cohort, channel):
    """Eligible eICU charted events for one Tier 1 channel."""
    src = channel["eicu"]
    if channel["name"] == "rass":
        nc = tables["nurseCharting"]
        rows = paired_sedation_scores(nc.loc[nc.patientunitstayid.isin(cohort.stay_id)])
        rows = rows.assign(raw=rows["value"])
        offset, entry, table = "nursingchartoffset", "nursingchartentryoffset", "nurseCharting"
    elif src["table"] == "nurseCharting":
        nc = tables["nurseCharting"]
        rows = nc.loc[nc.nursingchartcelltypevallabel.eq(src["label"]) & nc.nursingchartcelltypevalname.eq(src["name"])
                      & nc.patientunitstayid.isin(cohort.stay_id)].assign(raw=lambda d: d.nursingchartvalue)
        offset, entry, table = "nursingchartoffset", "nursingchartentryoffset", "nurseCharting"
    else:
        rc = tables["respiratoryCharting"]
        rows = rc.loc[rc.respchartvaluelabel.eq(src["label"]) & rc.patientunitstayid.isin(cohort.stay_id)] \
            .assign(raw=lambda d: d.respchartvalue)
        offset, entry, table = "respchartoffset", "respchartentryoffset", "respiratoryCharting"
    counts = {"rows": int(len(rows))}
    rows = rows.drop_duplicates(["patientunitstayid", offset, entry, "raw"])
    counts["after_dedup"] = int(len(rows))
    keep = rows[["patientunitstayid", offset, entry, "raw"]].reset_index(drop=True)
    out = eligible_observations(keep, cohort, offset_col=offset, entry_col=entry, policy="entry_column")
    out["value"] = clean(channel, out["raw"]).to_numpy()
    reason = out.exclusion_reason.copy()
    reason[reason.isna() & out["value"].isna()] = "invalid_value"
    for r in reason.dropna().unique():
        counts[str(r)] = int((reason == r).sum())
    ok = reason.isna()
    events = pd.DataFrame({"stay_id": out.stay_id[ok].to_numpy(), "channel": channel["name"],
                           "minute": out.minute[ok].to_numpy(), "value": out.value[ok].to_numpy(),
                           "entry_minute": (out.storetime[ok] - out.intime[ok]).dt.total_seconds().to_numpy() / 60})
    counts["eligible"] = int(len(events))
    return events, counts, table, out


def eicu_static(cohort, spec):
    rng = {c["name"]: c["valid_range"] for c in spec["static_channels"]}
    values = {
        "age": age_value(cohort["age"]),
        "sex_male": cohort["gender"].map({"Male": 1.0, "Female": 0.0}),
        "hours_in_hospital_before_icu": -pd.to_numeric(cohort["hospitaladmitoffset"], errors="coerce") / 60,
    }
    out = {k: v.where(v.between(*rng[k])).to_numpy() for k, v in values.items()}
    return pd.DataFrame(out, index=cohort.stay_id.to_numpy())


# ---------------------------------------------------------------------------
# MIMIC
# ---------------------------------------------------------------------------

def mimic_events(rows: pd.DataFrame, cohort: pd.DataFrame, channel: dict, *, source: str):
    """Eligible MIMIC events for one channel using the repository's observation rule.

    rows: chartevents (stay_id key) or labevents (subject_id key) with charttime,
    storetime, itemid, valuenum and hadm_id. Labs are placed at storetime.
    """
    key = "stay_id" if source == "chart" else "subject_id"
    rows = rows.loc[rows.itemid.isin(channel["mimic"]["itemids"])]
    if source == "lab":
        rows = rows.sort_values("storetime").drop_duplicates(
            [c for c in ("specimen_id", "itemid") if c in rows] if "specimen_id" in rows else None)
    classified = classify_observation_events(rows, cohort, key_col=key, source=source)
    value = clean(channel, classified["valuenum"], classified["itemid"]).to_numpy()
    reason = classified.exclusion_reason.to_numpy(dtype=object)
    reason = np.where(pd.isna(reason) & np.isnan(value), "invalid_value", reason)
    ok = pd.isna(reason)
    events = pd.DataFrame({"stay_id": classified.stay_id.to_numpy()[ok], "channel": channel["name"],
                           "minute": classified.hours_from_admit.to_numpy()[ok] * 60, "value": value[ok]})
    counts = pd.Series(reason).fillna("eligible").value_counts().to_dict()
    return events, {k: int(v) for k, v in counts.items()}


# ---------------------------------------------------------------------------
# One event table -> tabular summaries and temporal steps
# ---------------------------------------------------------------------------

def tabular_features(events: pd.DataFrame, static: pd.DataFrame, spec: dict, profile: str) -> pd.DataFrame:
    names = feature_names(spec, profile)
    summaries = tuple(spec["features"]["tabular"]["summaries"])
    stays = static.index
    timed = (events.groupby(["stay_id", "channel", "minute"], sort=True)["value"].median()
             .rename("value").reset_index())
    stats = timed.groupby(["stay_id", "channel"])["value"].agg(list(summaries)).unstack("channel")
    stats.columns = [f"{ch}__{stat}" for stat, ch in stats.columns]
    cols = {}
    for s in names["static"]:
        cols[s] = static[s].reindex(stays)
        cols[f"{s}__observed"] = cols[s].notna().astype("float32")
    stats = stats.reindex(stays)
    for ch in names["temporal"]:
        for stat in summaries:
            col = f"{ch}__{stat}"
            cols[col] = stats[col] if col in stats else pd.Series(np.nan, index=stays)
        cols[f"{ch}__observed"] = cols[f"{ch}__first"].notna().astype("float32")
    out = pd.concat(cols, axis=1)
    return out[names["tabular"]].astype("float32")


def temporal_steps(events: pd.DataFrame, stay_ids, spec: dict, profile: str):
    """(values, mask) arrays of shape (stays, n_steps, channels); last value per step."""
    cfg = spec["features"]["temporal"]
    step, n = cfg["step_minutes"], cfg["n_steps"]
    chans = feature_names(spec, profile)["temporal"]
    stay_ids = list(stay_ids)
    values = np.full((len(stay_ids), n, len(chans)), np.nan, dtype="float32")
    if len(events):
        timed = (events.groupby(["stay_id", "channel", "minute"], sort=True)["value"].median().reset_index())
        timed["step"] = (timed.minute // step).astype(int).clip(upper=n - 1)
        last = timed.sort_values("minute").groupby(["stay_id", "channel", "step"])["value"].last().reset_index()
        pos = {s: i for i, s in enumerate(stay_ids)}
        cidx = {c: j for j, c in enumerate(chans)}
        last = last.loc[last.stay_id.isin(pos) & last.channel.isin(cidx)]
        values[last.stay_id.map(pos).to_numpy(), last.step.to_numpy(), last.channel.map(cidx).to_numpy()] = last.value
    return values, (~np.isnan(values)).astype("float32")


def coincident_entry_flags(chart_outputs: dict, hospital: pd.Series, *, min_rows: int, cutoff: float) -> pd.DataFrame:
    """Per (hospitalid, key): in-window rows and whether entry always equals observation.

    chart_outputs maps a flag key (channel group or table) -> classified frames from
    eicu_chart_events. Outcome-free: uses only timestamps.
    """
    rows = []
    for table, frames in chart_outputs.items():
        df = pd.concat(frames, ignore_index=True)
        win = df.loc[df.minute.between(0, cutoff) & df.storetime.notna()]
        win = win.assign(hosp=win.stay_id.map(hospital), same=win.storetime.eq(win.charttime))
        g = win.groupby("hosp").same.agg(["size", "mean"])
        for hosp, r in g.iterrows():
            rows.append({"hospitalid": hosp, "table": table, "in_window_rows": int(r["size"]),
                         "all_coincident": bool(r["mean"] == 1.0), "too_few_rows": bool(r["size"] < min_rows)})
    out = pd.DataFrame(rows)
    out["flagged"] = out.all_coincident | out.too_few_rows
    return out


def profile_readiness(spec: dict, profile: str) -> dict:
    """Spec-level blockers for MIMIC-only training of one profile (no data needed)."""
    blockers = []
    resolved = turnaround_minutes(spec)
    labs = [c["name"] for c in profile_channels(spec, profile) if c.get("tier") == 2]
    unresolved = [name for name in labs if name not in resolved]
    if unresolved:
        blockers.append(f"lab turnaround unresolved for {unresolved}: their eICU rows are always excluded, "
                        "so the profile cannot give MIMIC and eICU the same observations")
    problems = check_spec(spec)
    blockers += problems
    return {"ready_for_mimic_training": not blockers, "blockers": blockers, "unresolved_labs": unresolved}
