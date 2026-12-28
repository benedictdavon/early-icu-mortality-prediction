"""External evaluation of the frozen MIMIC XGBoost bundles on eICU-CRD v2.0.

Protocol: docs/external_validation_protocol.md and configs/external/eicu_external_v2.yaml.

The pipeline is gated:

1. ``release_checks``      integrity against the release's SHA256SUMS.txt + published v2.0 facts.
2. ``separation_audit``    demo-to-full identifier audit; fails closed. Reads no outcome column.
3. ``score``               cohort (spec v2 rules, demo patients removed), shared-input builders,
                           frozen bundles, aggregate metrics with disclosure control.

``rehearse`` runs the same reader, builder and prediction path on the demo without any outcome.
Nothing here refits, tunes or recalibrates a model.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluation.calibration import calibration_intercept_slope

from . import benchmark_v2 as bm
from . import shared_inputs as si
from .eicu_adapter import ANCHOR, minutes, select_index_stays

MIN_CELL = 10
OUTCOME_COLUMNS = ("hospitaldischargestatus", "unitdischargestatus", "hospitaldischargelocation", "unitdischargelocation")
NURSE_COLS = ["patientunitstayid", "nursingchartoffset", "nursingchartentryoffset", "nursingchartcelltypevallabel",
              "nursingchartcelltypevalname", "nursingchartvalue"]
RESP_COLS = ["patientunitstayid", "respchartoffset", "respchartentryoffset", "respchartvaluelabel", "respchartvalue"]
LAB_COLS = ["patientunitstayid", "labname", "labresultoffset", "labresultrevisedoffset", "labresult", "labmeasurenamesystem"]
SEDATION_LABEL = "Sedation Scale/Score/Goal"


class GateError(RuntimeError):
    """A prerequisite failed; nothing downstream (in particular no outcome) may be read."""


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def table_path(directory, name: str) -> Path:
    d = Path(directory)
    for suffix in (".csv.gz", ".csv"):
        if (d / f"{name}{suffix}").exists():
            return d / f"{name}{suffix}"
    raise FileNotFoundError(f"{name}.csv.gz / {name}.csv not found in {d}")


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_patient(directory, *, columns=None) -> pd.DataFrame:
    """patient table as strings. Outcome columns are only read when named explicitly."""
    path = table_path(directory, "patient")
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if c not in OUTCOME_COLUMNS] if columns is None else list(columns)
    return pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=True)


def numeric_patient(patient: pd.DataFrame) -> pd.DataFrame:
    """Numeric copies of the offset/ID columns the cohort code orders and compares."""
    out = patient.copy()
    for c in ("patientunitstayid", "patienthealthsystemstayid", "hospitaladmitoffset", "unitdischargeoffset",
              "hospitaldischargeoffset", "hospitaldischargeyear", "unitvisitnumber", "hospitalid"):
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# ---------------------------------------------------------------------------
# Gate 1: release integrity and identity
# ---------------------------------------------------------------------------

def checksum_report(directory, names) -> dict:
    """Hash each required table and compare with the directory's own SHA256SUMS.txt (integrity only)."""
    d = Path(directory)
    sums_path = d / "SHA256SUMS.txt"
    if not sums_path.exists():
        return {"sha256sums_present": False, "passed": False}
    listed = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            listed[parts[1].lstrip("*").replace("\\", "/")] = parts[0].lower()
    files = {}
    for name in names:
        p = table_path(d, name)
        rel = p.relative_to(d).as_posix()
        files[rel] = {"listed": rel in listed, "matches": rel in listed and file_sha256(p) == listed[rel]}
    return {"sha256sums_present": True, "sha256sums_sha256": file_sha256(sums_path), "files": files,
            "passed": all(f["matches"] for f in files.values()),
            "meaning": "integrity against the release's own checksum file, not proof of version"}


def release_checks(full_dir, cfg: dict) -> dict:
    ds = cfg["dataset"]
    out = {"integrity": checksum_report(full_dir, ds["required_tables"])}
    p = read_patient(full_dir, columns=["patientunitstayid", "uniquepid", "hospitalid", "hospitaldischargeyear"])
    ident = ds["identity_checks"]
    years = set(pd.to_numeric(p.hospitaldischargeyear, errors="coerce").dropna().astype(int))
    facts = {"hospitals": int(p.hospitalid.nunique()), "unit_stays": int(len(p)),
             "patients": int(p.uniquepid.nunique()), "discharge_years": sorted(years),
             "duplicate_patientunitstayid": int(p.patientunitstayid.duplicated().sum())}
    checks = {"hospitals_exact": facts["hospitals"] == ident["hospitals_exact"],
              "unit_stays_more_than": facts["unit_stays"] > ident["unit_stays_more_than"],
              "patients_more_than": facts["patients"] > ident["patients_more_than"],
              "discharge_years_within": years <= set(ident["discharge_years_within"]),
              "unique_patientunitstayid": facts["duplicate_patientunitstayid"] == 0}
    out.update(facts=facts, checks=checks, passed=bool(out["integrity"]["passed"] and all(checks.values())))
    return out


# ---------------------------------------------------------------------------
# Gate 2: demo-to-full separation (fails closed)
# ---------------------------------------------------------------------------

def _same(a: pd.Series, b: pd.Series) -> pd.Series:
    """Equal by value: numbers compare numerically ("170" == "170.0"), other text exactly; missing == missing."""
    a, b = a.astype("string").str.strip(), b.astype("string").str.strip()
    na, nb = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    both_num = na.notna() & nb.notna()
    num_eq = both_num & np.isclose(na.fillna(0).to_numpy(float), nb.fillna(0).to_numpy(float), rtol=0, atol=1e-9)
    text_eq = (~both_num) & a.notna() & b.notna() & a.eq(b).fillna(False)
    return ((a.isna() & b.isna()) | num_eq | text_eq).astype(bool)


def separation_audit(demo: pd.DataFrame, full: pd.DataFrame, cfg: dict):
    """Return (report, demo_uniquepids, excluded_full_stay_ids). Never reads outcome columns.

    demo and full are patient tables read as strings without outcome columns.
    """
    sep = cfg["separation"]
    for frame in (demo, full):
        bad = set(frame.columns) & set(OUTCOME_COLUMNS)
        if bad:
            raise AssertionError(f"outcome columns must not be loaded for the audit: {sorted(bad)}")
    fields = list(sep["identity_fields"])
    key = "patientunitstayid"
    report = {"demo_unit_stays": int(len(demo)), "demo_patients": int(demo.uniquepid.nunique()),
              "demo_hospitalizations": int(demo.patienthealthsystemstayid.nunique()),
              "full_duplicate_unit_stay_ids": int(full[key].duplicated().sum())}
    f = full.drop_duplicates(key).set_index(key)
    matched_ids = demo[key][demo[key].isin(f.index)]
    report["demo_stays_matched"] = int(len(matched_ids))
    report["demo_stays_unmatched"] = int(len(demo) - len(matched_ids))
    d = demo.set_index(key).loc[matched_ids]
    g = f.loc[matched_ids]
    disagree = {}
    all_ok = pd.Series(True, index=d.index)
    for col in fields:
        if col not in d or col not in g:
            disagree[col] = "field missing"
            all_ok &= False
            continue
        same = _same(d[col], g[col])
        disagree[col] = int((~same).sum())
        all_ok &= same
    report["identity_field_disagreements"] = disagree
    report["matched_stays_with_any_disagreement"] = int((~all_ok).sum())
    report["site_field_agreement"] = {c: int(_same(d[c], g[c]).sum()) for c in sep["site_fields_reported_only"]
                                      if c in d and c in g}
    # hospitalization -> uniquepid, and demo uniquepid -> full uniquepid
    hs_full = full.groupby("patienthealthsystemstayid").uniquepid.agg(lambda s: set(s.dropna()))
    hs_demo = demo.groupby("patienthealthsystemstayid").uniquepid.agg(lambda s: set(s.dropna()))
    hs_bad = sum(1 for hs, pids in hs_demo.items() if len(pids) != 1 or hs_full.get(hs, set()) != pids)
    report["demo_hospitalizations_not_mapping_to_one_same_uniquepid"] = int(hs_bad)
    pid_map = pd.DataFrame({"demo": d.uniquepid.to_numpy(), "full": g.uniquepid.to_numpy()}).groupby("demo").full.agg(
        lambda s: set(s.dropna()))
    pid_bad = sum(1 for p, s in pid_map.items() if s != {p})
    pid_bad += int(demo.uniquepid.nunique() - len(pid_map))       # demo patients with no matched stay
    report["demo_patients_not_mapping_to_one_same_uniquepid"] = int(pid_bad)
    checks = {"all_demo_stays_found": report["demo_stays_unmatched"] == 0,
              "no_identity_disagreement": report["matched_stays_with_any_disagreement"] == 0
              and all(v == 0 for v in disagree.values()),
              "hospitalizations_map_consistently": hs_bad == 0,
              "patients_map_consistently": pid_bad == 0,
              "full_unit_stay_ids_unique": report["full_duplicate_unit_stay_ids"] == 0}
    report["checks"] = checks
    report["passed"] = bool(all(checks.values()))
    pids = set(demo.uniquepid.dropna())
    excluded = full.loc[full.uniquepid.isin(pids), key]
    report["full_stays_excluded"] = int(len(excluded))
    report["full_stays_excluded_not_in_demo"] = int((~excluded.isin(set(demo[key]))).sum())
    report["failed_checks"] = [k for k, v in checks.items() if not v]
    return report, pids, set(excluded)


# ---------------------------------------------------------------------------
# Readers (chunked, window-filtered) and event builders
# ---------------------------------------------------------------------------

def _labels(spec):
    nurse = {c["eicu"]["label"] for c in spec["channels"] if c["tier"] == 1 and c["eicu"]["table"] == "nurseCharting"}
    resp = {c["eicu"]["label"] for c in spec["channels"] if c["tier"] == 1 and c["eicu"]["table"] == "respiratoryCharting"}
    labs = {c["eicu"]["labname"] for c in spec["channels"] if c["tier"] == 2}
    return nurse | {SEDATION_LABEL}, resp, labs


def read_sources(spec: dict, directory, candidates: set, *, chunksize: int = 2_000_000):
    """One pass over each table: (tables, lab, records, read_counts).

    Keeps rows of candidate stays whose observation offset lies in [0, cutoff] and whose label
    the spec uses. ``records`` (stays with any row in the record tables) is collected before
    the window filter. Value columns are read as strings so chunk-wise type inference cannot
    change deduplication or scale pairing.
    """
    cut = spec["prediction"]["cutoff_minutes"]
    nurse_labels, resp_labels, labnames = _labels(spec)
    records_from = spec["cohort"]["eicu"]["records_required_from"]
    records, counts = set(), {}

    def scan(name, usecols, dtype, keep):
        parts, n = [], 0
        for chunk in pd.read_csv(table_path(directory, name), usecols=usecols, dtype=dtype, chunksize=chunksize):
            n += len(chunk)
            chunk = chunk.loc[chunk.patientunitstayid.isin(candidates)]
            if name in records_from:
                records.update(chunk.patientunitstayid.unique().tolist())
            if keep is not None:
                parts.append(chunk.loc[keep(chunk)])
        counts[name] = {"rows_read": int(n)}
        if keep is None:
            return None
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)
        counts[name]["rows_kept"] = int(len(out))
        return out

    win = lambda s: pd.to_numeric(s, errors="coerce").between(0, cut)
    nurse = scan("nurseCharting", NURSE_COLS, {"nursingchartvalue": str, "nursingchartcelltypevallabel": str,
                                               "nursingchartcelltypevalname": str},
                 lambda c: c.nursingchartcelltypevallabel.isin(nurse_labels) & win(c.nursingchartoffset))
    resp = scan("respiratoryCharting", RESP_COLS, {"respchartvalue": str, "respchartvaluelabel": str},
                lambda c: c.respchartvaluelabel.isin(resp_labels) & win(c.respchartoffset))
    lab = scan("lab", LAB_COLS, {"labname": str, "labmeasurenamesystem": str},
               lambda c: c.labname.isin(labnames) & win(c.labresultoffset))
    for name in records_from:
        if name not in ("nurseCharting",):
            scan(name, ["patientunitstayid"], None, None)
    return {"nurseCharting": nurse, "respiratoryCharting": resp}, lab, records, counts


def build_events(spec, tables, lab, cohort):
    """Eligible events for every v2 channel, plus classified chart frames (for S1) by channel group."""
    events, chart_out, used = [], {}, []
    for c in spec["channels"]:
        if c["tier"] == 1:
            ev, _, _, classified = si.eicu_chart_events(spec, tables, cohort, c)
            chart_out.setdefault(c["group"], []).append(classified)
            used.append(pd.DataFrame({"stay_id": ev.stay_id.unique(), "table": c["group"]}))
        else:
            ev, _ = si.eicu_lab_events(spec, lab, cohort, c, rule="two_term")
        events.append(ev[si.EVENT_COLUMNS])
    events = pd.concat(events, ignore_index=True)
    used = pd.concat(used, ignore_index=True).drop_duplicates() if used else pd.DataFrame(columns=["stay_id", "table"])
    return events, chart_out, used


def s1_keep(spec, chart_out, used, hospital: pd.Series, stay_ids) -> np.ndarray:
    """Spec v2 stay-level coincident-entry rule (outcome-free): True = stay kept in S1."""
    cfg = spec["sensitivity"]["coincident_entry_feeds"]
    flags = si.coincident_entry_flags(chart_out, hospital, min_rows=cfg["min_rows"],
                                      cutoff=spec["prediction"]["cutoff_minutes"])
    flagged = flags.loc[flags.flagged, ["hospitalid", "table"]]
    u = used.assign(hospitalid=used.stay_id.map(hospital))
    bad = set(u.merge(flagged, on=["hospitalid", "table"], how="inner").stay_id)
    return ~pd.Series(stay_ids).isin(bad).to_numpy()


def candidate_stays(spec, patient, exclude_variants=((), ("stepdown/other",))) -> set:
    """Unambiguous first-stay candidates under each cohort variant (patient table only)."""
    rules = spec["cohort"]["eicu"]
    out = set()
    for types in exclude_variants:
        index, _ = select_index_stays(patient, unit_types=set(rules["qualifying_unittype"]), exclude_stay_types=types)
        drop = np.zeros(len(index), dtype=bool)
        for flag in rules["exclude_patient_when"]:
            drop |= index[flag].to_numpy(dtype=bool)
        out |= set(index.loc[~drop, "patientunitstayid"])
    return out


def outcome_free_cohort(spec, patient, records) -> pd.DataFrame:
    """Rehearsal cohort: unambiguous first stays with records, unit stay >= 360 min, adult rule. No outcome."""
    rules = spec["cohort"]["eicu"]
    index, _ = select_index_stays(patient, unit_types=set(rules["qualifying_unittype"]))
    drop = np.zeros(len(index), dtype=bool)
    for flag in rules["exclude_patient_when"]:
        drop |= index[flag].to_numpy(dtype=bool)
    k = index.loc[~drop & index.patientunitstayid.isin(records).to_numpy()
                  & pd.to_numeric(index.unitdischargeoffset, errors="coerce").ge(spec["prediction"]["cutoff_minutes"]).to_numpy()]
    cohort = pd.DataFrame({"stay_id": k.patientunitstayid.to_numpy(), "subject_id": np.arange(len(k)),
                           "hadm_id": k.patienthealthsystemstayid.to_numpy(), "intime": ANCHOR,
                           "outtime": minutes(k.unitdischargeoffset).to_numpy(),
                           "hospitalid": k.hospitalid.to_numpy(), "age": k.age.to_numpy(), "gender": k.gender.to_numpy(),
                           "hospitaladmitoffset": k.hospitaladmitoffset.to_numpy()})
    minor = si.age_value(cohort.age).lt(rules["min_age_years"]).fillna(False).to_numpy(dtype=bool)
    return cohort.loc[~minor].sort_values("stay_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Frozen bundles
# ---------------------------------------------------------------------------

def load_bundle(entry: dict, profile: str, spec: dict, root: Path):
    """Verify every pinned file hash, the spec hash and the feature contract; return (ensemble, meta)."""
    d = Path(entry["dir"])
    d = d if d.is_absolute() else root / d
    problems = []
    for name, expected in entry["files"].items():
        if not (d / name).exists():
            problems.append(f"{name} missing")
        elif file_sha256(d / name) != expected:
            problems.append(f"{name} hash differs")
    if problems:
        raise GateError(f"bundle {d.name}: " + "; ".join(problems))
    meta = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    names = si.feature_names(spec, profile)
    excluded = {e["name"] for e in spec["exclusions"]}
    tokens = {c.split("__")[0] for c in meta["tabular_columns"]} | set(meta["temporal_channels"])
    checks = {"profile": meta["profile"] == profile, "spec_hash": meta["spec_sha256"] == spec["_sha256"],
              "tabular_columns": meta["tabular_columns"] == names["tabular"],
              "temporal_channels": meta["temporal_channels"] == names["temporal"],
              "lactate_absent": not any("lactate" in t for t in tokens),
              "excluded_inputs_absent": not (tokens & excluded)}
    if not all(checks.values()):
        raise GateError(f"bundle {d.name} contract failed: {[k for k, v in checks.items() if not v]}")
    return bm.Ensemble.load(d), {**meta, "_checks": checks, "_dir": str(d)}


def predict(ensemble, meta, inputs: bm.ProfileInputs) -> np.ndarray:
    if list(inputs.tabular.columns) != meta["tabular_columns"] or inputs.channels != meta["temporal_channels"]:
        raise GateError("inputs do not match the bundle's column contract")
    if len(set(inputs.stay_ids)) != len(inputs.stay_ids):
        raise GateError("duplicate stays in inputs")
    p = np.asarray(ensemble.predict_proba(inputs), dtype=float)
    if p.shape != (len(inputs.stay_ids),) or not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise GateError("predictions are not finite probabilities aligned to the inputs")
    return p


# ---------------------------------------------------------------------------
# Metrics, bootstrap, reliability
# ---------------------------------------------------------------------------

def external_metrics(y, p) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    out = {"n": int(len(y)), "deaths": int(y.sum()), "prevalence": float(y.mean()) if len(y) else None,
           "mean_predicted": float(p.mean()) if len(y) else None,
           "brier": float(np.mean((p - y) ** 2)) if len(y) else None}
    if len(y) == 0 or y.min() == y.max():
        out.update(ap=None, auroc=None, calibration_intercept=None, calibration_slope=None,
                   not_estimable="one outcome class (or no patients): AP, AUROC and calibration slope undefined")
        return out
    out.update(ap=float(average_precision_score(y, p)), auroc=float(roc_auc_score(y, p)),
               **calibration_intercept_slope(y, p))
    return out


def reliability_bins(y, p, *, n_bins: int = 10, min_cell: int = MIN_CELL) -> list:
    """Equal-count bins merged until each has >= min_cell deaths and >= min_cell survivors."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    if y.sum() < min_cell or (1 - y).sum() < min_cell:
        return []
    order = np.argsort(p, kind="mergesort")
    groups = [list(g) for g in np.array_split(order, min(n_bins, len(y)))]
    merged, cur = [], []
    for g in groups:
        cur += g
        if y[cur].sum() >= min_cell and (1 - y[cur]).sum() >= min_cell:
            merged.append(cur)
            cur = []
    if cur:
        if merged:
            merged[-1] += cur
        else:
            merged.append(cur)
    return [{"n": int(len(b)), "mean_predicted": float(p[b].mean()), "observed": float(y[b].mean())} for b in merged]


def bootstrap(y, preds: dict, groups, *, n_boot: int, seed: int, pairs=()) -> dict:
    """Percentile CIs per prediction and paired differences, skipping one-class resamples."""
    y = np.asarray(y).astype(int)
    idx = bm.bootstrap_indices(groups, n_boot=n_boot, seed=seed)
    fns = {"ap": average_precision_score, "auroc": roc_auc_score, "brier": lambda t, s: float(np.mean((s - t) ** 2))}
    vals = {k: {m: [] for m in fns} for k in preds}
    used = 0
    for i in idx:
        yi = y[i]
        if yi.min() == yi.max():
            continue
        used += 1
        for k, p in preds.items():
            for m, fn in fns.items():
                vals[k][m].append(fn(yi, np.asarray(p)[i]))
    ci = lambda a: [float(v) for v in np.quantile(a, [0.025, 0.975])] if len(a) else None
    out = {"n_boot": int(n_boot), "n_used": int(used), "n_skipped_one_class": int(n_boot - used), "seed": int(seed),
           "ci": {k: {m: ci(v) for m, v in d.items()} for k, d in vals.items()}, "paired": {}}
    for a, b in pairs:
        diffs = {}
        for m, fn in fns.items():
            if y.min() == y.max():
                diffs[m] = {"difference": None, "ci95": None}
                continue
            est = fn(y, np.asarray(preds[a])) - fn(y, np.asarray(preds[b]))
            d = np.asarray(vals[a][m]) - np.asarray(vals[b][m])
            diffs[m] = {"difference": float(est), "ci95": ci(d)}
        out["paired"][f"{a} - {b}"] = diffs
    return out


# ---------------------------------------------------------------------------
# Disclosure
# ---------------------------------------------------------------------------

def small(n) -> bool:
    return 0 < int(n) < MIN_CELL


def pub(n):
    return f"<{MIN_CELL}" if small(n) else int(n)


def disclose_flow(steps: list) -> list:
    """steps: [(label, remaining)] in order. Returns the published steps.

    The last step (the denominator) is always kept. Working backwards, a step is published only
    when it differs from the next published step by >= MIN_CELL, so no exclusion of 1-9 stays
    can be recovered by subtraction; skipped labels are merged into the next published step.
    """
    if not steps:
        return []
    out = [{"step": steps[-1][0], "remaining": int(steps[-1][1])}]
    for label, remaining in reversed(steps[:-1]):
        if int(remaining) - out[0]["remaining"] >= MIN_CELL and not small(remaining):
            out.insert(0, {"step": label, "remaining": int(remaining)})
        else:   # too close to the next published count: merge this step into it
            out[0]["step"] = f"{label} + {out[0]['step']}"
    # The first step (all stays) is published elsewhere too, so it is also an anchor: drop
    # published intermediate steps that sit within MIN_CELL of it.
    if out[0]["step"] != steps[0][0] and len(out) > 1:
        first = {"step": steps[0][0], "remaining": int(steps[0][1])}
        head = out[0]["step"].split(" + ", 1)
        out[0]["step"] = head[1] if len(head) > 1 else out[0]["step"]
        while len(out) > 1 and first["remaining"] - out[0]["remaining"] < MIN_CELL:
            merged = out.pop(0)["step"]
            out[0]["step"] = f"{merged} + {out[0]['step']}"
        out.insert(0, first)
    for s in out:
        if small(s["remaining"]):
            s["remaining"] = f"<{MIN_CELL}"
    return out


def restricted_publishable(base_ids, base_y, sub_ids, sub_y) -> dict:
    """Whether a restricted/alternative cohort can be published next to the base cohort."""
    b = pd.Series(np.asarray(base_y).astype(int), index=np.asarray(base_ids))
    s = pd.Series(np.asarray(sub_y).astype(int), index=np.asarray(sub_ids))
    removed, added = b.drop(s.index, errors="ignore"), s.drop(b.index, errors="ignore")
    parts = {"cohort_n": len(s), "cohort_deaths": int(s.sum()), "cohort_survivors": int((1 - s).sum()),
             "removed_n": len(removed), "removed_deaths": int(removed.sum()),
             "removed_survivors": int((1 - removed).sum()),
             "added_n": len(added), "added_deaths": int(added.sum()), "added_survivors": int((1 - added).sum())}
    ok = all(not small(v) for v in parts.values()) and parts["cohort_deaths"] >= MIN_CELL \
        and parts["cohort_survivors"] >= MIN_CELL
    return {"publishable": bool(ok)}


def safe_pct(k: int, n: int):
    return None if (not n or small(k) or small(n - k)) else round(100 * k / n, 1)


# ---------------------------------------------------------------------------
# Rounding for publication
# ---------------------------------------------------------------------------

def pub_nested(obj):
    """Apply ``pub`` to every integer count inside nested dicts/lists (booleans untouched)."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, (int, np.integer)):
        return pub(int(obj))
    if isinstance(obj, dict):
        return {k: pub_nested(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [pub_nested(v) for v in obj]
    return obj


def published_metrics(m: dict) -> dict:
    keep = ("n", "deaths", "prevalence", "ap", "auroc", "brier", "mean_predicted", "calibration_intercept",
            "calibration_slope", "not_estimable")
    out = {k: m.get(k) for k in keep if k in m}
    out["n"], out["deaths"] = pub(out["n"]), pub(out["deaths"])
    return out


def is_nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

PROFILES = ("primary", "tier1_sensitivity")


def flow_steps(n_full: int, flow: dict) -> list:
    a4 = flow["unambiguous_first_stays"] - flow["excluded_no_records"]
    a5 = a4 - flow["excluded_left_icu_before_prediction"]
    return [("A0 all unit stays", n_full),
            ("A1 demo patients removed", flow["unit_stays_in_extract"]),
            ("A2 first qualifying ICU stay per patient", flow["first_stays"]),
            ("A3 unambiguous first stay", flow["unambiguous_first_stays"]),
            ("A4 has records", a4),
            ("A5 in unit at minute 360", a5),
            ("A6 alive at minute 360", flow["eligible_before_outcome"]),
            ("A7 known outcome", flow["labeled"]),
            ("A8 adult (primary denominator)", flow["labeled_adult"])]


def _inputs_and_predictions(spec, bundles, events, static, stay_ids):
    preds, audits = {}, {}
    stay_ids = np.asarray(stay_ids)
    for p in PROFILES:
        inp = bm.build_inputs(events.loc[events.stay_id.isin(stay_ids)], static, spec, p, stay_ids)
        a = bm.input_audit(inp, spec)
        audits[p] = a
        if a["lactate_present"] or a["excluded_inputs_present"] or not (a["tabular_columns_match_spec"]
                                                                        and a["temporal_channels_match_spec"]):
            raise GateError(f"input audit failed for {p}")
        if not np.array_equal(inp.stay_ids, stay_ids):
            raise GateError("row alignment lost")
        ens, meta = bundles[p]
        preds[p] = predict(ens, meta, inp)
    return preds, audits


def score(cfg: dict, spec: dict, full_dir, demo_dir, out_dir, *, root: Path, chunksize: int = 2_000_000,
          overwrite: bool = False, mimic_coverage: dict | None = None, hashes: dict | None = None,
          n_boot: int = 1000) -> dict:
    """Score both frozen bundles on the full release.

    Raises GateError before any outcome column is read if the bundles, the demo files, the release
    or the demo-to-full separation fail.
    """
    out_dir = Path(out_dir)
    if (out_dir / "aggregate.json").exists() and not overwrite:
        raise GateError(f"{out_dir / 'aggregate.json'} exists; scoring is a single look (pass overwrite to replace)")
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = {"protocol_id": cfg["protocol_id"], "hashes": hashes or {}}

    def write_gate():
        (out_dir / "gate.json").write_text(json.dumps(gate, indent=2, default=str), encoding="utf-8")

    bundles = {p: load_bundle(cfg["bundles"][p], p, spec, root) for p in PROFILES}
    gate["bundles"] = {p: m["_checks"] for p, (_, m) in bundles.items()}
    demo_sums = checksum_report(demo_dir, ["patient"])
    gate["demo"] = {"integrity_passed": demo_sums["passed"],
                    "sha256sums_matches_protocol": demo_sums.get("sha256sums_sha256") == cfg["demo"]["sha256sums_sha256"]}
    write_gate()
    if not (gate["demo"]["integrity_passed"] and gate["demo"]["sha256sums_matches_protocol"]):
        raise GateError("demo files do not match the protocol's demo checksum file")
    gate["release"] = release_checks(full_dir, cfg)
    write_gate()
    if not gate["release"]["passed"]:
        raise GateError(f"release checks failed: {gate['release']['checks']}, "
                        f"integrity passed={gate['release']['integrity']['passed']}")
    demo, full = read_patient(demo_dir), read_patient(full_dir)
    sep, pids, excluded = separation_audit(demo, full, cfg)
    gate["separation"] = pub_nested(sep)
    write_gate()
    if not sep["passed"]:
        raise GateError(f"demo separation not established: {sep['failed_checks']}")

    # ---- outcomes are read only after every gate passed ----
    status = read_patient(full_dir, columns=["patientunitstayid", "hospitaldischargestatus"])
    patient = numeric_patient(full.merge(status, on="patientunitstayid", how="left", validate="one_to_one"))
    patient = patient.loc[~patient.uniquepid.isin(pids)].reset_index(drop=True)
    if patient.patientunitstayid.isin(pd.to_numeric(pd.Series(sorted(excluded), dtype=object))).any():
        raise AssertionError("a demo patient's stay survived the exclusion")
    cand = candidate_stays(spec, patient)
    tables, lab, records, read_counts = read_sources(spec, full_dir, cand, chunksize=chunksize)
    cohort, flow = si.eicu_cohort(spec, patient, records)
    cohort_sd, flow_sd = si.eicu_cohort(spec, patient, records, exclude_stay_types=["stepdown/other"])
    union = pd.concat([cohort, cohort_sd], ignore_index=True).drop_duplicates("stay_id").reset_index(drop=True)
    events, chart_out, used = build_events(spec, tables, lab, union)
    static = si.eicu_static(union, spec)
    stays = union.stay_id.to_numpy()
    preds, audits = _inputs_and_predictions(spec, bundles, events, static, stays)
    pidx = pd.Series(np.arange(len(stays)), index=stays)

    prim = set(cohort.stay_id)
    chart_prim = {g: [f.loc[f.stay_id.isin(prim)] for f in frames] for g, frames in chart_out.items()}
    keep = s1_keep(spec, chart_prim, used.loc[used.stay_id.isin(prim)],
                   patient.set_index("patientunitstayid").hospitalid, cohort.stay_id.to_numpy())
    cohorts = {"primary": cohort, "S1_coincident_entry": cohort.loc[keep], "stepdown_removed": cohort_sd}

    agg = {"protocol_id": cfg["protocol_id"], "hashes": hashes or {}, "label": "external evaluation of frozen bundles",
           "release": {"facts": gate["release"]["facts"], "checks": gate["release"]["checks"],
                       "sha256sums_sha256": gate["release"]["integrity"].get("sha256sums_sha256")},
           "separation": gate["separation"],
           "cohort_flow": disclose_flow(flow_steps(len(full), flow)),
           "cohort_flow_stepdown_removed": "published only as its final denominator, when the stepdown analysis is publishable",
           "input_audit": {p: {k: v for k, v in a.items() if k != "static_branch_columns"} for p, a in audits.items()},
           "read_counts": read_counts, "analyses": {}}
    rows = []
    for name, c in cohorts.items():
        y = c.mortality.to_numpy(int)
        ii = pidx.loc[c.stay_id].to_numpy()
        pp = {p: preds[p][ii] for p in PROFILES}
        entry = {"denominator": "A8" if name == "primary" else name}
        if name == "primary":
            entry["publishable"] = bool(y.sum() >= MIN_CELL and (1 - y).sum() >= MIN_CELL)
        else:
            entry.update(restricted_publishable(cohort.stay_id, cohort.mortality, c.stay_id, y))
        if entry["publishable"]:
            m = {p: external_metrics(y, pp[p]) for p in PROFILES}
            boot = bootstrap(y, pp, c.subject_id.to_numpy(), n_boot=n_boot, seed=bm.FOLD_SEED,
                             pairs=[("primary", "tier1_sensitivity")])
            entry.update(metrics={p: {**published_metrics(m[p]), "ci95": boot["ci"][p]} for p in PROFILES},
                         paired_primary_minus_tier1=boot["paired"]["primary - tier1_sensitivity"],
                         bootstrap={k: boot[k] for k in ("n_boot", "n_used", "n_skipped_one_class", "seed")},
                         reliability={p: reliability_bins(y, pp[p]) for p in PROFILES})
        else:
            entry["note"] = "not published: it, or its difference from the primary cohort, involves 1-9 patients or deaths"
        agg["analyses"][name] = entry
        rows.append(pd.DataFrame({"stay_id": c.stay_id.to_numpy(), "cohort": name, "mortality": y,
                                  **{f"p_{p}": pp[p] for p in PROFILES}}))
    if agg["analyses"]["stepdown_removed"].get("publishable"):
        agg["cohort_flow_stepdown_removed"] = [{"step": "A0-A8 with stepdown/other removed (denominator)",
                                                "remaining": pub(flow_sd["labeled_adult"])}]
    n = len(cohort)
    has = events.loc[events.stay_id.isin(prim)].groupby("channel").stay_id.nunique()
    cov = {}
    for ch in si.feature_names(spec, "primary")["temporal"]:
        cov[ch] = {"eicu": safe_pct(int(has.get(ch, 0)), n), "mimic_train": (mimic_coverage or {}).get(ch)}
    for s in static.columns:
        k = int(static.loc[static.index.isin(prim), s].notna().sum())
        cov[s] = {"eicu": safe_pct(k, n), "mimic_train": (mimic_coverage or {}).get(s)}
    agg["coverage_pct_primary_cohort"] = cov
    row_dir = out_dir / "row_level"
    row_dir.mkdir(exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(row_dir / "external_predictions.parquet", index=False)
    pd.DataFrame({"uniquepid": sorted(pids)}).to_parquet(row_dir / "demo_patients_excluded.parquet", index=False)
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str), encoding="utf-8")
    reliability_plot(agg, out_dir / "reliability.png")
    (out_dir / "results.md").write_text(results_markdown(agg), encoding="utf-8")
    return agg


def reliability_plot(agg: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [k for k, v in agg["analyses"].items() if v.get("publishable")]
    fig, axes = plt.subplots(1, max(len(names), 1), figsize=(4.2 * max(len(names), 1), 4), squeeze=False)
    for ax, name in zip(axes[0], names):
        rel = agg["analyses"][name]["reliability"]
        for p, style in zip(PROFILES, ("o-", "s--")):
            ax.plot([b["mean_predicted"] for b in rel[p]], [b["observed"] for b in rel[p]], style, label=p)
        hi = max([b[k] for p in PROFILES for b in rel[p] for k in ("mean_predicted", "observed")] + [0.1])
        ax.plot([0, hi], [0, hi], color="grey", lw=0.8)
        ax.set_title(f"{name} (n={agg['analyses'][name]['metrics']['primary']['n']})", fontsize=9)
        ax.set_xlabel("mean predicted risk")
        ax.set_ylabel("observed mortality")
        ax.legend(fontsize=7)
    fig.suptitle("Frozen MIMIC bundles on eICU: reliability (bins >= 10 deaths and >= 10 survivors)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _f(x, d=3):
    return "n/e" if is_nan(x) else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def _ci(c):
    return "n/e" if not c else f"[{c[0]:.3f}, {c[1]:.3f}]"


def results_markdown(agg: dict) -> str:
    out = ["# eICU-CRD external evaluation: frozen MIMIC XGBoost bundles", "",
           f"Protocol `{agg['protocol_id']}`. Hashes: `{json.dumps(agg.get('hashes', {}))}`.",
           "Weights, preprocessing and MIMIC calibrators are frozen; calibration is reported as observed.", "",
           "## Release identity and demo separation", "",
           f"- Release facts: `{json.dumps(agg['release']['facts'])}`; checks: `{json.dumps(agg['release']['checks'])}`; "
           f"SHA256SUMS.txt `{agg['release'].get('sha256sums_sha256')}`.",
           f"- Separation passed: {agg['separation'].get('passed')}; demo stays matched "
           f"{agg['separation'].get('demo_stays_matched')} of {agg['separation'].get('demo_unit_stays')}; "
           f"full-release stays excluded {agg['separation'].get('full_stays_excluded')} "
           f"(of which not in the demo: {agg['separation'].get('full_stays_excluded_not_in_demo')}).", "",
           "## Cohort flow", "", "| Step | Stays remaining |", "|---|---|"]
    out += [f"| {s['step']} | {s['remaining']} |" for s in agg["cohort_flow"]]
    out += ["", "## Results", "",
            "| Cohort | Bundle | n | Deaths | Prevalence | AP [95% CI] | AUROC [95% CI] | Brier | Mean predicted | Intercept | Slope |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, a in agg["analyses"].items():
        if not a.get("publishable"):
            out.append(f"| {name} | not published | {a.get('note', '')} | | | | | | | | |")
            continue
        for p in PROFILES:
            m = a["metrics"][p]
            out.append(f"| {name} | {p} | {m['n']} | {m['deaths']} | {_f(m['prevalence'])} | {_f(m['ap'])} {_ci(m['ci95']['ap'])} | "
                       f"{_f(m['auroc'])} {_ci(m['ci95']['auroc'])} | {_f(m['brier'], 4)} | {_f(m['mean_predicted'])} | "
                       f"{_f(m['calibration_intercept'])} | {_f(m['calibration_slope'])} |")
    out += ["", "## Paired lab-profile difference (primary minus tier1, same patients)", "",
            "| Cohort | dAP [95% CI] | dAUROC [95% CI] | dBrier [95% CI] |", "|---|---|---|---|"]
    for name, a in agg["analyses"].items():
        if a.get("publishable"):
            d = a["paired_primary_minus_tier1"]
            cell = lambda k: "n/e" if d[k]["difference"] is None else f"{d[k]['difference']:+.4f} {_ci(d[k]['ci95'])}"
            out.append(f"| {name} | {cell('ap')} | {cell('auroc')} | {cell('brier')} |")
    out += ["", "## Feature coverage, primary cohort (% of stays with a value by minute 360)", "",
            "| Input | eICU | MIMIC train |", "|---|---|---|"]
    out += [f"| {k} | {_f(v['eicu'], 1)} | {_f(v['mimic_train'], 1)} |" for k, v in agg["coverage_pct_primary_cohort"].items()]
    out += ["", "Reliability plot: `reliability.png`. Row-level outputs stay in `row_level/` (gitignored).", ""]
    return "\n".join(out)


def rehearse(cfg: dict, spec: dict, demo_dir, out_dir, *, root: Path, chunksize: int = 20_000) -> dict:
    """Outcome-free plumbing check on the demo through the score path's readers, builders and bundles."""
    out_dir = Path(out_dir)
    (out_dir / "row_level").mkdir(parents=True, exist_ok=True)
    sums = checksum_report(demo_dir, cfg["dataset"]["required_tables"])
    rep = {"label": "PLUMBING CHECK ONLY: demo stays, no outcome column read, not a performance estimate",
           "demo_integrity": {"all_required_tables_match": sums["passed"],
                              "sha256sums_sha256": sums.get("sha256sums_sha256"),
                              "sha256sums_matches_protocol": sums.get("sha256sums_sha256") == cfg["demo"]["sha256sums_sha256"]}}
    bundles = {p: load_bundle(cfg["bundles"][p], p, spec, root) for p in PROFILES}
    rep["bundle_checks"] = {p: m["_checks"] for p, (_, m) in bundles.items()}
    demo = read_patient(demo_dir)
    rep["outcome_columns_loaded"] = sorted(set(demo.columns) & set(OUTCOME_COLUMNS))
    patient = numeric_patient(demo)
    cand = candidate_stays(spec, patient)
    tables, lab, records, read_counts = read_sources(spec, demo_dir, cand, chunksize=chunksize)
    # Reference: whole-table in-memory reads, as in the earlier eicu-schema check.
    load = lambda n: pd.read_csv(table_path(demo_dir, n), low_memory=False)
    ref_tables = {"nurseCharting": load("nurseCharting"), "respiratoryCharting": load("respiratoryCharting")}
    ref_records = set()
    for n in spec["cohort"]["eicu"]["records_required_from"]:
        ids = ref_tables["nurseCharting"].patientunitstayid if n == "nurseCharting" else load(n).patientunitstayid
        ref_records |= set(ids)
    cohort = outcome_free_cohort(spec, patient, records)
    cohort_ref = outcome_free_cohort(spec, patient, ref_records & cand)
    header = pd.read_csv(table_path(demo_dir, "patient"), nrows=0).columns
    inferred = pd.read_csv(table_path(demo_dir, "patient"), usecols=[c for c in header if c not in OUTCOME_COLUMNS])
    rep["cohort_same_under_inferred_types"] = (
        outcome_free_cohort(spec, inferred, ref_records & cand).stay_id.tolist() == cohort.stay_id.tolist())
    ev, chart_out, used = build_events(spec, tables, lab, cohort)
    ev_ref, _, _ = build_events(spec, ref_tables, load("lab"), cohort_ref)
    srt = lambda e: e.sort_values(si.EVENT_COLUMNS).reset_index(drop=True)
    rep["chunked_reader_equals_in_memory"] = {
        "records": records == (ref_records & cand), "cohort": cohort.stay_id.tolist() == cohort_ref.stay_id.tolist(),
        "events": bool(srt(ev).equals(srt(ev_ref))), "chunksize": chunksize}
    static = si.eicu_static(cohort, spec)
    stays = cohort.stay_id.to_numpy()
    preds, audits = _inputs_and_predictions(spec, bundles, ev, static, stays)
    s1_keep(spec, chart_out, used, patient.set_index("patientunitstayid").hospitalid, stays)
    sd = outcome_free_cohort(spec, patient.loc[~patient.unitstaytype.eq("stepdown/other")], records)
    rep["prediction_path"] = {
        "stays": pub(len(stays)), "row_alignment_checked": True,
        "finite_probabilities_in_0_1": {p: bool(np.all(np.isfinite(v)) and v.min() >= 0 and v.max() <= 1)
                                        for p, v in preds.items()},
        "input_audit": {p: {k: v for k, v in a.items() if k != "static_branch_columns"} for p, a in audits.items()},
        "s1_rule_runs": True, "stepdown_cohort_builds": bool(len(sd) > 0)}
    pd.DataFrame({"stay_id": stays, **{f"p_{p}": v for p, v in preds.items()}}).to_parquet(
        out_dir / "row_level/rehearsal_predictions.parquet", index=False)
    rep["read_counts"] = {k: {kk: pub(vv) for kk, vv in v.items()} for k, v in read_counts.items()}
    return rep


def rehearse_reload(cfg: dict, spec: dict, demo_dir, out_dir, *, root: Path, chunksize: int = 20_000) -> dict:
    """Fresh-process check: rebuild from raw demo files, reload bundles, compare with saved probabilities."""
    saved = pd.read_parquet(Path(out_dir) / "row_level/rehearsal_predictions.parquet")
    patient = numeric_patient(read_patient(demo_dir))
    cand = candidate_stays(spec, patient)
    tables, lab, records, _ = read_sources(spec, demo_dir, cand, chunksize=chunksize)
    cohort = outcome_free_cohort(spec, patient, records)
    ev, _, _ = build_events(spec, tables, lab, cohort)
    bundles = {p: load_bundle(cfg["bundles"][p], p, spec, root) for p in PROFILES}
    preds, _ = _inputs_and_predictions(spec, bundles, ev, si.eicu_static(cohort, spec), cohort.stay_id.to_numpy())
    same_rows = cohort.stay_id.tolist() == saved.stay_id.tolist()
    diff = {p: float(np.max(np.abs(preds[p] - saved[f"p_{p}"].to_numpy()))) if same_rows else None for p in PROFILES}
    return {"same_rows_same_order": same_rows, "max_abs_diff": diff, "tolerance": 1e-9,
            "reproduces": bool(same_rows and all(v is not None and v <= 1e-9 for v in diff.values()))}
