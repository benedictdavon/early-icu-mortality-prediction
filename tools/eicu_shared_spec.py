"""Freeze and validate shared-input spec v1 (aggregate output only; no model fitting or scoring).

Build the MIMIC lab turnaround table from training patients:
    python tools/eicu_shared_spec.py turnaround --config configs/external/eicu_shared_inputs_v1.yaml \
        --mimic-dir data --output configs/external/mimic_lab_turnaround_v1.json

Validate what the frozen config does on the eICU demo and on MIMIC training mappings:
    python tools/eicu_shared_spec.py validate --config configs/external/eicu_shared_inputs_v1.yaml \
        --demo-dir data/eicu-crd-demo-2.0.1 --mimic-dir data --output-dir docs/eicu_feasibility/spec_v1

Counts of 1-9 patients are written as "<10" and percentages built on them are blanked.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.split_manifest import load_split_manifest  # noqa: E402
from external import shared_inputs as si  # noqa: E402

MIN_CELL = 10


def small(n):
    return 0 < n < MIN_CELL


def sup(n):
    return f"<{MIN_CELL}" if small(n) else int(n)


def pct(n, d):
    return None if (not d or small(n) or small(d)) else round(100 * n / d, 1)


def revision():
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "tools", "configs", "tests"],
                               capture_output=True, text=True).stdout.strip()
        return rev + (" + uncommitted changes in src/tools/configs/tests" if dirty else "")
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# MIMIC training cohort
# ---------------------------------------------------------------------------

def mimic_training(spec, mimic_dir: Path):
    processed = mimic_dir / "processed"
    manifest, meta = load_split_manifest(processed / "split_manifest.csv")
    expected = spec["cohort"]["mimic"]["split_manifest_sha256"]
    if meta["manifest_sha256"] != expected:
        raise ValueError(f"Split manifest content hash {meta['manifest_sha256']} != frozen {expected}")
    cohort = pd.read_csv(processed / "final_cohort.csv", usecols=["subject_id", "hadm_id", "stay_id", "intime"],
                         parse_dates=["intime"])
    joined = cohort.merge(manifest, on="stay_id", how="inner", validate="one_to_one", suffixes=("", "_m"))
    checks = {
        "manifest_stays": int(len(manifest)), "cohort_stays": int(len(cohort)),
        "manifest_stays_in_cohort": int(len(joined)),
        "subject_ids_agree": bool((joined.subject_id == joined.subject_id_m).all()),
        "one_stay_per_subject": bool(not cohort.subject_id.duplicated().any()),
    }
    if not (checks["manifest_stays_in_cohort"] == len(manifest) == len(cohort) and checks["subject_ids_agree"]
            and checks["one_stay_per_subject"]):
        raise ValueError(f"Manifest and cohort disagree: {checks}")
    train = joined.loc[joined.split.eq(spec["cohort"]["mimic"]["training_split"]), ["subject_id", "hadm_id", "stay_id", "intime"]]
    checks["training_stays"] = int(len(train))
    checks["manifest_sha256"] = meta["manifest_sha256"]
    return train.reset_index(drop=True), checks


def read_filtered(path, usecols, itemids, key, keys, chunksize=5_000_000):
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        parts.append(chunk.loc[chunk.itemid.isin(itemids) & chunk[key].isin(keys)])
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# turnaround
# ---------------------------------------------------------------------------

def turnaround(args):
    spec = si.load_spec(args.config, check_table=False)
    train, checks = mimic_training(spec, args.mimic_dir)
    labs = [c for c in spec["channels"] if c["tier"] == 2]
    itemids = sorted({i for c in labs for i in c["mimic"]["itemids"]})
    d_lab = pd.read_csv(args.mimic_dir / "hosp/_d_labitems.csv", usecols=["itemid", "category"])
    category = dict(zip(d_lab.itemid, d_lab.category))
    rows = read_filtered(args.mimic_dir / "hosp/_labevents.csv",
                         ["subject_id", "hadm_id", "specimen_id", "itemid", "charttime", "storetime", "valuenum"],
                         itemids, "subject_id", set(train.subject_id))
    rows = rows.merge(train.rename(columns={"hadm_id": "index_hadm"}), on="subject_id", how="inner")
    rows["charttime"] = pd.to_datetime(rows.charttime, errors="coerce")
    rows["storetime"] = pd.to_datetime(rows.storetime, errors="coerce")
    cutoff = rows.intime + pd.Timedelta(minutes=spec["prediction"]["cutoff_minutes"])
    cfg = spec["lab_turnaround"]
    out = {"estimator": cfg["estimator"], "population": cfg["population"],
           "split_manifest_sha256": checks["manifest_sha256"], "training_stays": checks["training_stays"],
           "source_files": ["hosp/_labevents.csv", "processed/final_cohort.csv", "processed/split_manifest.csv"],
           "rules": {
               "admission": "event hadm_id null or equal to the index hadm_id",
               "draw_window": "intime <= charttime <= intime + 360 min (storetime not restricted)",
               "value": "valuenum present and inside the channel's valid range",
               "duplicates": "exact duplicates dropped; several rows per (specimen_id, itemid) keep the earliest storetime",
               "missing_storetime": "excluded and counted",
               "negative_lag": "storetime < charttime excluded and counted",
               "resolved_when": f"valid pairs >= {cfg['min_pairs']} and patients >= {cfg['min_patients']} and no pathway objection",
               "pathway_rule": " ".join(cfg["pathway_rule"].split()),
           }, "labs": {}}
    for c in labs:
        r = rows.loc[rows.itemid.isin(c["mimic"]["itemids"])]
        inwin = r.charttime.ge(r.intime) & r.charttime.le(cutoff.loc[r.index])
        r = r.loc[inwin]
        n0 = len(r)
        r = r.loc[r.hadm_id.isna() | r.hadm_id.eq(r.index_hadm)]
        n_adm = n0 - len(r)   # in-window draws attributed to another admission
        lo, hi = c["valid_range"]
        r = r.loc[r.valuenum.between(lo, hi)]
        n_before = len(r)
        r = r.drop_duplicates()
        r = r.sort_values("storetime").drop_duplicates(["specimen_id", "itemid"], keep="first")
        n_dup = n_before - len(r)
        missing = int(r.storetime.isna().sum())
        lag = (r.storetime - r.charttime).dt.total_seconds() / 60
        negative = int((lag < 0).sum())
        valid = lag.notna() & (lag >= 0)
        lagv, rv = lag[valid], r.loc[valid]
        by_cut = rv.storetime.le(cutoff.loc[rv.index])
        n_pairs, n_pat = int(len(lagv)), int(rv.subject_id.nunique())
        resolved = n_pairs >= cfg["min_pairs"] and n_pat >= cfg["min_patients"]
        objection = si.pathway_objection(spec, c, [category.get(i) for i in c["mimic"]["itemids"]])
        entry = {
            "itemids": c["mimic"]["itemids"], "mimic_categories": sorted({str(category.get(i)) for i in c["mimic"]["itemids"]}),
            "status": "resolved" if resolved and objection is None else "unresolved",
            "valid_pairs": sup(n_pairs), "patients": sup(n_pat),
            "excluded_other_admission": sup(n_adm), "excluded_duplicate_or_revision": sup(n_dup),
            "excluded_missing_storetime": sup(missing), "excluded_negative_lag": sup(negative),
        }
        if objection is not None:
            entry["unresolved_reason"] = " ".join(objection.split())
        elif not resolved:
            entry["unresolved_reason"] = "too few valid pairs or patients"
        if n_pairs >= MIN_CELL:   # reported for transparency; only 'median_minutes' is ever used
            key = "median_minutes" if entry["status"] == "resolved" else "observed_median_minutes_not_used"
            entry.update({
                key: float(np.median(lagv)),
                "p25_minutes": float(lagv.quantile(.25)), "p75_minutes": float(lagv.quantile(.75)),
                "pct_available_by_cutoff": pct(int(by_cut.sum()), n_pairs),
                "median_if_restricted_to_available_by_cutoff": float(lagv[by_cut.to_numpy()].median()),
            })
        out["labs"][c["name"]] = entry
    text = json.dumps(out, indent=2, sort_keys=True) + "\n"
    args.output.write_bytes(text.encode("utf-8"))   # LF endings so the pinned hash is platform-independent
    print(json.dumps({k: (v["status"], v.get("median_minutes"), v["valid_pairs"]) for k, v in out["labs"].items()}, indent=1))
    print("sha256", hashlib.sha256(text.encode()).hexdigest())


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

def load(demo, name, **kw):
    return pd.read_csv(demo / f"{name}.csv.gz", low_memory=False, **kw)


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.nan_to_num(np.asarray(a, dtype="float64"), nan=-9.99e99)).tobytes())
    return h.hexdigest()


def validate_spec_logic(spec):
    report = {"check_spec_problems": si.check_spec(spec)}
    excl = spec["exclusions"][0]["name"]
    bad = copy.deepcopy(spec)
    bad["channels"].append({**bad["channels"][0], "name": excl, "order": len(bad["static_channels"]) + len(bad["channels"]) + 1})
    report["excluded_input_rejected"] = bool(si.check_spec(bad))
    for p in spec["profiles"]:
        a, b = si.feature_names(spec, p), si.feature_names(spec, p)
        report[f"{p}_order_deterministic"] = a == b
        report[f"{p}_n_static"] = len(a["static"])
        report[f"{p}_n_temporal_channels"] = len(a["temporal"])
        report[f"{p}_n_tabular_columns"] = len(a["tabular"])
        report[f"{p}_channel_order"] = a["temporal"]
    return report


def eicu_part(spec, demo, crosswalk_csv):
    patient = load(demo, "patient")
    nc = load(demo, "nurseCharting")
    rc = load(demo, "respiratoryCharting")
    lab = load(demo, "lab")
    records = set()
    for name in spec["cohort"]["eicu"]["records_required_from"]:
        frame = nc if name == "nurseCharting" else load(demo, name, usecols=["patientunitstayid"])
        records |= set(frame.patientunitstayid)
    cohort, flow = si.eicu_cohort(spec, patient, records)
    _, flow_sd = si.eicu_cohort(spec, patient, records, exclude_stay_types=["stepdown/other"])
    hospital = patient.set_index("patientunitstayid").hospitalid
    n = len(cohort)
    tables = {"nurseCharting": nc, "respiratoryCharting": rc}
    chart_out = {}
    events, per_channel, used = [], {}, []
    for c in spec["channels"]:
        if c["tier"] == 1:
            ev, counts, table, classified = si.eicu_chart_events(spec, tables, cohort, c)
            chart_out.setdefault(c["group"], []).append(classified)
            used.append(pd.DataFrame({"stay_id": ev.stay_id.unique(), "table": c["group"]}))
            k = ev.stay_id.nunique()
            per_channel[c["name"]] = {"table": table, "stays_with_value": sup(k), "pct": pct(k, n),
                                      "excluded_rows": {r: sup(v) for r, v in counts.items() if r not in ("rows", "after_dedup", "eligible")},
                                      "eligible_rows": counts["eligible"]}
        else:
            ev, counts = si.eicu_lab_events(spec, lab, cohort, c, rule="two_term")
            ev_r, counts_r = si.eicu_lab_events(spec, lab, cohort, c, rule="revised_only")
            k, kr = ev.stay_id.nunique(), ev_r.stay_id.nunique()
            per_channel[c["name"]] = {
                "table": "lab", "stays_with_value": sup(k), "pct": pct(k, n),
                # A difference under 10 stays is suppressed, and the revised-only figures are withheld with it.
                "stays_revised_only": None if small(kr - k) else sup(kr),
                "pct_revised_only": None if small(kr - k) else pct(kr, n),
                "stays_lost_to_turnaround_term": sup(kr - k),
                "pct_point_change": None if small(kr - k) or pct(k, n) is None or pct(kr, n) is None
                else round(pct(k, n) - pct(kr, n), 1),
                "excluded_rows_two_term": {r: sup(v) for r, v in counts.items() if r not in ("rows", "after_dedup", "eligible")},
                "wrong_unit_rows": counts["wrong_unit"],
            }
        events.append(ev[si.EVENT_COLUMNS])
    events = pd.concat(events, ignore_index=True)
    static = si.eicu_static(cohort, spec)
    for s in static:
        k = int(static[s].notna().sum())
        per_channel[s] = {"table": "patient", "stays_with_value": sup(k), "pct": pct(k, n)}

    # Features for both profiles, built twice to check determinism (kept in memory only).
    feats = {}
    for p in spec["profiles"]:
        names = si.feature_names(spec, p)
        ev_p = events.loc[events.channel.isin(names["temporal"])]
        t1 = si.tabular_features(ev_p, static, spec, p)
        t2 = si.tabular_features(ev_p.sample(frac=1, random_state=0), static.sample(frac=1, random_state=0)
                                 .reindex(static.index), spec, p)
        v1, m1 = si.temporal_steps(ev_p, static.index, spec, p)
        v2, _ = si.temporal_steps(ev_p.iloc[::-1], static.index, spec, p)
        observed_tab = {ch: int(t1[f"{ch}__observed"].sum()) for ch in names["temporal"]}
        observed_tmp = {ch: int(m1[:, :, j].max(axis=1).sum()) for j, ch in enumerate(names["temporal"])}
        feats[p] = {
            "tabular_shape": list(t1.shape), "temporal_shape": list(v1.shape),
            "tabular_columns_match_spec": list(t1.columns) == names["tabular"],
            "deterministic_tabular": array_hash(t1.to_numpy()) == array_hash(t2.to_numpy()),
            "deterministic_temporal": array_hash(v1) == array_hash(v2),
            "same_observations_tabular_vs_temporal": observed_tab == observed_tmp,
            "excluded_inputs_present": sorted({e["name"] for e in spec["exclusions"]} & set(names["temporal"] + names["static"])),
            "column_order_sha256": hashlib.sha256("\n".join(names["tabular"]).encode()).hexdigest(),
        }

    # Coincident-entry feeds (outcome-free).
    s1cfg = spec["sensitivity"]["coincident_entry_feeds"]
    cut = spec["prediction"]["cutoff_minutes"]
    flags = si.coincident_entry_flags(chart_out, hospital, min_rows=s1cfg["min_rows"], cutoff=cut)
    pooled = si.coincident_entry_flags(
        {"nurseCharting": sum((chart_out[g] for g in ("vital", "arterial", "neuro")), []),
         "respiratoryCharting": chart_out["respiratory"]}, hospital, min_rows=s1cfg["min_rows"], cutoff=cut)
    flagged = flags.loc[flags.flagged]
    # S1 (stay level): drop a stay when any of its eligible Tier 1 observations comes from a
    # flagged (hospitalid, table) feed. Both profiles share the Tier 1 tables, so S1 is the same.
    used = pd.concat(used, ignore_index=True).drop_duplicates()
    used["hospitalid"] = used.stay_id.map(hospital)
    bad = used.merge(flagged[["hospitalid", "table"]], on=["hospitalid", "table"], how="inner")
    keep = ~cohort.stay_id.isin(set(bad.stay_id))
    hosp_level = ~cohort.stay_id.map(hospital).isin(set(flagged.hospitalid))
    sens = {p: {"rule": "stay-level", "stays_kept_in_S1": sup(int(keep.sum())),
                "pct_of_labeled_kept": pct(int(keep.sum()), n),
                **{f"stays_dropped_{g}_feed": sup(int(bad.loc[bad.table.eq(g)].stay_id.nunique())) for g in chart_out},
                "rejected_alternative_hospital_level_kept": sup(int(hosp_level.sum()))}
            for p in spec["profiles"]}
    def summarize(f):
        return {t: {"hospitals_with_rows": int((f.table == t).sum()),
                    "all_coincident": int((f.table.eq(t) & f.all_coincident).sum()),
                    "too_few_rows": int((f.table.eq(t) & f.too_few_rows & ~f.all_coincident).sum())}
                for t in sorted(f.table.unique())}
    flag_summary = {"by_channel_group (used)": summarize(flags), "by_table (pooled, comparison)": summarize(pooled)}

    # Reconcile lab coverage with the earlier crosswalk (broader 1,716-stay cohort, revised-only).
    from external.eicu_adapter import eligible_cohort, select_index_stays
    index, _ = select_index_stays(patient)
    broad, _ = eligible_cohort(index, records)
    cw = pd.read_csv(crosswalk_csv).set_index("family") if crosswalk_csv and Path(crosswalk_csv).exists() else None
    old_names = {"bilirubin_total": "bilirubin"}
    recon = {}
    for c in [c for c in spec["channels"] if c["tier"] == 2]:
        ev_b, _ = si.eicu_lab_events(spec, lab, broad, c, rule="revised_only")
        ev_b2, _ = si.eicu_lab_events(spec, lab, broad, c, rule="two_term")
        prev = None if cw is None else cw.pct_of_eligible.get(old_names.get(c["name"], c["name"]))
        recon[c["name"]] = {"crosswalk_pct_1716": prev,
                            "spec_revised_only_pct_1716": pct(ev_b.stay_id.nunique(), len(broad)),
                            "spec_two_term_pct_1716": pct(ev_b2.stay_id.nunique(), len(broad)),
                            "spec_two_term_pct_labeled_unambiguous": per_channel[c["name"]]["pct"]}
    return {"cohort_flow": {k: sup(v) if isinstance(v, int) else v for k, v in flow.items()},
            "cohort_flow_stepdown_other_removed": {k: sup(v) if isinstance(v, int) else v for k, v in flow_sd.items()},
            "labeled_denominator": n, "channels": per_channel, "features": feats,
            "coincident_entry": {"tables": flag_summary, "sensitivity_S1": sens},
            "lab_reconciliation_vs_crosswalk": recon, "broad_cohort_size": len(broad)}


def mimic_part(spec, mimic_dir, include_chart=True):
    train, checks = mimic_training(spec, mimic_dir)
    d_items = pd.read_csv(mimic_dir / "icu/_d_items.csv")
    d_lab = pd.read_csv(mimic_dir / "hosp/_d_labitems.csv")
    dictionary = {}
    for c in spec["channels"]:
        ids = c["mimic"]["itemids"]
        d = d_items if c["mimic"]["table"] == "chartevents" else d_lab
        found = d.loc[d.itemid.isin(ids)]
        dictionary[c["name"]] = {"itemids_found": int(len(found)), "itemids_expected": len(ids),
                                 "labels": sorted(found.label.astype(str).unique().tolist())}
    n = len(train)
    out = {"training_checks": checks, "dictionary": dictionary, "coverage": {}, "units": {}, "medians": {}}
    labs = [c for c in spec["channels"] if c["tier"] == 2]
    mimic_events_all = []
    lab_rows = read_filtered(mimic_dir / "hosp/_labevents.csv",
                             ["subject_id", "hadm_id", "specimen_id", "itemid", "charttime", "storetime", "valuenum", "valueuom"],
                             sorted({i for c in labs for i in c["mimic"]["itemids"]}), "subject_id", set(train.subject_id))
    for c in labs:
        r = lab_rows.loc[lab_rows.itemid.isin(c["mimic"]["itemids"])]
        unit = r.valueuom.astype("string")
        exp = c["mimic"]["unit"]
        ok = unit.isna() if exp is None else unit.eq(exp)
        out["units"][c["name"]] = {"expected": exp, "pct_rows_matching": pct(int(ok.sum()), len(r))}
        ev, counts = si.mimic_events(r.drop(columns=["valueuom"]), train, c, source="lab")
        mimic_events_all.append(ev[si.EVENT_COLUMNS])
        k = ev.stay_id.nunique()
        out["coverage"][c["name"]] = {"stays_with_value": sup(k), "pct": pct(k, n),
                                      "excluded_rows": {r: sup(v) for r, v in counts.items()}}
        if k >= MIN_CELL:
            out["medians"][c["name"]] = float(ev.groupby("stay_id").value.mean().median())
    if include_chart:
        tier1 = [c for c in spec["channels"] if c["tier"] == 1]
        chart = read_filtered(mimic_dir / "icu/_chartevents.csv",
                              ["stay_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum"],
                              sorted({i for c in tier1 for i in c["mimic"]["itemids"]}), "stay_id", set(train.stay_id))
        verbal = chart.loc[chart.itemid.eq(223900)]
        text = verbal.value.astype("string").str.strip()
        out["gcs_verbal_text_vs_valuenum"] = {
            str(k): {"valuenum": sorted(pd.Series(g).dropna().unique().tolist()), "rows": sup(int(len(g)))}
            for k, g in verbal.valuenum.groupby(text)}
        chart = chart.drop(columns=["value"])
        for c in tier1:
            ev, counts = si.mimic_events(chart, train, c, source="chart")
            mimic_events_all.append(ev[si.EVENT_COLUMNS])
            k = ev.stay_id.nunique()
            out["coverage"][c["name"]] = {"stays_with_value": sup(k), "pct": pct(k, n),
                                          "excluded_rows": {r: sup(v) for r, v in counts.items()}}
            if k >= MIN_CELL:
                out["medians"][c["name"]] = float(ev.groupby("stay_id").value.mean().median())
    if include_chart:
        static = si.mimic_static(train, pd.read_csv(mimic_dir / "processed/extracted_features.csv",
                                                     usecols=["stay_id", "age", "gender_numeric"]),
                                 pd.read_csv(mimic_dir / "hosp/_admissions.csv", usecols=["hadm_id", "admittime"]), spec)
        allev = pd.concat(mimic_events_all, ignore_index=True)
        out["features"] = {}
        for p in spec["profiles"]:
            names = si.feature_names(spec, p)
            ev_p = allev.loc[allev.channel.isin(names["temporal"])]
            t1 = si.tabular_features(ev_p, static, spec, p)
            t2 = si.tabular_features(ev_p.sample(frac=1, random_state=0), static, spec, p)
            v1, m1 = si.temporal_steps(ev_p, static.index, spec, p)
            v2, _ = si.temporal_steps(ev_p.iloc[::-1], static.index, spec, p)
            out["features"][p] = {
                "tabular_shape": list(t1.shape), "temporal_shape": list(v1.shape),
                "tabular_columns_match_spec": list(t1.columns) == names["tabular"],
                "column_order_sha256": hashlib.sha256("\n".join(names["tabular"]).encode()).hexdigest(),
                "deterministic_tabular": array_hash(t1.to_numpy()) == array_hash(t2.to_numpy()),
                "deterministic_temporal": array_hash(v1) == array_hash(v2),
                "same_observations_tabular_vs_temporal":
                    {ch: int(t1[f"{ch}__observed"].sum()) for ch in names["temporal"]}
                    == {ch: int(m1[:, :, j].max(axis=1).sum()) for j, ch in enumerate(names["temporal"])},
                "static_observed_pct": {s: pct(int(static[s].notna().sum()), n) for s in names["static"]},
            }
    feats = pd.read_csv(mimic_dir / "processed/extracted_features.csv", usecols=["stay_id", "age", "gender_numeric"])
    feats = feats.loc[feats.stay_id.isin(train.stay_id)]
    out["coverage"]["age"] = {"pct": pct(int(feats.age.notna().sum()), n), "max": float(feats.age.max())}
    out["coverage"]["sex_male"] = {"pct": pct(int(feats.gender_numeric.notna().sum()), n)}
    adm = pd.read_csv(mimic_dir / "hosp/_admissions.csv", usecols=["hadm_id", "admittime"], parse_dates=["admittime"])
    t = train.merge(adm, on="hadm_id", how="left")
    hours = ((t.intime - t.admittime).dt.total_seconds() / 3600).where(lambda s: s >= 0)
    out["coverage"]["hours_in_hospital_before_icu"] = {"pct": pct(int(hours.notna().sum()), n)}
    return out


def validate(args):
    spec = si.load_spec(args.config)
    report = {"spec": {"path": str(Path(args.config)), "sha256": spec["_sha256"],
                       "lab_table": spec["lab_turnaround"]["path"], "lab_table_sha256": spec["lab_turnaround"]["sha256"],
                       "source_revision": revision(),
                       "resolved_labs": sorted(si.turnaround_minutes(spec)),
                       "unresolved_labs": sorted(c["name"] for c in spec["channels"] if c["tier"] == 2
                                                 and c["name"] not in si.turnaround_minutes(spec))},
              "spec_logic": validate_spec_logic(spec),
              "readiness": {p: si.profile_readiness(spec, p) for p in spec["profiles"]}}
    report["spec"]["file_sha256_lf_normalized"] = {
        f: si.sha256(ROOT / f) for f in ["configs/external/eicu_shared_inputs_v1.yaml",
                                         "configs/external/mimic_lab_turnaround_v1.json",
                                         "src/external/shared_inputs.py", "src/external/eicu_adapter.py",
                                         "tools/eicu_shared_spec.py", "tests/test_shared_inputs.py",
                                         "tests/test_eicu_adapter.py"]}
    report["eicu_demo"] = eicu_part(spec, args.demo_dir, args.crosswalk)
    if args.mimic_dir:
        report["mimic_training"] = mimic_part(spec, args.mimic_dir, include_chart=not args.skip_mimic_chart)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "validation.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    e = report["eicu_demo"]
    print(json.dumps({"spec": report["spec"], "readiness": report["readiness"], "flow": e["cohort_flow"],
                      "features": e["features"], "S1": e["coincident_entry"]}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("turnaround")
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--mimic-dir", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("validate")
    v.add_argument("--config", type=Path, required=True)
    v.add_argument("--demo-dir", type=Path, required=True)
    v.add_argument("--mimic-dir", type=Path)
    v.add_argument("--skip-mimic-chart", action="store_true")
    v.add_argument("--crosswalk", type=Path, default=ROOT / "docs/eicu_feasibility/crosswalk_coverage.csv")
    v.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    turnaround(args) if args.cmd == "turnaround" else validate(args)


if __name__ == "__main__":
    main()
