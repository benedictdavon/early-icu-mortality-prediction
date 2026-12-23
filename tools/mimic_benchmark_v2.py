"""MIMIC-only benchmark under shared-input spec v2 (protocol: docs/shared_input_benchmark_protocol.md).

Subcommands (run in this order; every output is local under results/mimic_benchmark_v2/, gitignored):

    check-spec      spec v2 logic, readiness, v1 hashes unchanged, protocol hash
    build-inputs    eligible-event table + static values for train and validation stays (no test stays)
    run-oof         --model {logistic,xgboost,mafnet} --profile {primary,tier1_sensitivity}
    latency         single-patient CPU latency of the outer-fold-1 ensembles (one thread everywhere)
    analyze         OOF metrics, paired bootstrap comparisons, seed variation, decision
    refit           --model M: final refit on the training split, development check on validation, bundles
    verify-bundles  reload each bundle in this (fresh) process and compare with its saved probabilities
    eicu-schema     outcome-free eICU demo check: feature names, order and shapes; bundle accepts inputs

Only aggregate values are printed or written to JSON summaries. Row-level files (event cache,
OOF probabilities, bundles) stay in the gitignored results directory.
"""

from __future__ import annotations

import os
import sys

if len(sys.argv) > 1 and sys.argv[1] in ("latency", "verify-bundles"):
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.split_manifest import load_split_manifest  # noqa: E402
from external import benchmark_v2 as bm  # noqa: E402
from external import shared_inputs as si  # noqa: E402

SPEC = ROOT / "configs/external/eicu_shared_inputs_v2.yaml"
PROTOCOL = ROOT / "docs/shared_input_benchmark_protocol.md"
# Re-pinned 2026-12-23 after a link-only edit. Hash at freezing: 9c3eb216…, in commit 89b50b6.
PROTOCOL_SHA256 = "ede856ddf45dba04c5ad3c0b6779e720d15936e466e4f04b9a65acc0f2286986"
OUT = ROOT / "results/mimic_benchmark_v2"
CACHE = OUT / "cache"
MODELS = ("logistic", "xgboost", "mafnet")
PROFILES = ("primary", "tier1_sensitivity")
V1_HASHES = {   # recorded in docs/methods/shared_input_spec.md; v1 must stay byte-identical (LF-normalized)
    "configs/external/eicu_shared_inputs_v1.yaml": "6841dc36233aee73e17f95cc80f645d9a81550f0fd41e5cf295ff1cb0efee2e5",
    "configs/external/mimic_lab_turnaround_v1.json": "053bd896717969faf7427625dd4b0125faeb72334adab115680c2fa520b56fd8",
}
EXPECTED = {"train": (9990, 1816), "validation": (3330, 605)}


def jdump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                    encoding="utf-8")


def revision():
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "tools", "configs", "tests"],
                               capture_output=True, text=True).stdout.strip()
        return rev + (" + uncommitted changes in src/tools/configs/tests" if dirty else "")
    except Exception:
        return "unknown"


def load_spec_checked():
    if si.sha256(PROTOCOL) != PROTOCOL_SHA256:
        raise SystemExit("docs/shared_input_benchmark_protocol.md changed after it was frozen; refusing to run")
    return si.load_spec(SPEC)


def provenance(spec):
    return {"spec": str(SPEC.relative_to(ROOT)), "spec_sha256": spec["_sha256"],
            "lab_table_sha256": spec["lab_turnaround"]["sha256"], "protocol_sha256": PROTOCOL_SHA256,
            "split_manifest_sha256": spec["cohort"]["mimic"]["split_manifest_sha256"], "source_revision": revision()}


# ---------------------------------------------------------------------------
# check-spec
# ---------------------------------------------------------------------------

def check_spec(args):
    if args.config is not None and Path(args.config).resolve() != SPEC.resolve():
        raise SystemExit(f"this benchmark is frozen to {SPEC.relative_to(ROOT)}")
    spec = load_spec_checked()
    out = {"provenance": provenance(spec), "check_spec_problems": si.check_spec(spec),
           "v1_files_unchanged": {f: si.sha256(ROOT / f) == h for f, h in V1_HASHES.items()},
           "v2_supersedes_v1_hash_matches": spec["supersedes"]["sha256"] == V1_HASHES["configs/external/eicu_shared_inputs_v1.yaml"],
           "profiles": {}}
    for p in PROFILES:
        n = si.feature_names(spec, p)
        out["profiles"][p] = {"n_static": len(n["static"]), "n_temporal_channels": len(n["temporal"]),
                              "n_tabular_columns": len(n["tabular"]), "channel_order": n["temporal"],
                              "lactate_absent": not any("lactate" in c for c in n["tabular"] + n["temporal"]),
                              "readiness": si.profile_readiness(spec, p)}
    jdump(out, OUT / "check_spec.json")
    print(json.dumps({k: v for k, v in out.items() if k != "profiles"}, indent=1))
    print({p: (v["n_tabular_columns"], v["n_temporal_channels"], v["lactate_absent"],
               v["readiness"]["ready_for_mimic_training"]) for p, v in out["profiles"].items()})


# ---------------------------------------------------------------------------
# build-inputs
# ---------------------------------------------------------------------------

def read_filtered(path, usecols, itemids, key, keys, chunksize=5_000_000):
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        parts.append(chunk.loc[chunk.itemid.isin(itemids) & chunk[key].isin(keys)])
    return pd.concat(parts, ignore_index=True)


def development_cohort(spec, mimic_dir: Path):
    """Train + validation stays with labels. The test split never enters the returned frame."""
    processed = mimic_dir / "processed"
    manifest, meta = load_split_manifest(processed / "split_manifest.csv")
    if meta["manifest_sha256"] != spec["cohort"]["mimic"]["split_manifest_sha256"]:
        raise SystemExit("split manifest hash differs from the frozen spec")
    manifest = manifest.loc[manifest.split.isin(["train", "validation"])]
    cohort = pd.read_csv(processed / "final_cohort.csv", usecols=["subject_id", "hadm_id", "stay_id", "intime"],
                         parse_dates=["intime"])
    cohort = cohort.merge(manifest[["stay_id", "subject_id", "split"]], on="stay_id", how="inner",
                          validate="one_to_one", suffixes=("", "_m"))
    if not (cohort.subject_id == cohort.subject_id_m).all() or cohort.subject_id.duplicated().any():
        raise SystemExit("manifest and cohort disagree on subjects")
    adm = pd.read_csv(mimic_dir / "hosp/_admissions.csv", usecols=["hadm_id", "admittime", "hospital_expire_flag"])
    cohort = cohort.drop(columns="subject_id_m").merge(adm[["hadm_id", "hospital_expire_flag"]], on="hadm_id",
                                                       how="left", validate="many_to_one")
    cohort = cohort.rename(columns={"hospital_expire_flag": "mortality"}).sort_values("stay_id").reset_index(drop=True)
    checks = {}
    for split, (n, deaths) in EXPECTED.items():
        part = cohort.loc[cohort.split.eq(split)]
        checks[split] = {"stays": int(len(part)), "deaths": int(part.mortality.sum()),
                         "matches_manifest": bool(len(part) == n and part.mortality.sum() == deaths
                                                  and part.mortality.notna().all())}
        if not checks[split]["matches_manifest"]:
            raise SystemExit(f"label reconciliation failed: {checks[split]}")
    checks["test_stays_in_frame"] = int(cohort.split.eq("test").sum())
    assert checks["test_stays_in_frame"] == 0
    return cohort, adm, checks, meta


def build_inputs_cmd(args):
    spec = load_spec_checked()
    t0 = time.time()
    cohort, adm, checks, _ = development_cohort(spec, args.mimic_dir)
    key = cohort[["subject_id", "hadm_id", "stay_id", "intime"]]
    labs = [c for c in spec["channels"] if c["tier"] == 2]
    tier1 = [c for c in spec["channels"] if c["tier"] == 1]
    events, counts = [], {}
    lab_rows = read_filtered(args.mimic_dir / "hosp/_labevents.csv",
                             ["subject_id", "hadm_id", "specimen_id", "itemid", "charttime", "storetime", "valuenum"],
                             sorted({i for c in labs for i in c["mimic"]["itemids"]}), "subject_id", set(cohort.subject_id))
    for c in labs:
        ev, cnt = si.mimic_events(lab_rows, key, c, source="lab")
        events.append(ev[si.EVENT_COLUMNS])
        counts[c["name"]] = cnt
    del lab_rows
    chart = read_filtered(args.mimic_dir / "icu/_chartevents.csv",
                          ["stay_id", "hadm_id", "itemid", "charttime", "storetime", "valuenum"],
                          sorted({i for c in tier1 for i in c["mimic"]["itemids"]}), "stay_id", set(cohort.stay_id))
    for c in tier1:
        ev, cnt = si.mimic_events(chart, key, c, source="chart")
        events.append(ev[si.EVENT_COLUMNS])
        counts[c["name"]] = cnt
    del chart
    events = pd.concat(events, ignore_index=True)
    feats = pd.read_csv(args.mimic_dir / "processed/extracted_features.csv", usecols=["stay_id", "age", "gender_numeric"])
    static = si.mimic_static(cohort, feats, adm[["hadm_id", "admittime"]], spec)
    CACHE.mkdir(parents=True, exist_ok=True)
    events.to_parquet(CACHE / "events.parquet", index=False)
    static.rename_axis("stay_id").reset_index().to_parquet(CACHE / "static.parquet", index=False)
    cohort[["subject_id", "stay_id", "split", "mortality"]].to_parquet(CACHE / "cohort.parquet", index=False)
    channels = sorted(events.channel.unique())
    audit = {"provenance": provenance(spec), "label_checks": checks, "n_event_rows": int(len(events)),
             "channels_present": channels, "lactate_rows": int(events.channel.eq("lactate").sum()),
             "stays_with_any_event": int(events.stay_id.nunique()),
             "events_outside_window": int((~events.minute.between(0, spec["prediction"]["cutoff_minutes"])).sum()),
             "row_counts_by_channel": {k: {r: int(v) for r, v in d.items()} for k, d in counts.items()},
             "seconds": round(time.time() - t0, 1)}
    jdump(audit, OUT / "build_inputs.json")
    print(json.dumps({k: audit[k] for k in ("label_checks", "n_event_rows", "lactate_rows", "events_outside_window",
                                            "stays_with_any_event", "seconds")}, indent=1))


def load_cache(split=None):
    events = pd.read_parquet(CACHE / "events.parquet")
    static = pd.read_parquet(CACHE / "static.parquet").set_index("stay_id")
    cohort = pd.read_parquet(CACHE / "cohort.parquet").sort_values("stay_id").reset_index(drop=True)
    if cohort.split.eq("test").any():
        raise SystemExit("test stays found in the cache")
    if split is not None:
        cohort = cohort.loc[cohort.split.eq(split)].reset_index(drop=True)
        events = events.loc[events.stay_id.isin(cohort.stay_id)]
    return events, static, cohort


# ---------------------------------------------------------------------------
# run-oof
# ---------------------------------------------------------------------------

def make_recipe(model, seed, device):
    if model == "logistic":
        return bm.LogisticRecipe()
    if model == "xgboost":
        return bm.XGBoostRecipe(seed, n_jobs=8)
    return bm.MAFNetRecipe(seed, device=device)


def run_oof(args):
    spec = load_spec_checked()
    events, static, cohort = load_cache("train")
    y, groups, stays = cohort.mortality.to_numpy(int), cohort.subject_id.to_numpy(), cohort.stay_id.to_numpy()
    inputs = bm.build_inputs(events, static, spec, args.profile, stays)
    audit = bm.input_audit(inputs, spec)
    if not (audit["tabular_columns_match_spec"] and audit["temporal_channels_match_spec"] and not audit["lactate_present"]
            and not audit["excluded_inputs_present"] and audit["mask_equals_nonmissing"]
            and audit["same_observations_tabular_vs_temporal"]):
        raise SystemExit(f"input audit failed: {audit}")
    fold = bm.outer_folds(y, groups)
    seeds = bm.seeds_for(args.model)
    oof = {s: np.full(len(y), np.nan) for s in seeds}
    record = {"provenance": provenance(spec), "model": args.model, "profile": args.profile, "seeds": list(seeds),
              "input_audit": audit, "outer_fold_assignment_sha256": bm.index_hash(stays, fold), "folds": []}
    for k in range(bm.N_OUTER):
        held, side = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        fit, cal = bm.inner_split(side, y, groups, seed=bm.FOLD_SEED + k)
        sizes = bm.assert_disjoint(groups, fit=fit, calibration=cal, held_out=held)
        assert set(fit) | set(cal) == set(side)
        fr = {"fold": k, "sizes": sizes, "held_out_deaths": int(y[held].sum()),
              "fit_calibration_assignment_sha256": bm.index_hash(stays[side], np.isin(side, cal)), "seeds": []}
        members = []
        for s in seeds:
            t0 = time.time()
            r = make_recipe(args.model, s, args.device).fit(inputs.subset(fit), y[fit], groups[fit],
                                                            inputs.subset(cal), y[cal])
            secs = time.time() - t0
            if not np.isnan(oof[s][held]).all():
                raise AssertionError("a patient received two predictions")
            oof[s][held] = r.predict_proba(inputs.subset(held))
            fr["seeds"].append({"seed": s, "fit_seconds": round(secs, 1), **r.info()})
            members.append(r)
            print(f"{args.model}/{args.profile} fold {k} seed {s}: {secs:.0f}s", flush=True)
        if k == 0:
            bm.Ensemble(members).save(OUT / "oof/fold1_models" / f"{args.model}_{args.profile}")
        record["folds"].append(fr)
    assert all(np.isfinite(v).all() for v in oof.values()), "every patient needs one OOF prediction per seed"
    d = OUT / "oof"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{args.model}_{args.profile}.npz", stay_id=stays, fold=fold, **{f"seed{s}": v for s, v in oof.items()})
    record["one_prediction_per_patient_per_seed"] = True
    jdump(record, d / f"{args.model}_{args.profile}.json")
    print(f"done {args.model}/{args.profile}")


# ---------------------------------------------------------------------------
# latency
# ---------------------------------------------------------------------------

def per_patient(events, static, stays):
    groups = dict(tuple(events.groupby("stay_id", sort=False)))
    empty = events.iloc[:0]
    return [(s, groups.get(s, empty), static.loc[[s]]) for s in stays]


def latency(args):
    import torch
    torch.set_num_threads(1)
    spec = load_spec_checked()
    events, static, cohort = load_cache("train")
    rng = np.random.default_rng(bm.FOLD_SEED)
    stays = rng.choice(cohort.stay_id.to_numpy(), args.warmup + args.n, replace=False)
    prepared = per_patient(events.loc[events.stay_id.isin(stays)], static, stays)
    out = {"provenance": provenance(spec), "threads": 1, "machine": platform.processor() or platform.machine(),
           "python": platform.python_version(), "torch_threads": torch.get_num_threads(),
           "warmup_patients": args.warmup, "timed_patients": args.n,
           "env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
           "path": "eligible event rows + raw static values -> spec builders -> preprocessing -> calibrated seed-ensemble probability",
           "fitted_objects": "outer fold 1"}
    for model in MODELS:
        out[model] = {}
        for p in PROFILES:
            d = OUT / "oof/fold1_models" / f"{model}_{p}"
            if not d.exists():
                continue
            ens = bm.Ensemble.load(d)
            for m in ens.members:
                if hasattr(m, "set_threads"):
                    m.set_threads(1)
            feat, mod, probs = [], [], []
            for i, (s, ev, st) in enumerate(prepared):
                t0 = time.perf_counter()
                inp = bm.build_inputs(ev, st, spec, p, [s])
                t1 = time.perf_counter()
                prob = ens.predict_proba(inp)[0]
                t2 = time.perf_counter()
                if i >= args.warmup:
                    feat.append(t1 - t0)
                    mod.append(t2 - t1)
                    probs.append(prob)
            batch = ens.predict_proba(bm.build_inputs(events.loc[events.stay_id.isin(stays[args.warmup:])], static,
                                                      spec, p, stays[args.warmup:]))
            q = lambda a: {"median": float(np.median(a) * 1000), "p95": float(np.quantile(a, 0.95) * 1000)}
            out[model][p] = {"end_to_end_ms": q(np.add(feat, mod)), "feature_build_ms": q(feat), "model_ms": q(mod),
                             "n_seed_members": len(ens.members),
                             "single_patient_equals_batch_max_abs_diff": float(np.max(np.abs(np.array(probs) - batch)))}
            print(model, p, out[model][p]["end_to_end_ms"], flush=True)
    jdump(out, OUT / "latency.json")


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------

def analyze(args):
    spec = load_spec_checked()
    _, _, cohort = load_cache("train")
    y, groups, stays = cohort.mortality.to_numpy(int), cohort.subject_id.to_numpy(), cohort.stay_id.to_numpy()
    preds, results, seed_var, per_fold, fold_hashes = {}, {}, {}, {}, set()
    for m in MODELS:
        results[m], seed_var[m], per_fold[m] = {}, {}, {}
        for p in PROFILES:
            z = np.load(OUT / "oof" / f"{m}_{p}.npz")
            assert np.array_equal(z["stay_id"], stays)
            rec = json.loads((OUT / "oof" / f"{m}_{p}.json").read_text(encoding="utf-8"))
            fold_hashes.add(rec["outer_fold_assignment_sha256"])
            seeds = [k for k in z.files if k.startswith("seed")]
            ens = np.mean([z[k] for k in seeds], axis=0)
            preds[f"{m}|{p}"] = ens
            results[m][p] = bm.metrics(y, ens)
            aps = [float(bm.average_precision_score(y, z[k])) for k in seeds]
            seed_var[m][p] = {"seeds": [int(k[4:]) for k in seeds], "per_seed_ap": aps, "mean": float(np.mean(aps)),
                              "sd": float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0,
                              "min": float(min(aps)), "max": float(max(aps))}
            per_fold[m][p] = [float(bm.average_precision_score(y[z["fold"] == k], ens[z["fold"] == k]))
                              for k in range(bm.N_OUTER)]
    if len(fold_hashes) != 1:
        raise SystemExit("runs used different outer folds")
    resamples = bm.bootstrap_indices(groups, n_boot=1000, seed=bm.FOLD_SEED)
    boot = bm.bootstrap_ap(y, preds, resamples)
    for m in MODELS:
        for p in PROFILES:
            lo, hi = np.quantile(boot[f"{m}|{p}"], [0.025, 0.975])
            results[m][p]["ap_ci95"] = [float(lo), float(hi)]
    comps = {}
    for m in MODELS:
        c = bm.paired(f"{m}|primary", f"{m}|tier1_sensitivity", y, preds, boot)
        comps[f"{m}|lab_gain"] = c
    for p in PROFILES:
        for a, b in (("mafnet", "xgboost"), ("mafnet", "logistic"), ("xgboost", "logistic")):
            comps[f"{a}|{b}|{p}"] = bm.paired(f"{a}|{p}", f"{b}|{p}", y, preds, boot)
    lat = json.loads((OUT / "latency.json").read_text(encoding="utf-8"))
    decision = bm.decide(results, comps, lat)
    out = {"provenance": provenance(spec), "population": {"n": int(len(y)), "deaths": int(y.sum()),
                                                          "prevalence": float(y.mean())},
           "outer_fold_assignment_sha256": fold_hashes.pop(), "bootstrap": {"n_boot": 1000, "unit": "patient (subject_id)",
                                                                           "seed": bm.FOLD_SEED},
           "results": results, "seed_variation": seed_var, "per_fold_ap": per_fold, "comparisons": comps,
           "latency": {m: lat.get(m, {}) for m in MODELS}, "decision": decision}
    jdump(out, OUT / "analysis.json")
    print(json.dumps({"ap": {k: round(v["ap"], 4) for m in results for k, v in
                             {f"{m}|{p}": results[m][p] for p in PROFILES}.items()},
                      "decision": {k: decision[k] for k in ("selected_model", "reason", "t_star", "ap_rule_passed")}},
                     indent=1))


# ---------------------------------------------------------------------------
# refit, verify-bundles
# ---------------------------------------------------------------------------

def refit(args):
    spec = load_spec_checked()
    events, static, cohort = load_cache()
    tr = cohort.loc[cohort.split.eq("train")].reset_index(drop=True)
    va = cohort.loc[cohort.split.eq("validation")].reset_index(drop=True)
    y, groups, stays = tr.mortality.to_numpy(int), tr.subject_id.to_numpy(), tr.stay_id.to_numpy()
    fit, cal = bm.inner_split(np.arange(len(tr)), y, groups, seed=bm.FINAL_INNER_SEED)
    sizes = bm.assert_disjoint(np.concatenate([groups, va.subject_id.to_numpy()]), fit=fit, calibration=cal,
                               development_check=len(tr) + np.arange(len(va)))
    role = np.where(np.isin(np.arange(len(tr)), cal), "calibration", "fit")
    assign_sha = bm.index_hash(np.concatenate([stays, va.stay_id]), list(role) + ["development_check"] * len(va))
    for p in PROFILES:
        inp = bm.build_inputs(events.loc[events.stay_id.isin(stays)], static, spec, p, stays)
        vinp = bm.build_inputs(events.loc[events.stay_id.isin(va.stay_id)], static, spec, p, va.stay_id.to_numpy())
        members, info = [], []
        t0 = time.time()
        for s in bm.seeds_for(args.model):
            r = make_recipe(args.model, s, args.device).fit(inp.subset(fit), y[fit], groups[fit], inp.subset(cal), y[cal])
            members.append(r)
            info.append({"seed": s, **r.info()})
        ens = bm.Ensemble(members)
        d = OUT / "bundles" / f"{args.model}_{p}"
        ens.save(d)
        pv = ens.predict_proba(vinp)
        pc = ens.predict_proba(inp.subset(cal))
        np.savez(d / "development_check_probabilities.npz", stay_id=va.stay_id.to_numpy(), probability=pv)
        roles = np.array(list(role) + ["development_check"] * len(va))
        pd.DataFrame({"stay_id": np.concatenate([stays, va.stay_id]), "role": roles}).to_csv(d / "split_roles.csv", index=False)
        names = si.feature_names(spec, p)
        bundle = {"model": args.model, "profile": p, "seeds": [m.seed for m in members], **provenance(spec),
                  "tabular_columns": names["tabular"], "temporal_channels": names["temporal"],
                  "static_branch_columns": inp.static_columns, "seed_combination": "mean of calibrated probabilities",
                  "calibration": "Platt scaling per seed, fit on the calibration set",
                  "split_roles": {"fit": "train split minus calibration set", "early_stopping_and_calibration":
                                  "StratifiedGroupKFold(5, shuffle, random_state=20261229) first test part of the train split",
                                  "development_check": "validation split"},
                  "sizes": sizes, "fit_calibration_devcheck_assignment_sha256": assign_sha,
                  "reload_tolerance_abs": 1e-5, "members": info, "fit_seconds": round(time.time() - t0, 1),
                  "input_audit": bm.input_audit(vinp, spec)}
        jdump(bundle, d / "bundle.json")
        summary = {"model": args.model, "profile": p, "development_check_validation": bm.metrics(va.mortality, pv),
                   "calibration_set_metrics_label": "computed on early-stopping/calibration patients (optimistic)",
                   "calibration_set": bm.metrics(y[cal], pc), "members": info, "sizes": sizes,
                   "deaths": {"fit": int(y[fit].sum()), "calibration": int(y[cal].sum()), "development_check": int(va.mortality.sum())},
                   "fit_calibration_devcheck_assignment_sha256": assign_sha}
        jdump(summary, OUT / f"refit_{args.model}_{p}.json")
        print(p, {k: round(v, 4) for k, v in summary["development_check_validation"].items() if isinstance(v, float)})


def verify_bundles(args):
    import torch
    torch.set_num_threads(1)
    spec = load_spec_checked()
    events, static, cohort = load_cache("validation")
    out = {"process": "fresh interpreter (tools/mimic_benchmark_v2.py verify-bundles)", "bundles": {}}
    for d in sorted((OUT / "bundles").glob("*_*")):
        meta = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
        saved = np.load(d / "development_check_probabilities.npz")
        inp = bm.build_inputs(events, static, spec, meta["profile"], saved["stay_id"])
        p = bm.Ensemble.load(d).predict_proba(inp)
        diff = float(np.max(np.abs(p - saved["probability"])))
        roles = pd.read_csv(d / "split_roles.csv")
        role_counts = roles.role.value_counts().to_dict()
        out["bundles"][d.name] = {"max_abs_diff": diff, "tolerance": meta["reload_tolerance_abs"],
                                  "reproduces": diff <= meta["reload_tolerance_abs"],
                                  "spec_hash_matches": meta["spec_sha256"] == spec["_sha256"],
                                  "split_hash_matches": meta["split_manifest_sha256"] == spec["cohort"]["mimic"]["split_manifest_sha256"],
                                  "columns_match_spec": meta["tabular_columns"] == si.feature_names(spec, meta["profile"])["tabular"],
                                  "split_roles_hash_matches": bm.index_hash(roles.stay_id, roles.role)
                                  == meta["fit_calibration_devcheck_assignment_sha256"],
                                  "split_role_counts": {k: int(v) for k, v in role_counts.items()},
                                  "dev_check_stays_match_roles": set(saved["stay_id"]) == set(roles.stay_id[roles.role.eq("development_check")]),
                                  "no_test_stays": not cohort.split.eq("test").any(),
                                  "n": int(len(p))}
    jdump(out, OUT / "verify_bundles.json")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------
# eicu-schema (outcome-free)
# ---------------------------------------------------------------------------

def eicu_schema(args):
    from external.eicu_adapter import ANCHOR, minutes, select_index_stays
    spec = load_spec_checked()
    demo = args.demo_dir
    load = lambda n, **kw: pd.read_csv(demo / f"{n}.csv.gz", low_memory=False, **kw)
    patient = load("patient").drop(columns=["hospitaldischargestatus"])   # outcome column never used
    rules = spec["cohort"]["eicu"]
    patient["hospitaldischargestatus"] = None
    index, _ = select_index_stays(patient, unit_types=set(rules["qualifying_unittype"]))
    drop = np.zeros(len(index), dtype=bool)
    for flag in rules["exclude_patient_when"]:
        drop |= index[flag].to_numpy(dtype=bool)
    kept = index.loc[~drop & pd.to_numeric(index.unitdischargeoffset, errors="coerce").ge(360).to_numpy()]
    cohort = pd.DataFrame({"stay_id": kept.patientunitstayid.to_numpy(), "subject_id": np.arange(len(kept)),
                           "hadm_id": kept.patienthealthsystemstayid.to_numpy(), "intime": ANCHOR,
                           "outtime": minutes(kept.unitdischargeoffset).to_numpy()})
    cohort = cohort.merge(load("patient")[["patientunitstayid", "hospitalid", "age", "gender", "hospitaladmitoffset"]]
                          .rename(columns={"patientunitstayid": "stay_id"}), on="stay_id", how="left")
    tables = {"nurseCharting": load("nurseCharting"), "respiratoryCharting": load("respiratoryCharting")}
    lab = load("lab")
    events = []
    for c in spec["channels"]:
        if c["tier"] == 1:
            ev = si.eicu_chart_events(spec, tables, cohort, c)[0]
        else:
            ev = si.eicu_lab_events(spec, lab, cohort, c, rule="two_term")[0]
        events.append(ev[si.EVENT_COLUMNS])
    events = pd.concat(events, ignore_index=True)
    static = si.eicu_static(cohort, spec)
    out = {"provenance": provenance(spec), "cohort": "unambiguous first stays with unit stay >= 360 min; no outcome read",
           "n_stays": int(len(cohort)), "profiles": {}}
    for p in PROFILES:
        inp = bm.build_inputs(events, static, spec, p, cohort.stay_id.to_numpy())
        a = bm.input_audit(inp, spec)
        entry = {"audit": {k: v for k, v in a.items() if k != "static_branch_columns"}, "bundles": {}}
        for d in sorted((OUT / "bundles").glob(f"*_{p}")):
            meta = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
            prob = bm.Ensemble.load(d).predict_proba(inp)   # schema check only: not saved, not scored
            entry["bundles"][d.name] = {"columns_identical_to_bundle": list(inp.tabular.columns) == meta["tabular_columns"],
                                        "channels_identical_to_bundle": inp.channels == meta["temporal_channels"],
                                        "static_branch_identical": inp.static_columns == meta["static_branch_columns"],
                                        "outputs_finite_in_0_1": bool(np.all((prob > 0) & (prob < 1)))}
        out["profiles"][p] = entry
    jdump(out, OUT / "eicu_schema.json")
    print(json.dumps(out["profiles"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-spec")
    c.add_argument("--config", type=Path, default=None, help="optional; must be the frozen v2 spec")
    b = sub.add_parser("build-inputs")
    b.add_argument("--mimic-dir", type=Path, default=ROOT / "data")
    r = sub.add_parser("run-oof")
    r.add_argument("--model", choices=MODELS, required=True)
    r.add_argument("--profile", choices=PROFILES, required=True)
    r.add_argument("--device", default="cuda")
    lt = sub.add_parser("latency")
    lt.add_argument("--warmup", type=int, default=20)
    lt.add_argument("--n", type=int, default=300)
    sub.add_parser("analyze")
    f = sub.add_parser("refit")
    f.add_argument("--model", choices=MODELS, required=True)
    f.add_argument("--device", default="cuda")
    sub.add_parser("verify-bundles")
    e = sub.add_parser("eicu-schema")
    e.add_argument("--demo-dir", type=Path, default=ROOT / "data/eicu-crd-demo-2.0.1")
    args = ap.parse_args()
    {"check-spec": check_spec, "build-inputs": build_inputs_cmd, "run-oof": run_oof, "latency": latency,
     "analyze": analyze, "refit": refit, "verify-bundles": verify_bundles, "eicu-schema": eicu_schema}[args.cmd](args)


if __name__ == "__main__":
    main()
