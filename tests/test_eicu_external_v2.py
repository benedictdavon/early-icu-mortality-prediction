"""Synthetic tests for the eICU external evaluation runner.

Every release, demo, label and bundle below is generated in a temp directory; no real rows and
no local bundles are used.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from external import benchmark_v2 as bm
from external import eicu_external as ee
from external import shared_inputs as si

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/external/eicu_external_v2.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def spec():
    return si.load_spec(ROOT / "configs/external/eicu_shared_inputs_v2.yaml")


# ---------------------------------------------------------------------------
# Synthetic release
# ---------------------------------------------------------------------------

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_sums(d: Path):
    lines = [f"{sha(p)} {p.name}" for p in sorted(d.glob("*.csv.gz"))]
    (d / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_patients(n=240, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        status = "Expired" if rng.random() < 0.3 else "Alive"
        if i % 40 == 7:
            status = None                       # unknown outcome -> excluded, never a survivor
        rows.append(dict(
            patientunitstayid=1000 + i, patienthealthsystemstayid=5000 + i, gender=rng.choice(["Male", "Female"]),
            age=str(int(rng.integers(20, 89))), ethnicity="Caucasian", hospitalid=int(1 + i % 4), wardid=10 + i % 4,
            admissionheight=170.0, hospitaladmitoffset=-int(rng.integers(0, 600)), hospitaladmitsource="Emergency Department",
            hospitaldischargeyear=2014 + i % 2, hospitaldischargeoffset=int(rng.integers(400, 9000)),
            hospitaldischargestatus=status, hospitaldischargelocation="Home", unittype="MICU", unitadmitsource="Emergency Department",
            unitvisitnumber=1, unitstaytype="admit" if i % 9 else "stepdown/other", admissionweight=80.0,
            unitdischargeoffset=int(rng.integers(380, 5000)), unitdischargestatus="Alive", unitdischargelocation="Floor",
            uniquepid=f"{i:03d}-{i:05d}"))
    p = pd.DataFrame(rows)
    # a demo patient with an extra later hospitalization that is absent from the demo
    extra = p.iloc[[0]].copy()
    extra["patientunitstayid"], extra["patienthealthsystemstayid"], extra["hospitaldischargeyear"] = 9999, 9998, 2015
    return pd.concat([p, extra], ignore_index=True)


def make_tables(spec, patient, seed=1):
    rng = np.random.default_rng(seed)
    nurse, resp, lab = [], [], []
    tier1 = [c for c in spec["channels"] if c["tier"] == 1]
    labs = [c for c in spec["channels"] if c["tier"] == 2]
    for _, r in patient.iterrows():
        s, hosp = r.patientunitstayid, r.hospitalid
        for c in tier1:
            src = c["eicu"]
            for _ in range(int(rng.integers(0, 3))):
                off = int(rng.integers(-30, 420))
                entry = off if hosp == 4 else off + int(rng.integers(0, 30))   # hospital 4: coincident entry feed
                lo, hi = c["valid_range"]
                val = str(int(rng.integers(max(lo, 1), min(hi, 100) + 1))) if c.get("integer") else f"{rng.uniform(lo, min(hi, lo + 50)):.1f}"
                if c["name"] == "rass":
                    nurse.append((s, off, entry, "Sedation Scale/Score/Goal", "Sedation Scale", "RASS"))
                    nurse.append((s, off, entry, "Sedation Scale/Score/Goal", "Sedation Score", str(int(rng.integers(-5, 5)))))
                elif src["table"] == "nurseCharting":
                    nurse.append((s, off, entry, src["label"], src["name"], val))
                else:
                    resp.append((s, off, entry, src["label"], val))
        for c in labs:
            if rng.random() < 0.5:
                draw = int(rng.integers(-60, 400))
                lo, hi = c["valid_range"]
                lab.append((s, c["eicu"]["labname"], draw, draw + int(rng.integers(0, 200)), float(rng.uniform(lo, min(hi, lo + 20))),
                            c["eicu"]["units"][0]))
    return (pd.DataFrame(nurse, columns=ee.NURSE_COLS), pd.DataFrame(resp, columns=ee.RESP_COLS),
            pd.DataFrame(lab, columns=ee.LAB_COLS))


def write_release(d: Path, spec, patient, tables=None):
    d.mkdir(parents=True, exist_ok=True)
    nurse, resp, lab = tables or make_tables(spec, patient)
    patient.to_csv(d / "patient.csv.gz", index=False)
    nurse.to_csv(d / "nurseCharting.csv.gz", index=False)
    resp.to_csv(d / "respiratoryCharting.csv.gz", index=False)
    lab.to_csv(d / "lab.csv.gz", index=False)
    pd.DataFrame({"patientunitstayid": patient.patientunitstayid}).to_csv(d / "vitalPeriodic.csv.gz", index=False)
    pd.DataFrame({"patientunitstayid": patient.patientunitstayid[:5]}).to_csv(d / "vitalAperiodic.csv.gz", index=False)
    write_sums(d)
    return nurse, resp, lab


def make_bundle(d: Path, spec, profile, seed=0):
    """A synthetic frozen bundle: XGBoost on random synthetic inputs, saved like the real ones."""
    rng = np.random.default_rng(seed)
    names = si.feature_names(spec, profile)
    n = 120
    stays = np.arange(n)
    ev = pd.DataFrame([(s, ch, float(rng.uniform(0, 360)), float(rng.normal(50, 10)))
                       for s in stays for ch in names["temporal"] if rng.random() < 0.5], columns=si.EVENT_COLUMNS)
    static = pd.DataFrame({"age": rng.uniform(20, 90, n), "sex_male": rng.integers(0, 2, n).astype(float),
                           "hours_in_hospital_before_icu": rng.uniform(0, 20, n)}, index=stays)
    inp = bm.build_inputs(ev, static, spec, profile, stays)
    y = rng.integers(0, 2, n)
    members = [bm.XGBoostRecipe(s, n_jobs=1).fit(inp.subset(np.arange(80)), y[:80], stays[:80],
                                                 inp.subset(np.arange(80, n)), y[80:]) for s in (1, 2)]
    bm.Ensemble(members).save(d)
    (d / "bundle.json").write_text(json.dumps({"model": "xgboost", "profile": profile, "seeds": [1, 2],
                                               "spec_sha256": spec["_sha256"], "tabular_columns": names["tabular"],
                                               "temporal_channels": names["temporal"]}), encoding="utf-8")
    return {"dir": str(d), "files": {p.name: sha(p) for p in d.iterdir()}}


@pytest.fixture(scope="module")
def world(spec, tmp_path_factory):
    base = tmp_path_factory.mktemp("eicu_ext")
    full = make_patients()
    demo = full.iloc[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]].copy()      # 12 demo patients; patient 0 also has stay 9999
    tables = write_release(base / "full", spec, full)
    nurse, resp, lab = tables
    write_release(base / "demo", spec, demo, (nurse.loc[nurse.patientunitstayid.isin(demo.patientunitstayid)],
                                              resp.loc[resp.patientunitstayid.isin(demo.patientunitstayid)],
                                              lab.loc[lab.patientunitstayid.isin(demo.patientunitstayid)]))
    cfg = copy.deepcopy(CFG)
    cfg["dataset"]["identity_checks"] = {"hospitals_exact": 4, "unit_stays_more_than": 100, "patients_more_than": 100,
                                         "discharge_years_within": [2014, 2015]}
    cfg["demo"]["sha256sums_sha256"] = sha(base / "demo/SHA256SUMS.txt")
    cfg["bundles"] = {p: make_bundle(base / f"bundle_{p}", spec, p, seed=i) for i, p in enumerate(ee.PROFILES)}
    return {"base": base, "full": full, "demo": demo, "cfg": cfg}


# ---------------------------------------------------------------------------
# End to end through the score entry point
# ---------------------------------------------------------------------------

def test_score_end_to_end(spec, world, tmp_path):
    out = tmp_path / "score"
    agg = ee.score(world["cfg"], spec, world["base"] / "full", world["base"] / "demo", out, root=ROOT,
                   chunksize=50, n_boot=50, hashes={"x": "y"})
    assert agg["separation"]["passed"] and agg["release"]["checks"]["hospitals_exact"]
    pred = pd.read_parquet(out / "row_level/external_predictions.parquet")
    demo_pids = set(world["demo"].uniquepid)
    demo_stays = set(world["full"].loc[world["full"].uniquepid.isin(demo_pids), "patientunitstayid"])
    assert 9999 in demo_stays and not set(pred.stay_id) & demo_stays          # extra full stay excluded too
    unknown = set(world["full"].loc[world["full"].hospitaldischargestatus.isna(), "patientunitstayid"])
    assert unknown and not set(pred.stay_id) & unknown                        # unknown outcomes never scored
    prim = agg["analyses"]["primary"]
    assert prim["publishable"]
    for p in ee.PROFILES:
        m = prim["metrics"][p]
        assert 0 < m["ap"] <= 1 and 0 <= m["brier"] <= 1 and m["ci95"]["ap"] is not None
        for b in prim["reliability"][p]:
            assert b["n"] >= 20
    assert prim["paired_primary_minus_tier1"]["ap"]["ci95"] is not None
    sub = pred.loc[pred.cohort.eq("primary")]
    a, b = pred.loc[pred.cohort.eq("S1_coincident_entry")], sub
    assert set(a.stay_id) <= set(b.stay_id) and len(a) < len(b)               # hospital 4 feed flagged
    assert (out / "reliability.png").exists() and (out / "results.md").exists()
    steps = agg["cohort_flow"]
    nums = [s["remaining"] for s in steps if isinstance(s["remaining"], int)]
    assert all(x - y >= 10 for x, y in zip(nums, nums[1:]))
    with pytest.raises(ee.GateError, match="single look"):
        ee.score(world["cfg"], spec, world["base"] / "full", world["base"] / "demo", out, root=ROOT, n_boot=10)


def test_score_refuses_and_reads_no_outcome_when_separation_fails(spec, world, tmp_path, monkeypatch):
    bad_demo = world["demo"].copy()
    bad_demo.loc[bad_demo.index[3], "age"] = "77" if bad_demo.age.iloc[3] != "77" else "78"   # same IDs, other content
    d = tmp_path / "demo_bad"
    full_tables = make_tables(spec, world["full"])
    write_release(d, spec, bad_demo, tuple(t.loc[t.patientunitstayid.isin(bad_demo.patientunitstayid)] for t in full_tables))
    cfg = copy.deepcopy(world["cfg"])
    cfg["demo"]["sha256sums_sha256"] = sha(d / "SHA256SUMS.txt")
    requested = []
    real = ee.read_patient
    monkeypatch.setattr(ee, "read_patient", lambda directory, columns=None: requested.append(columns) or real(directory, columns=columns))
    out = tmp_path / "score"
    with pytest.raises(ee.GateError, match="separation"):
        ee.score(cfg, spec, world["base"] / "full", d, out, root=ROOT, n_boot=10)
    assert not (out / "aggregate.json").exists()
    assert all(c is None or "hospitaldischargestatus" not in c for c in requested)
    gate = json.loads((out / "gate.json").read_text(encoding="utf-8"))
    assert gate["separation"]["checks"]["no_identity_disagreement"] is False


def test_score_refuses_tampered_bundle(spec, world, tmp_path):
    cfg = copy.deepcopy(world["cfg"])
    name = next(k for k in cfg["bundles"]["primary"]["files"] if k.endswith(".json") and k.startswith("xgboost"))
    cfg["bundles"]["primary"]["files"][name] = "0" * 64
    with pytest.raises(ee.GateError, match="hash differs"):
        ee.score(cfg, spec, world["base"] / "full", world["base"] / "demo", tmp_path / "s", root=ROOT, n_boot=10)


def test_score_refuses_failed_release_identity(spec, world, tmp_path):
    cfg = copy.deepcopy(world["cfg"])
    cfg["dataset"]["identity_checks"]["hospitals_exact"] = 208
    with pytest.raises(ee.GateError, match="release checks failed"):
        ee.score(cfg, spec, world["base"] / "full", world["base"] / "demo", tmp_path / "s", root=ROOT, n_boot=10)


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

def _strings(p):
    return p.drop(columns=list(ee.OUTCOME_COLUMNS)).astype(str).where(p.drop(columns=list(ee.OUTCOME_COLUMNS)).notna())


def test_separation_passes_and_excludes_absent_stays(world):
    rep, pids, excluded = ee.separation_audit(_strings(world["demo"]), _strings(world["full"]), CFG)
    assert rep["passed"] and rep["full_stays_excluded_not_in_demo"] == 1 and "9999" in excluded


def test_separation_fails_on_missing_stay_and_remapped_patient(world):
    demo = _strings(world["demo"])
    gone = demo.copy()
    gone.loc[gone.index[0], "patientunitstayid"] = "424242"
    assert not ee.separation_audit(gone, _strings(world["full"]), CFG)[0]["checks"]["all_demo_stays_found"]
    moved = demo.copy()
    moved.loc[moved.index[2], "uniquepid"] = "XXX-1"
    rep = ee.separation_audit(moved, _strings(world["full"]), CFG)[0]
    assert not rep["passed"] and "patients_map_consistently" in rep["failed_checks"]


def test_separation_refuses_outcome_columns(world):
    with pytest.raises(AssertionError, match="outcome"):
        ee.separation_audit(world["demo"], world["full"], CFG)


def test_checksum_mismatch_fails_integrity(world, tmp_path):
    d = tmp_path / "copy"
    d.mkdir()
    for f in (world["base"] / "demo").iterdir():
        (d / f.name).write_bytes(f.read_bytes())
    (d / "lab.csv.gz").write_bytes(b"tampered")
    rep = ee.checksum_report(d, ["patient", "lab"])
    assert not rep["passed"] and rep["files"]["patient.csv.gz"]["matches"]


def test_chunked_reader_matches_in_memory(spec, world):
    d = world["base"] / "full"
    patient = ee.numeric_patient(ee.read_patient(d))
    cand = ee.candidate_stays(spec, patient)
    tables, lab, records, _ = ee.read_sources(spec, d, cand, chunksize=7)
    load = lambda n: pd.read_csv(ee.table_path(d, n), low_memory=False)
    ref = {"nurseCharting": load("nurseCharting"), "respiratoryCharting": load("respiratoryCharting")}
    cohort = ee.outcome_free_cohort(spec, patient, records)
    ev, _, _ = ee.build_events(spec, tables, lab, cohort)
    ev_ref, _, _ = ee.build_events(spec, ref, load("lab"), cohort)
    srt = lambda e: e.sort_values(si.EVENT_COLUMNS).reset_index(drop=True)
    assert len(ev) and srt(ev).equals(srt(ev_ref))
    assert "rass" in set(ev.channel)


# ---------------------------------------------------------------------------
# Metrics and disclosure
# ---------------------------------------------------------------------------

def test_one_class_subset_is_not_estimable():
    m = ee.external_metrics(np.zeros(30), np.linspace(0.1, 0.9, 30))
    assert m["ap"] is None and m["auroc"] is None and m["calibration_slope"] is None and "not_estimable" in m
    b = ee.bootstrap(np.zeros(30), {"a": np.full(30, 0.2), "b": np.full(30, 0.3)}, np.arange(30), n_boot=20,
                     seed=1, pairs=[("a", "b")])
    assert b["n_used"] == 0 and b["paired"]["a - b"]["ap"]["difference"] is None
    assert ee.reliability_bins(np.zeros(30), np.full(30, 0.2)) == []


def test_reliability_bins_hold_ten_deaths_and_survivors():
    rng = np.random.default_rng(4)
    p = rng.random(400) ** 3
    y = (rng.random(400) < p).astype(int)
    bins = ee.reliability_bins(y, p)
    order = np.argsort(p, kind="mergesort")
    assert sum(b["n"] for b in bins) == 400 and len(bins) >= 2
    start = 0
    for b in bins:
        part = y[order[start:start + b["n"]]]
        assert part.sum() >= 10 and (1 - part).sum() >= 10
        start += b["n"]


def test_disclose_flow_blocks_subtraction():
    steps = [("A0", 1000), ("A1", 995), ("A2", 900), ("A3", 897), ("A4", 850)]
    out = ee.disclose_flow(steps)
    nums = [s["remaining"] for s in out]
    assert nums[0] == 1000 and nums[-1] == 850 and all(a - b >= 10 for a, b in zip(nums, nums[1:]))
    assert 995 not in nums and not ({900, 897} <= set(nums))
    assert [s["step"] for s in out][0] == "A0"
    assert ee.disclose_flow([("A", 5)])[0]["remaining"] == "<10"


def test_restricted_cohort_publication_rule():
    ids, y = np.arange(200), np.r_[np.ones(60), np.zeros(140)]
    assert ee.restricted_publishable(ids, y, ids[:150], y[:150])["publishable"]
    assert not ee.restricted_publishable(ids, y, ids[5:], y[5:])["publishable"]        # 5 patients removed
    assert ee.safe_pct(5, 100) is None and ee.safe_pct(95, 100) is None and ee.safe_pct(50, 100) == 50.0


def test_rehearsal_reads_no_outcome_and_reproduces(spec, world, tmp_path):
    cfg = world["cfg"]
    rep = ee.rehearse(cfg, spec, world["base"] / "demo", tmp_path, root=ROOT, chunksize=9)
    assert rep["outcome_columns_loaded"] == []
    assert all(rep["chunked_reader_equals_in_memory"][k] for k in ("records", "cohort", "events"))
    assert all(rep["prediction_path"]["finite_probabilities_in_0_1"].values())
    again = ee.rehearse_reload(cfg, spec, world["base"] / "demo", tmp_path, root=ROOT, chunksize=9)
    assert again["reproduces"]


def test_bundle_contract_rejects_wrong_columns(spec, world, tmp_path):
    entry = copy.deepcopy(world["cfg"]["bundles"]["tier1_sensitivity"])
    with pytest.raises(ee.GateError, match="contract"):
        ee.load_bundle(entry, "primary", spec, ROOT)      # tier1 bundle offered as primary


def test_identity_compare_is_by_value_not_format(world):
    demo, full = _strings(world["demo"]), _strings(world["full"])
    reformatted = demo.copy()
    reformatted["admissionheight"] = reformatted["admissionheight"].map(lambda v: f"{float(v):.2f}")   # 170.0 -> 170.00
    reformatted["hospitaladmitoffset"] = reformatted["hospitaladmitoffset"].map(lambda v: f"{int(float(v))}.0")
    assert ee.separation_audit(reformatted, full, CFG)[0]["passed"]
    full2 = full.copy()
    full2["admissionweight"] = full2["admissionweight"].map(lambda v: f"{float(v):.3f}")          # other direction
    assert ee.separation_audit(demo, full2, CFG)[0]["passed"]
    changed = demo.copy()
    changed.loc[changed.index[1], "admissionheight"] = "171"                                       # real difference
    assert not ee.separation_audit(changed, full, CFG)[0]["passed"]
    text = demo.copy()
    text.loc[text.index[1], "gender"] = "female"                                                   # text stays exact
    assert not ee.separation_audit(text, full, CFG)[0]["passed"]


def test_nested_counts_are_disclosure_controlled():
    out = ee.pub_nested({"a": 3, "b": {"c": 12, "d": [0, 5]}, "ok": True})
    assert out == {"a": "<10", "b": {"c": 12, "d": [0, "<10"]}, "ok": True}


def test_stepdown_flow_hidden_when_not_publishable(spec, world, tmp_path):
    out = tmp_path / "score"
    agg = ee.score(world["cfg"], spec, world["base"] / "full", world["base"] / "demo", out, root=ROOT,
                   chunksize=500, n_boot=10)
    sd = agg["analyses"]["stepdown_removed"]
    flow = agg["cohort_flow_stepdown_removed"]
    if sd["publishable"]:
        assert isinstance(flow, list) and len(flow) == 1
    else:
        assert isinstance(flow, str) and "metrics" not in sd
    assert isinstance(agg["separation"]["site_field_agreement"].get("hospitalid"), (int, str))
