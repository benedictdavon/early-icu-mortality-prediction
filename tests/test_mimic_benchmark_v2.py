"""Synthetic tests for shared-input spec v2 and the MIMIC-only benchmark recipes.

No real rows: events, statics and labels below are generated.
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from external import benchmark_v2 as bm
from external import shared_inputs as si

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "configs/external/eicu_shared_inputs_v1.yaml"
V2 = ROOT / "configs/external/eicu_shared_inputs_v2.yaml"


@pytest.fixture(scope="module")
def spec():
    return si.load_spec(V2)


def synthetic(spec, profile="primary", n=90, seed=0):
    rng = np.random.default_rng(seed)
    names = si.feature_names(spec, profile)
    stays = np.arange(1000, 1000 + n)
    rows = []
    risk = rng.normal(size=n)
    for i, s in enumerate(stays):
        for ch in names["temporal"]:
            if rng.random() < 0.6:
                for _ in range(rng.integers(1, 4)):
                    rows.append((s, ch, float(rng.uniform(0, 360)), float(50 + 10 * risk[i] + rng.normal())))
    events = pd.DataFrame(rows, columns=si.EVENT_COLUMNS)
    static = pd.DataFrame({"age": rng.uniform(20, 90, n), "sex_male": rng.integers(0, 2, n).astype(float),
                           "hours_in_hospital_before_icu": np.where(rng.random(n) < 0.2, np.nan, rng.uniform(0, 50, n))},
                          index=stays)
    y = (risk + rng.normal(scale=0.5, size=n) > 0.8).astype(int)
    return events, static, y, stays


# --- spec v2 ---------------------------------------------------------------

def test_v2_removes_lactate_everywhere(spec):
    assert "lactate" in {e["name"] for e in spec["exclusions"]}
    assert "lactate" not in {c["name"] for c in spec["channels"]}
    shapes = {"primary": (264, 43), "tier1_sensitivity": (126, 20)}
    for p, (n_tab, n_ch) in shapes.items():
        names = si.feature_names(spec, p)
        assert len(names["tabular"]) == n_tab and len(names["temporal"]) == n_ch
        assert not any("lactate" in c for c in names["tabular"] + names["temporal"])
        assert si.profile_readiness(spec, p)["ready_for_mimic_training"]
    labs = [c["name"] for c in spec["channels"] if c["tier"] == 2]
    assert len(labs) == 23 and set(labs) == set(si.turnaround_minutes(spec))


def test_v2_changes_only_lactate(spec):
    v1 = yaml.safe_load(V1.read_text(encoding="utf-8"))
    v2 = yaml.safe_load(V2.read_text(encoding="utf-8"))
    assert v2["supersedes"]["sha256"] == si.sha256(V1)
    for key in ("prediction", "cohort", "availability", "lab_turnaround", "features", "sensitivity", "static_channels"):
        assert v1[key] == v2[key], key
    strip = lambda chans: [{k: v for k, v in c.items() if k != "order"} for c in chans if c["name"] != "lactate"]
    assert strip(v1["channels"]) == strip(v2["channels"])
    assert [c["order"] for c in v2["channels"]] == list(range(4, 4 + len(v2["channels"])))
    assert v2["exclusions"][:-1] == v1["exclusions"] and v2["exclusions"][-1]["name"] == "lactate"
    assert {p: q["tiers"] for p, q in v1["profiles"].items()} == {p: q["tiers"] for p, q in v2["profiles"].items()}


def test_channel_order_is_the_spec_not_the_legacy_43(spec):
    from features.temporal_channels import TEMPORAL_CHANNELS
    order = si.feature_names(spec, "primary")["temporal"]
    assert len(order) == 43 and list(order) != list(TEMPORAL_CHANNELS)


# --- MAFNet inputs ------------------------------------------------------------

def test_delta_from_mask_matches_trainer_recurrence():
    from training.losses import TemporalTiming, _delta_hours
    rng = np.random.default_rng(1)
    mask = (rng.random((7, 24, 5)) < 0.3).astype("float32")
    mask[0] = 0
    ours = bm.delta_from_mask(mask)
    timing = TemporalTiming(bin_hours=0.25, window_hours=6.0, delta_clip_hours=6.0)
    theirs = _delta_hours(torch.as_tensor(mask).bool(), timing, torch.float32).numpy()
    np.testing.assert_allclose(ours, theirs)
    assert (ours[0] == 6.0).all()


def test_grid_bundle_zero_counts_and_masked_values():
    values = np.full((2, 24, 3), np.nan, dtype="float32")
    values[0, 3, 1] = 7.0
    mask = (~np.isnan(values)).astype("float32")
    b = bm.grid_bundle(values, mask, [1, 2], ["a", "b", "c"])
    assert (b["count_temporal"] == 0).all()
    assert b["x_temporal"][0, 3, 1] == 7.0 and np.isfinite(b["x_temporal"]).all()
    assert b["delta_temporal"][0, 3, 1] == 0 and b["delta_temporal"][0, 4, 1] == 0.25 and b["delta_temporal"][0, 2, 1] == 6


def test_inputs_audit_and_same_observations(spec):
    events, static, _, stays = synthetic(spec)
    for p in spec["profiles"]:
        inp = bm.build_inputs(events, static, spec, p, stays)
        a = bm.input_audit(inp, spec)
        assert a["tabular_columns_match_spec"] and a["temporal_channels_match_spec"]
        assert a["mask_equals_nonmissing"] and a["same_observations_tabular_vs_temporal"]
        assert not a["lactate_present"] and not a["excluded_inputs_present"]
        assert a["static_branch_columns"] == ["age", "sex_male", "hours_in_hospital_before_icu",
                                              "age__observed", "sex_male__observed",
                                              "hours_in_hospital_before_icu__observed"]
    # an event for an excluded channel never reaches the inputs
    extra = pd.concat([events, pd.DataFrame([(stays[0], "lactate", 10.0, 2.0)], columns=si.EVENT_COLUMNS)])
    inp = bm.build_inputs(extra, static, spec, "primary", stays)
    assert not bm.input_audit(inp, spec)["lactate_present"]


# --- folds --------------------------------------------------------------------

def test_folds_are_patient_grouped_and_inner_sets_disjoint():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(150), 2)          # two stays per synthetic patient
    y = np.repeat(rng.integers(0, 2, 150), 2)
    fold = bm.outer_folds(y, groups)
    assert set(fold) == {0, 1, 2}
    for k in range(3):
        held, side = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        fit, cal = bm.inner_split(side, y, groups, seed=bm.FOLD_SEED + k)
        assert set(fit) | set(cal) == set(side)
        bm.assert_disjoint(groups, fit=fit, cal=cal, held_out=held)
    with pytest.raises(AssertionError):
        bm.assert_disjoint(groups, a=[0], b=[1])
    np.testing.assert_array_equal(fold, bm.outer_folds(y, groups))


# --- recipes ------------------------------------------------------------------

TINY = {"training": {"pretrain_epochs": 1, "max_epochs": 2, "batch_size": 32}}


@pytest.mark.parametrize("model", ["logistic", "xgboost", "mafnet"])
def test_recipe_fit_save_reload_reproduces(spec, model, tmp_path):
    events, static, y, stays = synthetic(spec)
    inp = bm.build_inputs(events, static, spec, "primary", stays)
    fit_idx, cal_idx = np.arange(60), np.arange(60, 90)
    members = []
    for seed in bm.seeds_for(model):
        r = (bm.MAFNetRecipe(seed, config_overrides=TINY) if model == "mafnet"
             else bm.XGBoostRecipe(seed, n_jobs=1) if model == "xgboost" else bm.LogisticRecipe())
        members.append(r.fit(inp.subset(fit_idx), y[fit_idx], stays[fit_idx], inp.subset(cal_idx), y[cal_idx]))
    ens = bm.Ensemble(members)
    p = ens.predict_proba(inp)
    assert p.shape == (90,) and np.all((p > 0) & (p < 1))
    np.testing.assert_allclose(p, np.mean([m.predict_proba(inp) for m in members], axis=0))
    ens.save(tmp_path / model)
    again = bm.Ensemble.load(tmp_path / model).predict_proba(inp)
    np.testing.assert_allclose(again, p, atol=1e-6)
    if model == "mafnet":
        m = members[0].model_
        assert m.temporal_encoder.n_channels == 43 and not m.use_aggregate_branch
        assert m.static_encoder.encoder[0].in_features == 6


# --- statistics and the decision rule -----------------------------------------

def test_bootstrap_indices_are_shared_and_grouped():
    groups = np.array([1, 1, 2, 3, 3, 3])
    a = bm.bootstrap_indices(groups, n_boot=5, seed=7)
    b = bm.bootstrap_indices(groups, n_boot=5, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    for idx in a:   # whole patients only
        for g in (1, 3):
            assert np.sum(groups[idx] == g) % np.sum(groups == g) == 0


def _fake(ap, brier=0.12, slope=1.0):
    return {"ap": ap, "brier": brier, "calibration_slope": slope}


def _cmp(diff, lo, hi):
    return {"ap_difference": diff, "ci95": [lo, hi], "excludes_zero": lo > 0 or hi < 0}


def _lat(ms):
    return {"primary": {"end_to_end_ms": {"p95": ms}}}


@pytest.mark.parametrize("case, expected", [
    ("mafnet_wins", "mafnet"),
    ("gain_too_small", "xgboost"),
    ("ci_includes_zero", "xgboost"),
    ("guard_fails", "xgboost"),
    ("tabular_tie_brier", "logistic"),
    ("tabular_tie_latency", "logistic"),
])
def test_decision_rule(case, expected):
    res = {"logistic": {"primary": _fake(0.50, 0.130)}, "xgboost": {"primary": _fake(0.52, 0.125)},
           "mafnet": {"primary": _fake(0.54)}}
    comps = {"mafnet|xgboost|primary": _cmp(0.02, 0.005, 0.035), "xgboost|logistic|primary": _cmp(0.02, 0.01, 0.03)}
    lat = {"logistic": _lat(20), "xgboost": _lat(30), "mafnet": _lat(100)}
    if case == "gain_too_small":
        comps["mafnet|xgboost|primary"] = _cmp(0.008, 0.001, 0.015)
    if case == "ci_includes_zero":
        comps["mafnet|xgboost|primary"] = _cmp(0.02, -0.001, 0.04)
    if case == "guard_fails":
        res["mafnet"]["primary"]["calibration_slope"] = 0.6
    if case.startswith("tabular_tie"):
        comps["mafnet|xgboost|primary"] = _cmp(0.0, -0.01, 0.01)
        comps["xgboost|logistic|primary"] = _cmp(0.005, -0.002, 0.012)
        if case == "tabular_tie_brier":
            res["logistic"]["primary"]["brier"] = 0.120
        else:
            res["logistic"]["primary"]["brier"] = res["xgboost"]["primary"]["brier"] + 0.0004
    d = bm.decide(res, comps, lat)
    assert d["selected_model"] == expected, d
    assert d["profiles_frozen"] == ["primary", "tier1_sensitivity"]


def test_metrics_publishable_bins():
    rng = np.random.default_rng(3)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(int)
    m = bm.metrics(y, p)
    assert m["n"] == 500 and m["min_calibration_bin_n"] >= 10 and 0 <= m["ece_equal_count_10"] < 0.2
