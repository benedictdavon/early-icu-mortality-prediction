"""Fast checks for the synthetic MIMIC-shaped generator (tools/make_synthetic_mimic.py).

The full demo is not run here. A small tree (a few hundred subjects) is generated into a
temporary directory, and the checks cover the generator's shape, determinism and the
cases the pipeline needs. The last test runs the real cohort readers on that tree and
stops there, which is the first pipeline stage.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"
for folder in (ROOT, SRC, TOOLS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import make_synthetic_mimic as gen  # noqa: E402
from feature_extraction.expanded_features import LAB_ITEMIDS, VITAL_ITEMIDS  # noqa: E402

N_SUBJECTS = 240
SEED = 42

FILES = [
    "hosp/_patients.csv",
    "hosp/_admissions.csv",
    "hosp/_diagnoses_icd.csv",
    "hosp/_labevents.csv",
    "hosp/_d_labitems.csv",
    "icu/_icustays.csv",
    "icu/_chartevents.csv",
    "label/_label_death.csv",
]

# Columns the readers request with usecols or index by name (see the file list in the docstring).
READER_COLUMNS = {
    "hosp/_patients.csv": {"subject_id", "gender", "anchor_age", "anchor_year", "dod"},
    "hosp/_admissions.csv": {"subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "hospital_expire_flag"},
    "hosp/_diagnoses_icd.csv": {"subject_id", "hadm_id", "icd_code", "icd_version"},
    "hosp/_labevents.csv": {"subject_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"},
    "hosp/_d_labitems.csv": {"itemid", "label"},
    "icu/_icustays.csv": {"stay_id", "subject_id", "hadm_id", "intime", "outtime"},
    "icu/_chartevents.csv": {"stay_id", "hadm_id", "charttime", "storetime", "itemid", "valuenum"},
    "label/_label_death.csv": {"subject_id", "hadm_id", "stay_id"},
}


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synthetic") / "demo"
    gen.make_synthetic_mimic(out, seed=SEED, n_subjects=N_SUBJECTS)
    return out


@pytest.fixture(scope="module")
def frames(tree) -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(tree / name, low_memory=False) for name in FILES}


def test_generator_is_deterministic_for_a_seed(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    other = tmp_path / "other"
    gen.make_synthetic_mimic(first, seed=SEED, n_subjects=60)
    gen.make_synthetic_mimic(second, seed=SEED, n_subjects=60)
    gen.make_synthetic_mimic(other, seed=SEED + 1, n_subjects=60)

    for name in FILES:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    assert (first / "icu/_chartevents.csv").read_bytes() != (other / "icu/_chartevents.csv").read_bytes()


def test_writes_expected_files_and_reader_columns(tree, frames):
    for name in FILES:
        assert (tree / name).is_file(), name
    for name, needed in READER_COLUMNS.items():
        missing = needed - set(frames[name].columns)
        assert not missing, f"{name} is missing {sorted(missing)}"


def test_item_ids_come_from_the_repo_constants(frames):
    vital_ids = {i for ids in VITAL_ITEMIDS.values() for i in ids}
    lab_ids = {i for ids in LAB_ITEMIDS.values() for i in ids}
    chart_ids = set(frames["icu/_chartevents.csv"]["itemid"].unique())
    lab_seen = set(frames["hosp/_labevents.csv"]["itemid"].unique())

    # Unknown item IDs are the deliberate distractors (GCS, urine, weight, height and MCH).
    assert chart_ids & vital_ids and chart_ids & {223761, 223762}
    assert lab_seen & lab_ids
    assert chart_ids - vital_ids - {223761, 223762} <= {226559, 226560, 226512, 226730, 220739}
    assert lab_seen - lab_ids <= {51248}


def test_has_both_outcomes_and_multi_stay_subjects(frames):
    admissions = frames["hosp/_admissions.csv"]
    assert set(admissions["hospital_expire_flag"].unique()) == {0, 1}

    deaths = frames["label/_label_death.csv"]
    assert len(deaths) > 0
    # Every death row names an ICU stay of an admission that recorded a death.
    flagged = admissions.loc[admissions["hospital_expire_flag"] == 1, "hadm_id"]
    assert set(deaths["hadm_id"]) <= set(flagged)

    stays = frames["icu/_icustays.csv"]
    per_subject = stays.groupby("subject_id")["stay_id"].nunique()
    assert (per_subject > 1).sum() >= 5, "need several subjects with repeat ICU stays"


def test_has_both_temperature_units_in_plausible_ranges(frames):
    chart = frames["icu/_chartevents.csv"]
    fahrenheit = chart.loc[chart["itemid"] == 223761, "valuenum"].dropna()
    celsius = chart.loc[chart["itemid"] == 223762, "valuenum"].dropna()
    assert len(fahrenheit) > 0 and len(celsius) > 0
    assert fahrenheit.between(90, 110).all()
    assert celsius.between(33, 42).all()


def test_has_delayed_lab_storetimes_and_missing_values(frames):
    labs = frames["hosp/_labevents.csv"]
    charted = pd.to_datetime(labs["charttime"])
    stored = pd.to_datetime(labs["storetime"])
    delay_hours = (stored - charted).dt.total_seconds() / 3600.0
    assert (delay_hours > 6).sum() > 0, "some lab results must be released after the 6h cutoff"
    assert (delay_hours > 0).mean() > 0.5, "most lab results are released after the draw"
    assert labs["storetime"].isna().sum() > 0, "some lab rows must lack a storetime"
    assert labs["valuenum"].isna().sum() > 0, "some lab rows must lack a value"

    chart = frames["icu/_chartevents.csv"]
    assert chart["storetime"].isna().sum() > 0
    assert chart["valuenum"].isna().sum() > 0
    # Some stays have no temperature or no chart rows at all, which is a real gap in the data.
    stays = set(frames["icu/_icustays.csv"]["stay_id"])
    charted_stays = set(chart["stay_id"])
    assert len(stays - charted_stays) > 0


def test_storetime_before_charttime_and_missing_admission_keys_are_present(frames):
    chart = frames["icu/_chartevents.csv"]
    charted = pd.to_datetime(chart["charttime"])
    stored = pd.to_datetime(chart["storetime"])
    assert (stored < charted).sum() > 0
    assert chart["hadm_id"].isna().sum() > 0


def test_tree_passes_the_cohort_readers(tree):
    import cohort_selection as cs

    hosp = str(tree / "hosp")
    icu = str(tree / "icu")
    icustays, icu_patients = cs.load_icustays(icu)
    first, first_count, repeat_count = cs.filter_first_stays(icustays, icu_patients)
    assert first_count == icu_patients
    assert repeat_count == len(icustays) - first_count > 0

    cohort, counts = cs.check_eligibility(first, icu, hosp)
    assert counts["final_cohort"] == len(cohort) > 0
    excluded = (
        counts["excluded_no_records"]
        + counts["excluded_left_icu_before_prediction"]
        + counts["excluded_died_before_prediction"]
    )
    assert counts["first_icu_stays"] == counts["final_cohort"] + excluded
    for key in ("excluded_no_records", "excluded_left_icu_before_prediction"):
        assert counts[key] > 0, key

    # The cohort keeps both outcomes: in-hospital death after the prediction time, and survival.
    admissions = pd.read_csv(tree / "hosp/_admissions.csv", usecols=["hadm_id", "hospital_expire_flag"])
    outcome = cohort[["hadm_id"]].merge(admissions, on="hadm_id", how="left")["hospital_expire_flag"]
    assert set(outcome.unique()) == {0, 1}


def test_cli_writes_a_tree_and_returns_zero(tmp_path, capsys):
    status = gen.main(["--out", str(tmp_path / "cli"), "--seed", str(SEED), "--subjects", "30"])
    assert status == 0
    assert (tmp_path / "cli" / "icu" / "_icustays.csv").is_file()
    assert "_chartevents.csv" in capsys.readouterr().out


def test_demo_profile_points_at_the_generator_default():
    from pipeline.profiles import load_profile

    profile = load_profile("demo")
    assert profile.get("data_dir") == "data/demo"
    assert gen.DEFAULT_OUT == ROOT / "data" / "demo"


def test_rejects_an_empty_request():
    with pytest.raises(ValueError):
        gen.simulate(seed=SEED, n_subjects=0)
