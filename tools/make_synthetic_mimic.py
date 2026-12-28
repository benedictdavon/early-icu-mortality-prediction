"""Write a small, seeded, synthetic MIMIC-IV-shaped tree for the CPU demo.

The output is fabricated. No real patient data is read or used, and nothing here
downloads anything. The tree mirrors the file names and columns that the
extraction code reads:

    <out>/hosp/_patients.csv, _admissions.csv, _diagnoses_icd.csv, _labevents.csv,
           _d_labitems.csv
    <out>/icu/_icustays.csv, _chartevents.csv
    <out>/label/_label_death.csv   (the course death file: subject_id, hadm_id, stay_id)

Item IDs come from the repo's own constants (``VITAL_ITEMIDS`` and ``LAB_ITEMIDS``
in ``src/feature_extraction/expanded_features.py``). Temperature uses 223761
(Fahrenheit) and 223762 (Celsius).

The generator deliberately includes the cases the pipeline has to handle:

* both outcomes, with in-hospital deaths both inside and after the six-hour window;
* stays that are excluded by the eligibility rules (no charted records, left the ICU
  before the prediction time, a death recorded before the prediction time);
* temperatures charted in Fahrenheit for some stays and Celsius for others;
* lab results released hours after the draw (storetime after charttime), some after
  the prediction time, and a few with no storetime;
* missing vitals, missing samples and missing values;
* prior admissions and ICD-9 and ICD-10 diagnoses;
* subjects with several admissions, so the first-ICU-stay rule runs.

Only the first ICU stay of each subject enters the cohort. Deaths happen only on a
subject's final admission, so no record follows a death.

Usage (from the checkout root):

    python tools/make_synthetic_mimic.py --out data/demo
    python tools/make_synthetic_mimic.py --out data/demo --seed 42 --subjects 400
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from feature_extraction.expanded_features import LAB_ITEMIDS, VITAL_ITEMIDS  # noqa: E402

DEFAULT_SEED = 42
DEFAULT_SUBJECTS = 400
DEFAULT_OUT = ROOT / "data" / "demo"

TEMP_FAHRENHEIT_ITEMID = 223761
TEMP_CELSIUS_ITEMID = 223762
URINE_ITEMIDS = (226559, 226560)  # Foley, Void (src/feature_extraction/labs.py)
WEIGHT_ITEMID = 226512  # kg
HEIGHT_ITEMID = 226730  # cm
DISTRACTOR_CHART_ITEMID = 220739  # GCS eye, not read by the extractors
DISTRACTOR_LAB_ITEMID = 51248  # MCH, not in LAB_ITEMIDS

# Per variable: (mean when stable, sd, shift per unit of latent severity). Values are
# synthetic and only give the models a weak, plausible signal.
VITAL_SPEC = {
    "heart_rate": (84.0, 10.0, 12.0),
    "resp_rate": (18.0, 3.0, 4.0),
    "map": (80.0, 9.0, -12.0),
    "sbp": (120.0, 14.0, -14.0),
    "dbp": (65.0, 8.0, -8.0),
    "spo2": (97.0, 1.8, -2.5),
}
LAB_SPEC = {
    "bun": (15.0, 5.0, 6.0),
    "alkaline_phosphatase": (90.0, 30.0, 20.0),
    "bilirubin": (0.7, 0.3, 0.4),
    "creatinine": (0.9, 0.3, 0.5),
    "glucose": (120.0, 30.0, 20.0),
    "platelets": (230.0, 60.0, -50.0),
    "hemoglobin": (12.0, 1.5, -1.0),
    "wbc": (9.0, 3.0, 3.0),
    "sodium": (139.0, 3.0, -1.0),
    "potassium": (4.1, 0.4, 0.3),
    "lactate": (1.2, 0.5, 1.0),
    "hematocrit": (36.0, 4.0, -3.0),
    "chloride": (104.0, 4.0, -1.0),
    "bicarbonate": (24.0, 3.0, -3.0),
    "anion_gap": (12.0, 2.0, 2.0),
    "inr": (1.1, 0.15, 0.4),
}
ICD10_CODES = ["I509", "N189", "J969", "E119", "I10", "C779", "C787", "A419", "K746", "F102", "Z5189", "E876"]
ICD9_CODES = ["4280", "5849", "486", "25000", "4019", "1960", "1999", "5180"]
CARE_UNITS = ("MICU", "SICU", "CCU", "CSRU")

PATIENT_COLUMNS = ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"]
ADMISSION_COLUMNS = [
    "subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "admission_type",
    "admission_location", "discharge_location", "insurance", "language", "marital_status",
    "race", "hospital_expire_flag",
]
DIAGNOSIS_COLUMNS = ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"]
LAB_COLUMNS = ["subject_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum"]
D_LABITEM_COLUMNS = ["itemid", "label", "fluid", "category"]
ICUSTAY_COLUMNS = [
    "subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime", "los",
]
CHART_COLUMNS = ["subject_id", "hadm_id", "stay_id", "charttime", "storetime", "itemid", "value", "valuenum"]
DEATH_COLUMNS = ["subject_id", "hadm_id", "stay_id"]

BASE_DATE = datetime(2120, 1, 1)
TS_FORMAT = "%Y-%m-%d %H:%M:%S"


def _ts(value: datetime | None) -> str | None:
    return None if value is None else value.strftime(TS_FORMAT)


def _hours(value: float) -> timedelta:
    return timedelta(hours=float(value))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class SyntheticTables:
    patients: list = field(default_factory=list)
    admissions: list = field(default_factory=list)
    diagnoses: list = field(default_factory=list)
    icustays: list = field(default_factory=list)
    chart: list = field(default_factory=list)
    labs: list = field(default_factory=list)
    deaths: list = field(default_factory=list)


class _Simulator:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.hadm_ids = count(20_000_000)
        self.stay_ids = count(30_000_000)
        self.tables = SyntheticTables()

    # ---- chart and lab rows -------------------------------------------------------------
    def _chart_row(self, *, subject, hadm, stay, charttime, itemid, value):
        rng = self.rng
        draw = rng.random()
        if draw < 0.02:
            storetime = None  # missing storetime: excluded by the availability rule
        elif draw < 0.035:
            storetime = charttime + _hours(rng.uniform(7.0, 12.0))  # released after the cutoff
        elif draw < 0.04:
            storetime = charttime - timedelta(minutes=5)  # storetime before charttime
        else:
            storetime = charttime + timedelta(minutes=float(rng.uniform(0, 20)))
        self.tables.chart.append({
            "subject_id": subject,
            # About 1% of chart rows carry no admission key, which the rules keep.
            "hadm_id": None if rng.random() < 0.01 else hadm,
            "stay_id": stay,
            "charttime": _ts(charttime),
            "storetime": _ts(storetime),
            "itemid": itemid,
            "value": None,
            "valuenum": None if value is None else round(float(value), 3),
        })

    def _chart_stay(self, *, subject, hadm, stay, intime, severity, unit_is_fahrenheit):
        rng = self.rng
        for variable, (mean, sd, shift) in VITAL_SPEC.items():
            if rng.random() < 0.10:
                continue  # never charted for this stay
            itemid = VITAL_ITEMIDS[variable][0]
            for _ in range(int(rng.integers(4, 13))):
                if rng.random() < 0.12:
                    continue  # sample not recorded
                charttime = intime - _hours(1) + _hours(rng.uniform(0, 11))
                value = mean + sd * rng.normal() + shift * severity
                if variable == "spo2":
                    value = min(value, 100.0)
                if rng.random() < 0.02:
                    value = None  # missing value
                self._chart_row(subject=subject, hadm=hadm, stay=stay, charttime=charttime,
                                itemid=itemid, value=value)

        if rng.random() < 0.75:  # temperature charted for this stay
            for _ in range(int(rng.integers(3, 10))):
                charttime = intime - _hours(1) + _hours(rng.uniform(0, 11))
                if unit_is_fahrenheit:
                    itemid, value = TEMP_FAHRENHEIT_ITEMID, 98.9 + 0.9 * rng.normal()
                else:
                    itemid, value = TEMP_CELSIUS_ITEMID, 37.2 + 0.5 * rng.normal()
                if rng.random() < 0.02:
                    value = None
                self._chart_row(subject=subject, hadm=hadm, stay=stay, charttime=charttime,
                                itemid=itemid, value=value)

        if rng.random() < 0.8:  # urine output, mL
            for _ in range(int(rng.integers(6, 15))):
                itemid = URINE_ITEMIDS[0] if rng.random() < 0.7 else URINE_ITEMIDS[1]
                charttime = intime + _hours(rng.uniform(0, 10))
                self._chart_row(subject=subject, hadm=hadm, stay=stay, charttime=charttime,
                                itemid=itemid, value=float(rng.uniform(20, 120)))

        if rng.random() < 0.85:  # weight, kg (sometimes unrecorded)
            weight = None if rng.random() < 0.1 else float(np.clip(rng.normal(82, 16), 40, 180))
            self._chart_row(subject=subject, hadm=hadm, stay=stay,
                            charttime=intime - timedelta(minutes=30), itemid=WEIGHT_ITEMID, value=weight)
        if rng.random() < 0.6:  # height, cm
            height = float(np.clip(rng.normal(170, 9), 140, 205))
            self._chart_row(subject=subject, hadm=hadm, stay=stay,
                            charttime=intime - timedelta(minutes=20), itemid=HEIGHT_ITEMID, value=height)

        for _ in range(int(rng.integers(0, 3))):  # distractor item, not read by the extractors
            self._chart_row(subject=subject, hadm=hadm, stay=stay,
                            charttime=intime + _hours(rng.uniform(0, 6)),
                            itemid=DISTRACTOR_CHART_ITEMID, value=float(rng.integers(3, 16)))

    def _lab_rows(self, *, subject, hadm, anchor, severity):
        rng = self.rng
        for variable, (mean, sd, shift) in LAB_SPEC.items():
            if rng.random() < 0.25:
                continue  # not drawn for this admission
            itemids = LAB_ITEMIDS[variable]
            for _ in range(1 + int(rng.random() < 0.4)):
                itemid = int(itemids[int(rng.integers(0, len(itemids)))])
                charttime = anchor + _hours(rng.uniform(-12, 14))
                # Results are released hours after the draw. Some land after the 6h cutoff.
                delay = float(np.clip(rng.lognormal(np.log(1.5), 0.9), 0.05, 30.0))
                storetime = None if rng.random() < 0.01 else charttime + _hours(delay)
                value = max(0.0, mean + sd * rng.normal() + shift * severity)
                # About 3% of results are text-only in MIMIC, so they have no numeric value.
                valuenum = None if rng.random() < 0.03 else round(value, 3)
                self.tables.labs.append({
                    "subject_id": subject,
                    "hadm_id": hadm,
                    "itemid": itemid,
                    "charttime": _ts(charttime),
                    "storetime": _ts(storetime),
                    "value": None,
                    "valuenum": valuenum,
                })
        if rng.random() < 0.5:  # unrelated item, dropped by the extractors
            charttime = anchor + _hours(rng.uniform(-12, 14))
            self.tables.labs.append({
                "subject_id": subject, "hadm_id": hadm, "itemid": DISTRACTOR_LAB_ITEMID,
                "charttime": _ts(charttime), "storetime": _ts(charttime + _hours(1)),
                "value": None, "valuenum": round(float(rng.uniform(26, 34)), 1),
            })

    def _diagnoses(self, *, subject, hadm):
        rng = self.rng
        icd9 = rng.random() < 0.1  # some admissions carry ICD-9 codes, as in older records
        pool = ICD9_CODES if icd9 else ICD10_CODES
        codes = rng.choice(len(pool), size=int(rng.integers(2, 6)), replace=False)
        for seq, index in enumerate(codes, start=1):
            self.tables.diagnoses.append({
                "subject_id": subject, "hadm_id": hadm, "seq_num": seq,
                "icd_code": pool[int(index)], "icd_version": 9 if icd9 else 10,
            })
        if rng.random() < 0.05:  # metastatic cancer code, for the comorbidity flag
            self.tables.diagnoses.append({
                "subject_id": subject, "hadm_id": hadm, "seq_num": len(codes) + 1,
                "icd_code": "C787" if not icd9 else "1990", "icd_version": 10 if not icd9 else 9,
            })

    # ---- admissions and stays ------------------------------------------------------------
    def _icu_times(self, admit: datetime, death_here: bool):
        """Return (intime, outtime, death_time) for an ICU admission."""
        rng = self.rng
        intime = admit + _hours(rng.uniform(0.5, 30))
        if death_here:
            if rng.random() < 0.15:
                # Death inside the first six hours. Sometimes the stay is still open at the
                # cutoff, which exercises the died-before-prediction-time rule.
                death_time = intime + _hours(rng.uniform(0.5, 5.5))
                if rng.random() < 0.5:
                    outtime = intime + _hours(rng.uniform(8, 30))
                else:
                    outtime = death_time + timedelta(minutes=30)
            else:
                death_time = intime + _hours(rng.uniform(7, 150))
                outtime = death_time + timedelta(minutes=float(rng.uniform(6, 60)))
            return intime, outtime, death_time
        if rng.random() < 0.06:
            # Short stay: the patient leaves before the six-hour prediction time.
            return intime, intime + _hours(rng.uniform(1.5, 5.0)), None
        length = float(np.clip(rng.lognormal(np.log(72), 0.6), 8, 400))
        return intime, intime + _hours(length), None

    def simulate_subject(self, index: int, n_admissions: int, severity: float, age: int, dies: bool,
                         gender: str, anchor_year: int) -> None:
        rng = self.rng
        subject = 10_000_000 + index
        start = BASE_DATE + timedelta(days=float(rng.uniform(0, 3000)))
        previous_discharge = None
        dod = None
        for k in range(n_admissions):
            last = k == n_admissions - 1
            death_here = dies and last
            admit = start if previous_discharge is None else previous_discharge + timedelta(
                days=float(rng.uniform(30, 400)))
            hadm = next(self.hadm_ids)
            icu = bool(rng.random() < 0.75 or (death_here and rng.random() < 0.8))

            intime = outtime = stay = None
            if icu:
                intime, outtime, death_time = self._icu_times(admit, death_here)
            elif death_here:
                death_time = admit + timedelta(days=float(rng.uniform(1, 8)))
            else:
                death_time = None

            if death_time is not None:
                discharge = max(outtime or death_time, death_time) + _hours(1)
            elif icu:
                discharge = outtime + _hours(rng.uniform(6, 96))
            else:
                discharge = admit + timedelta(days=float(rng.uniform(2, 10)))

            self.tables.admissions.append({
                "subject_id": subject,
                "hadm_id": hadm,
                "admittime": _ts(admit),
                "dischtime": _ts(discharge),
                "deathtime": _ts(death_time),
                "admission_type": str(rng.choice(["EW EMER.", "URGENT", "DIRECT EMER.", "ELECTIVE"])),
                "admission_location": "EMERGENCY ROOM",
                "discharge_location": "DIED" if death_time else "HOME",
                "insurance": str(rng.choice(["Medicare", "Medicaid", "Other"])),
                "language": "ENGLISH",
                "marital_status": str(rng.choice(["MARRIED", "SINGLE", "WIDOWED"])),
                "race": str(rng.choice(["WHITE", "BLACK/AFRICAN AMERICAN", "OTHER"])),
                "hospital_expire_flag": 1 if death_time is not None else 0,
            })
            self._diagnoses(subject=subject, hadm=hadm)

            anchor = intime if icu else admit
            if rng.random() < 0.95:  # labs are drawn for most admissions
                self._lab_rows(subject=subject, hadm=hadm, anchor=anchor, severity=severity)

            if icu:
                stay = next(self.stay_ids)
                self.tables.icustays.append({
                    "subject_id": subject,
                    "hadm_id": hadm,
                    "stay_id": stay,
                    "first_careunit": str(rng.choice(CARE_UNITS)),
                    "last_careunit": str(rng.choice(CARE_UNITS)),
                    "intime": _ts(intime),
                    "outtime": _ts(outtime),
                    "los": round((outtime - intime).total_seconds() / 86400.0, 4),
                })
                # About 3% of ICU stays have no charted records. Eligibility excludes them.
                if rng.random() >= 0.03:
                    unit_is_fahrenheit = bool(rng.random() < 0.5)
                    self._chart_stay(subject=subject, hadm=hadm, stay=stay, intime=intime,
                                     severity=severity, unit_is_fahrenheit=unit_is_fahrenheit)
                if death_time is not None:
                    self.tables.deaths.append({"subject_id": subject, "hadm_id": hadm, "stay_id": stay})

            if death_time is not None and death_here:
                dod = death_time.date().isoformat()
            previous_discharge = discharge

        self.tables.patients.append({
            "subject_id": subject,
            "gender": gender,
            "anchor_age": age,
            "anchor_year": anchor_year,
            "anchor_year_group": "2017 - 2019",
            "dod": dod,
        })


def simulate(seed: int = DEFAULT_SEED, n_subjects: int = DEFAULT_SUBJECTS) -> SyntheticTables:
    """Return the synthetic tables in memory. The same seed always gives the same tables."""
    if n_subjects < 1:
        raise ValueError("n_subjects must be at least 1")
    rng = np.random.default_rng(seed)
    sim = _Simulator(rng)
    for index in range(n_subjects):
        gender = "F" if rng.random() < 0.46 else "M"
        age = int(np.clip(round(rng.normal(64, 15)), 18, 91))
        anchor_year = int(rng.integers(2110, 2190))
        n_admissions = int(rng.choice([1, 2, 3], p=[0.6, 0.25, 0.15]))
        severity = float(rng.normal())
        dies = bool(rng.random() < _sigmoid(-1.6 + 0.9 * severity + 0.02 * (age - 64)))
        sim.simulate_subject(index, n_admissions, severity, age, dies, gender, anchor_year)
    return sim.tables


def write_tree(tables: SyntheticTables, out_dir: Path) -> dict[str, int]:
    """Write the CSV tree under ``out_dir``. Existing files with the same names are replaced."""
    out_dir = Path(out_dir)
    hosp = out_dir / "hosp"
    icu = out_dir / "icu"
    label = out_dir / "label"
    for directory in (hosp, icu, label):
        directory.mkdir(parents=True, exist_ok=True)

    files = {
        hosp / "_patients.csv": pd.DataFrame(tables.patients, columns=PATIENT_COLUMNS),
        hosp / "_admissions.csv": pd.DataFrame(tables.admissions, columns=ADMISSION_COLUMNS),
        hosp / "_diagnoses_icd.csv": pd.DataFrame(tables.diagnoses, columns=DIAGNOSIS_COLUMNS),
        hosp / "_labevents.csv": pd.DataFrame(tables.labs, columns=LAB_COLUMNS),
        hosp / "_d_labitems.csv": _lab_dictionary(),
        icu / "_icustays.csv": pd.DataFrame(tables.icustays, columns=ICUSTAY_COLUMNS),
        icu / "_chartevents.csv": pd.DataFrame(tables.chart, columns=CHART_COLUMNS),
        label / "_label_death.csv": pd.DataFrame(tables.deaths, columns=DEATH_COLUMNS),
    }
    for path, frame in files.items():
        frame.to_csv(path, index=False, lineterminator="\n")
    return {path.relative_to(out_dir).as_posix(): len(frame) for path, frame in files.items()}


def _lab_dictionary() -> pd.DataFrame:
    labels = {}
    for variable, itemids in LAB_ITEMIDS.items():
        for itemid in itemids:
            labels[int(itemid)] = "INR(PT)" if variable == "inr" else variable.replace("_", " ").title()
    labels[DISTRACTOR_LAB_ITEMID] = "MCH"
    rows = [
        {"itemid": itemid, "label": label, "fluid": "Blood", "category": "Chemistry"}
        for itemid, label in sorted(labels.items())
    ]
    return pd.DataFrame(rows, columns=D_LABITEM_COLUMNS)


def make_synthetic_mimic(out_dir: Path | str = DEFAULT_OUT, *, seed: int = DEFAULT_SEED,
                         n_subjects: int = DEFAULT_SUBJECTS) -> dict[str, int]:
    """Generate and write the synthetic tree. Returns the row count per file."""
    return write_tree(simulate(seed=seed, n_subjects=n_subjects), Path(out_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a seeded synthetic MIMIC-shaped tree. Not real data.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Output directory (default: data/demo under the checkout root)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Random seed (default {DEFAULT_SEED})")
    parser.add_argument("--subjects", type=int, default=DEFAULT_SUBJECTS,
                        help=f"Number of subjects (default {DEFAULT_SUBJECTS})")
    args = parser.parse_args(argv)
    counts = make_synthetic_mimic(args.out, seed=args.seed, n_subjects=args.subjects)
    print(f"Synthetic MIMIC-shaped tree written to {args.out} (seed={args.seed}, subjects={args.subjects})")
    for name, rows in counts.items():
        print(f"  {name}: {rows} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
