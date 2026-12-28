"""Aggregate eICU demo feasibility checks for the six-hour mortality task.

Reads the open eICU-CRD demo v2.0.1 and writes only aggregate counts. No model is
loaded and nothing is scored. Counts below 10 patients are suppressed in the
written files.

    python tools/eicu_demo_feasibility.py --demo-dir data/eicu-crd-demo-2.0.1 \
        --output-dir docs/eicu_feasibility

Optional: ``--mimic-features <bedside>/features.parquet`` adds MIMIC training
medians (aggregate) next to the eICU value ranges, for unit checks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from external.eicu_adapter import (  # noqa: E402
    CUTOFF_MINUTES, age_years, eligible_cohort, eligible_observations, numeric_or_nan,
    paired_sedation_scores, select_index_stays,
)

MIN_CELL = 10

# Source tables: (offset column, entry column or None, documented meaning of the times).
TABLES = {
    "nurseCharting": ("nursingchartoffset", "nursingchartentryoffset"),
    "lab": ("labresultoffset", "labresultrevisedoffset"),
    "respiratoryCharting": ("respchartoffset", "respchartentryoffset"),
    "nurseAssessment": ("nurseassessoffset", "nurseassessentryoffset"),
    "physicalExam": ("physicalexamoffset", None),
    "infusionDrug": ("infusionoffset", None),
    "pastHistory": ("pasthistoryoffset", "pasthistoryenteredoffset"),
    "vitalPeriodic": ("observationoffset", None),
}
# Availability policy per table. Labs have no result time: the revised-entry
# offset is used as a proxy and draw time is reported as a sensitivity.
POLICY = {
    "nurseCharting": "entry_column", "respiratoryCharting": "entry_column",
    "nurseAssessment": "entry_column", "pastHistory": "entry_column",
    "lab": "entry_column", "physicalExam": "observation_time",
    "infusionDrug": "observation_time", "vitalPeriodic": "observation_time",
}

VASO = {"epinephrine": r"^epinephrine", "dobutamine": r"^dobutamine", "dopamine": r"^dopamine",
        "phenylephrine": r"phenylephrine", "norepinephrine": r"^norepinephrine",
        "milrinone": r"^milrinone", "vasopressin": r"^vasopressin"}
SEDS = {"lorazepam": r"^lorazepam", "midazolam": r"^midazolam", "ketamine": r"^ketamine",
        "fentanyl": r"^fentanyl", "propofol": r"^propofol", "dexmedetomidine": r"^dexmedetomidine",
        "cisatracurium": r"nimbex|cisatracurium", "vecuronium": r"vecuronium", "rocuronium": r"rocuronium"}


def nc(label, name=None):
    return ("nurseCharting", {"nursingchartcelltypevallabel": label,
                              **({"nursingchartcelltypevalname": name} if name else {})})


def lab(name):
    return ("lab", {"labname": name})


def rc(label):
    return ("respiratoryCharting", {"respchartvaluelabel": label})


def na(label, attr=None):
    return ("nurseAssessment", {"celllabel": label, **({"cellattribute": attr} if attr else {})})


def pe(pattern):
    return ("physicalExam", {"physicalexampath~": pattern})


def inf(pattern):
    return ("infusionDrug", {"drugname~": pattern, "drugrate>0": True})


# One row per MIMIC source observation used by the frozen hybrid.
# members: B = bedside-ensemble tabular models (348 inputs), C = chart models (725),
# M = MAFNet-T+S temporal channels, S = MAFNet static branch.
# status: verified_equivalent | ambiguous | unavailable | unverified
SPEC = [
    # --- neurologic -------------------------------------------------------
    ("gcs_eye", "BC", "chartevents 220739 GCS Eye Opening (1-4)", nc("Glasgow coma score", "Eyes"),
     "numeric 1-4; text 'Unable to score' -> missing", "verified_equivalent",
     "Same component and scale, charted with entry offset."),
    ("gcs_verbal", "BC", "chartevents 223900 GCS Verbal (1-5)", nc("Glasgow coma score", "Verbal"),
     "numeric 1-5", "verified_equivalent",
     "Numeric component matches; intubated patients cannot be separated from verbal=1 (see gcs_verbal_ett)."),
    ("gcs_motor", "BC", "chartevents 223901 GCS Motor (1-6)", nc("Glasgow coma score", "Motor"),
     "numeric 1-6", "verified_equivalent", "Same component and scale."),
    ("gcs_eye [physicalExam]", "BC", "chartevents 220739 GCS Eye Opening (1-4)", pe(r"/GCS/Eyes Score/\d$"),
     "score from path end", "ambiguous",
     "Physician exam form; one offset documented as entry time, so the exam time is unknown."),
    ("gcs_motor [physicalExam]", "BC", "chartevents 223901 GCS Motor (1-6)", pe(r"/GCS/Motor Score/\d$"),
     "score from path end", "ambiguous", "As above."),
    ("gcs_eye [Best Response]", "BC", "chartevents 220739 GCS Eye Opening (1-4)",
     nc("Best Eye Response", "Value"), "leading digit of site text", "ambiguous",
     "Site-specific 'Other Vital Signs' label; entry offset always equals chart offset."),
    ("gcs_motor [Best Response]", "BC", "chartevents 223901 GCS Motor (1-6)",
     nc("Best Motor Response", "Value"), "leading digit of site text", "ambiguous", "As above."),
    ("rass [RASS label]", "BC", "chartevents 228096 RASS (-5..4)", nc("RASS", "Value"), "numeric -5..4",
     "ambiguous", "Site-specific label; entry offset always equals chart offset."),
    ("gcs_verbal_ett", "C", "223900 text 'No Response-ETT'", None, "", "unavailable",
     "eICU verbal score is numeric only; no ETT/unscorable code on the component."),
    ("rass", "BC", "chartevents 228096 RASS (-5..4)", ("sedation_rass", {}),
     "Sedation Score kept only when Sedation Scale='RASS' at same offset", "verified_equivalent",
     "Scale must be RASS; MAAS, SAS and Ramsay scores are dropped. Unpaired 'RASS'/'SEDATION SCORE' labels ignored."),
    ("pupil_reactivity", "BC", "chartevents 227121/227288 pupil response L/R (brisk/sluggish/non-reactive)",
     ("pupil_reactivity", {}), "nurseAssessment Pupils Left/Right brisk|sluggish|nonreactive", "ambiguous",
     "Graded reactivity exists only in nurseAssessment, a feed present at a few sites; physicalExam has ungraded 'react to light'."),
    ("pupil_size", "C", "chartevents 223907/224733 pupil size (mm)", ("pupil_size", {}),
     "nurseAssessment Pupils Left/Right 'N mm'", "ambiguous", "Same unit; feed limited to nurseAssessment sites."),
    ("follows_commands", "BC", "chartevents 223910 follows commands (yes/no/intermittently)", None, "",
     "unavailable", "No separate item. Only GCS motor 6 '(M6) obeys commands' exists, which is a different observation."),
    ("consciousness", "BC", "chartevents 226104 level of consciousness", na("Neurologic", "LOC"),
     "vocabulary differs (normal, sedated, lethargic ...)", "ambiguous",
     "MIMIC levels (alert, arouse to voice ...) have no one-to-one eICU mapping."),
    ("gag_cough_reflex", "BC", "chartevents 223904 gag, 223905 cough reflex (separate)",
     na("Reflexes", "Cough/Gag Reflex"), "single combined item present/decreased/absent", "ambiguous",
     "eICU combines gag and cough; MIMIC records them separately. Highest-importance chart-model family."),
    ("cough_effort", "C", "chartevents 223991 cough effort (weak/strong)", na("Cough", "Cough"),
     "weak/medium/strong", "ambiguous", "Extra 'medium' level; feed limited."),
    ("motor_limb", "C", "chartevents 223917-223920 limb motor (moves on bed ... normal)", None, "",
     "unavailable", "No eICU item on this scale."),
    ("strength_limb", "C", "chartevents 228409-228412 limb strength (6 levels)", ("strength", {}),
     "nurseAssessment Motor Strength RUE/LUE/RLE/LLE '+N-...'", "ambiguous",
     "Numeric 0-5 grade could map, but level wording differs; feed limited."),
    ("braden", "C", "chartevents 224054-224059 Braden subscales", na("Braden Scale"),
     "leading digit gives the subscale rank", "ambiguous",
     "Subscales match by name and rank, but the feed exists only at nurseAssessment sites."),
    ("cap_refill", "C", "chartevents 223951/224308 cap refill L/R (<3 s / >3 s)", na("Capillary Refill"),
     "'< 2 seconds' / '> 2 seconds' / normal, no side", "ambiguous", "Different threshold and no laterality."),
    ("orientation", "C", "chartevents 223898 orientation (oriented x3 ...)", na("Neurologic", "Orientation"),
     "multi-select to person/place/time", "ambiguous", "Different representation."),
    ("speech", "C", "chartevents 223902/228414 speech", na("Neurologic", "Speech"), "clear, ET/Trach ...",
     "ambiguous", "Different vocabulary."),
    ("facial_droop", "C", "chartevents 228399 facial droop", na("Reflexes", "Facial Asymmetry"),
     "present/absent", "ambiguous", "Present/absent without side."),
    # --- vital signs --------------------------------------------------------
    ("heart_rate", "BCM", "chartevents 220045 heart rate", nc("Heart Rate", "Heart Rate"), "bpm",
     "verified_equivalent", "Nurse-charted vital with entry offset. vitalPeriodic monitor medians are not used."),
    ("heart_rate [vitalPeriodic]", "BCM", "chartevents 220045 heart rate", ("vitalPeriodic", {"heartrate>0": True}),
     "bpm, 5-minute monitor median", "ambiguous",
     "Unvalidated monitor data with one offset; MIMIC values are nurse-validated charting."),
    ("resp_rate", "BCM", "chartevents 220210 respiratory rate", nc("Respiratory Rate", "Respiratory Rate"),
     "breaths/min", "verified_equivalent", ""),
    ("sbp", "BCM", "chartevents 220179 non-invasive systolic", nc("Non-Invasive BP", "Non-Invasive BP Systolic"),
     "mmHg", "verified_equivalent", ""),
    ("dbp", "BCM", "chartevents 220180 non-invasive diastolic", nc("Non-Invasive BP", "Non-Invasive BP Diastolic"),
     "mmHg", "verified_equivalent", ""),
    ("cuff_map", "BC", "chartevents 220181 non-invasive mean", nc("Non-Invasive BP", "Non-Invasive BP Mean"),
     "mmHg", "verified_equivalent", ""),
    ("map", "BCM", "chartevents 220052 arterial BP mean", nc("Invasive BP", "Invasive BP Mean"), "mmHg",
     "verified_equivalent", "Arterial line only, as in MIMIC."),
    ("arterial_sbp", "BC", "chartevents 220050 arterial systolic", nc("Invasive BP", "Invasive BP Systolic"),
     "mmHg", "verified_equivalent", ""),
    ("arterial_dbp", "BC", "chartevents 220051 arterial diastolic", nc("Invasive BP", "Invasive BP Diastolic"),
     "mmHg", "verified_equivalent", ""),
    ("temp", "BCM", "chartevents 223761 (F) / 223762 (C)", nc("Temperature", "Temperature (C)"), "Celsius",
     "verified_equivalent", "eICU charts both C and F rows for one reading; use the C row only."),
    ("spo2", "BCM", "chartevents 220277 SpO2", nc("O2 Saturation", "O2 Saturation"), "%",
     "verified_equivalent", ""),
    # --- respiratory support ---------------------------------------------------
    ("fio2_percent", "BC", "chartevents 223835 inspired O2 fraction", rc("FiO2"),
     "fraction 0.2-1 x100; keep 20-100", "verified_equivalent", "Respiratory-therapist charting with entry offset."),
    ("oxygen_flow", "BC", "chartevents 223834 O2 flow (L/min)", rc("LPM O2"), "L/min", "verified_equivalent",
     "nurseCharting 'O2 L/%' mixes L/min and % and is not used."),
    ("peep_set", "BC", "chartevents 220339 PEEP set", rc("PEEP"), "cmH2O", "ambiguous",
     "eICU label does not say set or measured."),
    ("tidal_volume_set", "BC", "chartevents 224684 tidal volume set", rc("Tidal Volume (set)"), "mL",
     "verified_equivalent", ""),
    ("tidal_volume_observed", "BC", "chartevents 224685 tidal volume observed", rc("Exhaled TV (patient)"),
     "mL", "ambiguous", "Exhaled patient vs machine labels both exist."),
    ("minute_volume", "BC", "chartevents 224687 minute volume", rc("Exhaled MV"), "L/min", "ambiguous", ""),
    ("peak_inspiratory_pressure", "BC", "chartevents 224695 peak inspiratory pressure", rc("Peak Insp. Pressure"),
     "cmH2O", "verified_equivalent", ""),
    ("plateau_pressure", "BC", "chartevents 224696 plateau pressure", rc("Plateau Pressure"), "cmH2O",
     "verified_equivalent", ""),
    ("respiratory_rate_total", "BC", "chartevents 224690 respiratory rate (total)", rc("Total RR"),
     "breaths/min", "verified_equivalent", ""),
    ("oxygen_device", "BC", "chartevents 226732 O2 delivery device (10 levels)", nc("O2 Admin Device"),
     "free text (ventilator, nasal cannula, RA, BiPAP/CPAP ...)", "ambiguous",
     "Free-text variants need a hand-built map; 'endotracheal tube' vs 'ventilator' is not one-to-one."),
    ("vent_mode", "C", "chartevents 223849 ventilator mode", rc("Ventilator Support Mode"), "", "ambiguous",
     "Charted at very few sites; physicalExam 'Resp Mode' is spontaneous/ventilated only."),
    ("breathing_pattern_effort", "C", "chartevents 223985/223990 breathing pattern and effort",
     na("Pattern"), "", "ambiguous", "Different vocabulary; feed limited."),
    # --- labs (availability is the issue for every lab) -------------------------
    *[(fam, mem, f"labevents {item}", lab(name), unit, status, note) for fam, mem, item, name, unit, status, note in [
        ("bun", "BCM", "51006", "BUN", "mg/dL", "ambiguous", ""),
        ("creatinine", "BCM", "50912", "creatinine", "mg/dL", "ambiguous", ""),
        ("glucose", "BCM", "50931", "glucose", "mg/dL", "ambiguous", "Bedside glucose is a separate name."),
        ("sodium", "BCM", "50983", "sodium", "mmol/L", "ambiguous", ""),
        ("potassium", "BCM", "50971", "potassium", "mmol/L", "ambiguous", ""),
        ("chloride", "BCM", "50902", "chloride", "mmol/L", "ambiguous", ""),
        ("bicarbonate", "BCM", "50882", "bicarbonate", "mmol/L", "ambiguous",
         "eICU also has 'HCO3' (gas) and 'Total CO2'; site-dependent naming."),
        ("anion_gap", "BCM", "50868", "anion gap", "mmol/L", "ambiguous", ""),
        ("wbc", "BCM", "51301", "WBC x 1000", "K/uL", "ambiguous", ""),
        ("hemoglobin", "BCM", "51222", "Hgb", "g/dL", "ambiguous", ""),
        ("hematocrit", "BCM", "51221", "Hct", "%", "ambiguous", ""),
        ("platelets", "BCM", "51265", "platelets x 1000", "K/uL", "ambiguous", ""),
        ("bilirubin", "BCM", "50885", "total bilirubin", "mg/dL", "ambiguous", ""),
        ("alkaline_phosphatase", "BCM", "50863", "alkaline phos.", "U/L", "ambiguous", ""),
        ("inr", "BCM", "51237/51675", "PT - INR", "ratio", "ambiguous", ""),
        ("lactate", "BCM", "50813", "lactate", "mmol/L", "ambiguous", ""),
        ("alt", "BCM", "50861", "ALT (SGPT)", "U/L", "ambiguous", ""),
        ("ast", "BCM", "50878", "AST (SGOT)", "U/L", "ambiguous", ""),
        ("albumin", "BC", "50862", "albumin", "g/dL", "ambiguous", ""),
        ("calcium_total", "BC", "50893", "calcium", "mg/dL", "ambiguous", ""),
        ("magnesium", "BC", "50960", "magnesium", "mg/dL", "ambiguous", ""),
        ("phosphate", "BC", "50970", "phosphate", "mg/dL", "ambiguous", ""),
        ("ptt", "BC", "51275", "PTT", "sec", "ambiguous", ""),
        ("rdw", "BC", "51277", "RDW", "%", "ambiguous", ""),
        ("troponin_t", "BC", "51003", "troponin - T", "ng/mL", "ambiguous",
         "Most eICU sites report troponin I, a different analyte."),
        ("base_excess", "BC", "50802", "Base Excess", "mEq/L", "ambiguous", "MIMIC gas specimen type unspecified."),
        ("blood_gas_ph", "BC", "50820", "pH", "", "ambiguous", "eICU gas labels imply arterial; MIMIC does not."),
        ("blood_gas_pco2", "BC", "50818", "paCO2", "mmHg", "ambiguous", "eICU paCO2 is arterial; MIMIC any specimen."),
        ("blood_gas_po2", "BC", "50821", "paO2", "mmHg", "ambiguous", "eICU paO2 is arterial; MIMIC any specimen."),
        ("carboxyhemoglobin", "C", "50805", "Carboxyhemoglobin", "%", "ambiguous", ""),
        ("methemoglobin", "C", "50814", "Methemoglobin", "%", "ambiguous", ""),
        ("blood_gas_o2_sat", "C", "50817", "O2 Sat (%)", "%", "ambiguous", ""),
        ("ionized_calcium_bg", "C", "50808", "ionized calcium", "eICU mg/dL vs MIMIC mmol/L (x0.2495)",
         "ambiguous", "Unit conversion required."),
        ("crp", "C", "50889", "CRP", "eICU mg/dL vs MIMIC mg/L (x10)", "ambiguous", "Unit conversion required."),
        ("ck", "C", "50910", "CPK", "U/L", "ambiguous", ""),
        ("ldh", "C", "50954", "LDH", "U/L", "ambiguous", ""),
        ("total_protein", "C", "50976", "total protein", "g/dL", "ambiguous", ""),
        ("fibrinogen", "C", "51214", "fibrinogen", "mg/dL", "ambiguous", ""),
        ("lymphocytes_pct", "C", "51244", "-lymphs", "%", "ambiguous", ""),
        ("monocytes_pct", "C", "51254", "-monos", "%", "ambiguous", ""),
        ("neutrophils_pct", "C", "51256", "-polys", "%", "ambiguous", "Polys may exclude bands."),
        ("mchc", "C", "51249", "MCHC", "g/dL", "ambiguous", ""),
        ("mcv", "C", "51250", "MCV", "fL", "ambiguous", ""),
    ]],
    ("ntprobnp", "C", "labevents 50963 NT-proBNP", None, "", "unavailable", "eICU has BNP, a different assay."),
    ("neutrophils_abs", "C", "labevents 52075 absolute neutrophils", None, "", "unavailable", ""),
    ("rdw_sd", "C", "labevents 52172 RDW-SD", None, "", "unavailable", ""),
    # --- infusions ---------------------------------------------------------------
    ("vasoactive_start", "BC", "inputevents positive-rate start of 7 vasoactives, start and storetime in window",
     ("infusion", {"group": "vaso"}), "drugrate > 0; drug from drugname", "ambiguous",
     "infusionDrug has one 'entered' offset and stores rate snapshots, not start events."),
    ("sedative_start", "C", "inputevents positive-rate start of 9 sedatives/paralytics",
     ("infusion", {"group": "sed"}), "drugrate > 0", "ambiguous", "As above."),
    # --- other chart indicators ----------------------------------------------------
    ("rhythm", "C", "chartevents 220048 heart rhythm", pe(r"/HR Rhythm/"), "sinus / dysrhythmia ...", "ambiguous",
     "Physician exam entry; vocabulary does not match MIMIC rhythm labels."),
    ("skin_temp_color", "C", "chartevents 224027/224028 skin temperature and color", na("Skin Color/Temp"),
     "", "ambiguous", "Feed limited."),
    ("edema", "C", "chartevents 224862 edema (2-8 mm)", na("Edema"), "different grading", "ambiguous", ""),
    ("activity_tolerance", "C", "chartevents 224086 activity tolerance", None, "", "unavailable", ""),
    ("medical_cv_history", "C", "chartevents 225059/225811 charted medical and cardiovascular history",
     ("history", {}), "pastHistory paths", "ambiguous",
     "Concept-level map is possible (hypertension, CHF, COPD ...), but item lists differ."),
    # --- static and admission context ------------------------------------------------
    ("age", "BCS", "patients anchor_age shifted to admission year, >89 -> 90", ("static_age", {}),
     "'> 89' -> 90", "verified_equivalent", "Both sources cap at 90."),
    ("gender_numeric", "BCS", "patients gender M=1 F=0", ("static_gender", {}), "Male=1 Female=0",
     "verified_equivalent", ""),
    ("hours_in_hospital_before_icu", "BC", "(icu intime - admittime) hours, negative -> missing",
     ("static_hosp_hours", {}), "-hospitaladmitoffset/60", "verified_equivalent",
     "Same definition; positive offsets become missing as in MIMIC."),
    ("first_careunit", "BC", "icustays first_careunit (9 MIMIC unit names)", ("static_unit", {}), "", "ambiguous",
     "eICU unittype names differ from all 9 training levels; unmapped levels encode as all-zero."),
    ("admission_location", "BC", "admissions admission_location (11 levels)", ("static_admit_source", {}),
     "", "ambiguous", "hospitaladmitsource vocabulary differs."),
    ("admission_type", "BC", "admissions admission_type (9 levels)", None, "", "unavailable",
     "No eICU field. APACHE elective-surgery flag is a different concept."),
    ("prior_history_codes", "S", "prev_dx_* ICD chapter counts, prior_metastatic_cancer, has_prior_diagnoses",
     None, "", "unavailable",
     "No billing codes from earlier admissions. Constant in the MIMIC course extract, so the frozen models ignore it."),
    ("bmi", "S", "height/weight in window", None, "", "unavailable",
     "Missing for every MIMIC stay; constant input to the frozen MAFNet."),
]

TIME_DOC = {
    "nurseCharting": ("nursingchartoffset (charted)", "nursingchartentryoffset (entered)"),
    "lab": ("labresultoffset (specimen drawn)", "labresultrevisedoffset (revised value entered; proxy, no result time)"),
    "respiratoryCharting": ("respchartoffset (charted)", "respchartentryoffset (entered)"),
    "nurseAssessment": ("nurseassessoffset (charted)", "nurseassessentryoffset (entered)"),
    "physicalExam": ("unknown", "physicalexamoffset (entered); assumed available at entry"),
    "infusionDrug": ("unknown", "infusionoffset (entered); assumed available at entry"),
    "pastHistory": ("pasthistoryoffset", "pasthistoryenteredoffset (entered)"),
    "vitalPeriodic": ("observationoffset (5-min median)", "none; assumed available at observation"),
    "sedation_rass": ("nursingchartoffset (charted)", "nursingchartentryoffset (entered)"),
    "pupil_reactivity": ("nurseassessoffset", "nurseassessentryoffset"), "pupil_size": ("nurseassessoffset", "nurseassessentryoffset"),
    "strength": ("nurseassessoffset", "nurseassessentryoffset"), "infusion": ("unknown", "infusionoffset (entered)"),
    "history": ("pasthistoryoffset", "pasthistoryenteredoffset"),
}
NUMERIC_EXAMS = {"gcs_eye", "gcs_verbal", "gcs_motor", "rass"}


def derived_inputs(family, members, mimic_def):
    parts = []
    numeric = mimic_def.startswith("labevents") or family in NUMERIC_EXAMS or "chartevents 22" in mimic_def and         family not in {"pupil_reactivity", "consciousness", "gag_cough_reflex", "oxygen_device", "follows_commands"}
    if "B" in members:
        parts.append(f"{family}__first/last/min/max/mean/count" if numeric else f"{family} multi-hot or static")
    if "C" in members and "B" not in members:
        parts.append(f"added__{family}[_rank]__first/last/min/max/mean/count or chart__{family}__<state>")
    if "M" in members:
        parts.append("MAFNet 15-min channel (vitals last/min/max, labs last; feeds derived flags)")
    if "S" in members:
        parts.append("MAFNet static branch")
    return "; ".join(parts)


def crosswalk_markdown(frame):
    lines = ["| Family | Members | MIMIC source | eICU source | Units / conversion | Observation time | Availability time "
             "| Model inputs | Stays with value by h6 (n, %) | Feed hospitals (of 186) | % given feed "
             "| Hospitals where entry = observation for every in-window row | Status | Notes |",
             "|" + "---|" * 14]
    for _, r in frame.iterrows():
        kind = r.eicu_source.split(" ")[0]
        obs, avail = TIME_DOC.get(kind, ("patient table (admission)", "known at unit admission")
                                  if kind.startswith("static") else ("-", "-"))
        fh = "" if pd.isna(r.get("feed_hospitals")) else int(r.feed_hospitals)
        gf = "" if pd.isna(r.get("pct_with_value_given_feed")) else r.pct_with_value_given_feed
        flat = r.get("hospitals_entry_always_equals_observation")
        share = r.pct_of_stays_with_value_at_those_hospitals
        flat = "" if pd.isna(flat) else (f"{int(flat)} of {int(r.hospitals_with_in_window_rows)}"
                                         + ("" if pd.isna(share) else f" ({share}% of stays with value)"))
        cov = f"{r.stays_with_value} ({r.pct_of_eligible}%)" if not pd.isna(r.pct_of_eligible) else str(r.stays_with_value)
        cells = [r.family, r.members, r.mimic_definition, r.eicu_source.replace("|", "/"), r.conversion_or_units,
                 obs, avail, derived_inputs(r.family, r.members, r.mimic_definition), cov, fh, gf, flat,
                 r.status.replace("_", " "), r.notes]
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
    return "\n".join(lines) + "\n"


RANKS = {"braden": r"^(\d)\.", "strength": r"^\+(\d)"}


def load(demo: Path, name, **kw):
    return pd.read_csv(demo / f"{name}.csv.gz", low_memory=False, **kw)


def filter_rows(frame, criteria):
    mask = pd.Series(True, index=frame.index)
    for key, value in criteria.items():
        if key.endswith("~"):
            mask &= frame[key[:-1]].astype("string").str.contains(value, case=False, regex=True).fillna(False)
        elif key.endswith(">0"):
            mask &= pd.to_numeric(frame[key[:-2]], errors="coerce").gt(0)
        else:
            mask &= frame[key].eq(value)
    return frame.loc[mask]


def source_rows(tables, selector):
    """Rows for one crosswalk selector, with a ``value`` column (numeric or text)."""
    kind, crit = selector
    if kind in TABLES:
        rows = filter_rows(tables[kind], crit).copy()
        val = {"nurseCharting": "nursingchartvalue", "lab": "labresult", "respiratoryCharting": "respchartvalue",
               "nurseAssessment": "cellattributevalue", "physicalExam": "physicalexampath",
               "infusionDrug": "drugrate", "vitalPeriodic": "heartrate"}[kind]
        rows["value"] = rows[val]
        return kind, rows
    if kind == "sedation_rass":
        rows = paired_sedation_scores(tables["nurseCharting"])
        return "nurseCharting", rows.loc[rows["value"].notna()]
    if kind in {"pupil_reactivity", "pupil_size"}:
        rows = filter_rows(tables["nurseAssessment"], {"celllabel": "Pupils"})
        rows = rows.loc[rows.cellattribute.isin(["Left", "Right"])].copy()
        text = rows.cellattributevalue.astype("string").str.lower().str.strip()
        keep = text.isin(["brisk", "sluggish", "nonreactive", "non-reactive", "fixed"]) if kind == "pupil_reactivity" \
            else text.str.match(r"^\d+\s*mm$").fillna(False)
        rows["value"] = text
        return "nurseAssessment", rows.loc[keep]
    if kind == "strength":
        rows = filter_rows(tables["nurseAssessment"], {"celllabel": "Motor Strength"})
        rows = rows.loc[rows.cellattribute.isin(["RUE", "LUE", "RLE", "LLE"])].copy()
        rows["value"] = rows.cellattributevalue
        return "nurseAssessment", rows
    if kind == "infusion":
        pats = VASO if crit["group"] == "vaso" else SEDS
        rows = tables["infusionDrug"]
        rows = rows.loc[pd.to_numeric(rows.drugrate, errors="coerce").gt(0)]
        hit = rows.drugname.astype("string").str.lower().str.contains("|".join(pats.values()), regex=True).fillna(False)
        rows = rows.loc[hit].copy()
        rows["value"] = 1.0
        return "infusionDrug", rows
    if kind == "history":
        rows = tables["pastHistory"].copy()
        rows["value"] = rows.pasthistorypath
        return "pastHistory", rows
    raise KeyError(kind)


def small(n):
    return 0 < n < MIN_CELL


def suppress(n):
    return f"<{MIN_CELL}" if small(n) else int(n)


def pct(n, d):
    """Percentage, blanked whenever the numerator or denominator describes fewer than MIN_CELL stays."""
    if not d or small(n) or small(d):
        return None
    return round(100 * n / d, 1)


def numeric_summary(values, stays):
    """Quantiles of per-stay means; only when at least MIN_CELL stays contribute."""
    v = pd.to_numeric(values, errors="coerce")
    per_stay = v.groupby(np.asarray(stays)).mean().dropna()
    if len(per_stay) < MIN_CELL:
        return None
    return {"p5": round(float(per_stay.quantile(.05)), 3), "median": round(float(per_stay.median()), 3),
            "p95": round(float(per_stay.quantile(.95)), 3)}


def coverage(tables, patient, cohort, selector, family):
    """Six-hour coverage of one source observation among eligible stays."""
    n = len(cohort)
    hospital = patient.set_index("patientunitstayid").hospitalid
    if selector[0].startswith("static_"):
        index = patient.set_index("patientunitstayid").loc[cohort.stay_id]
        values = {"static_age": age_years(index.age), "static_gender": index.gender.map({"Male": 1, "Female": 0}),
                  "static_hosp_hours": (-index.hospitaladmitoffset / 60).where(lambda s: s >= 0),
                  "static_unit": index.unittype, "static_admit_source": index.hospitaladmitsource}[selector[0]]
        k = int(values.notna().sum())
        rng = numeric_summary(values, values.index) if selector[0] in {"static_age", "static_hosp_hours"} else None
        return {"stays_with_value": suppress(k), "pct_of_eligible": pct(k, n), "feed_hospitals": None,
                "value_range": rng}
    table, rows = source_rows(tables, selector)
    feed_hosp = set(rows.patientunitstayid.map(hospital).dropna())
    offset, entry = TABLES[table]
    out = eligible_observations(rows.drop(columns=["value"]).assign(value_=rows["value"].to_numpy()),
                                cohort, offset_col=offset, entry_col=entry, policy=POLICY[table],
                                source="lab" if table == "lab" else "chart")
    if family.endswith("[physicalExam]"):
        out["value_"] = pd.to_numeric(out.value_.astype("string").str.extract(r"/(\d)$", expand=False))
    if family.endswith("[Best Response]"):
        out["value_"] = pd.to_numeric(out.value_.astype("string").str.extract(r"^\s*(\d)", expand=False))
    if family in RANKS:
        out["value_"] = pd.to_numeric(out.value_.astype("string").str.extract(RANKS[family], expand=False))
    kept = out.loc[out.exclusion_reason.isna()]
    if family.split(" ")[0] in {"gcs_eye", "gcs_verbal", "gcs_motor", "heart_rate", "resp_rate", "sbp", "dbp",
                                "cuff_map", "map", "arterial_sbp", "arterial_dbp", "temp", "spo2", "rass"}:
        kept = kept.loc[numeric_or_nan(kept.value_).notna()]
    if family == "fio2_percent":
        v = numeric_or_nan(kept.value_)
        kept = kept.assign(value_=v.where(~v.between(0.2, 1), v * 100)).loc[lambda d: d.value_.between(20, 100)]
    k = kept.stay_id.nunique()
    in_window = out.loc[out.minute.between(0, CUTOFF_MINUTES)]
    late_stays = in_window.loc[in_window.exclusion_reason.eq("available_after_cutoff"), "stay_id"].nunique()
    eligible_hosp = cohort.stay_id.map(hospital)
    feed_stays = int(eligible_hosp.isin(feed_hosp).sum())
    result = {
        "stays_with_value": suppress(k), "pct_of_eligible": pct(k, n),
        "feed_hospitals": len(feed_hosp), "eligible_stays_in_feed_hospitals": suppress(feed_stays),
        "pct_with_value_given_feed": pct(k, feed_stays),
        "stays_with_in_window_row_entered_after_cutoff": suppress(late_stays),
        "value_range": numeric_summary(kept.value_, kept.stay_id)
        if table not in {"nurseAssessment", "pastHistory", "infusionDrug"} else None,
    }
    if entry:
        lag = pd.to_numeric(rows[entry], errors="coerce") - pd.to_numeric(rows[offset], errors="coerce")
        result["entry_lag_minutes_median"] = float(lag.median()) if lag.notna().any() else None
        # Is the entry time informative? A hospital whose every in-window row has entry == observation
        # cannot reveal late documentation, so availability there is assumed, not observed.
        win = in_window.assign(hosp=in_window.stay_id.map(hospital),
                               same=in_window.storetime.eq(in_window.charttime))
        by_hosp = win.groupby("hosp").same.mean()
        flat = set(by_hosp.index[by_hosp.eq(1.0)])
        flat_stays = kept.stay_id.map(hospital).isin(flat)
        k_flat = kept.loc[flat_stays, "stay_id"].nunique()
        result.update({
            "hospitals_entry_always_equals_observation": len(flat),
            "hospitals_with_in_window_rows": int(by_hosp.size),
            "stays_with_value_at_those_hospitals": suppress(k_flat),
            "pct_of_stays_with_value_at_those_hospitals": pct(k_flat, k),
        })
    if table == "lab":  # sensitivity: treat draw time as available
        alt = eligible_observations(rows.drop(columns=["value"]), cohort, offset_col=offset, entry_col=None,
                                    policy="observation_time", source="lab")
        k2 = alt.loc[alt.exclusion_reason.isna()].stay_id.nunique()
        result["pct_if_draw_time_available"] = pct(k2, n)
    return result


def cohort_flow(patient, records, **kwargs):
    index, flow = select_index_stays(patient, **kwargs)
    cohort, counts = eligible_cohort(index, records)
    flow.update(counts)
    unamb = index.loc[~index.ambiguous_hospital_order & ~index.index_visit_not_1]
    cohort_u, counts_u = eligible_cohort(unamb, records)
    flow["unambiguous_first_stays"] = int(len(unamb))
    flow["unambiguous_final_cohort"] = counts_u["final_cohort"]
    flow["unambiguous_deaths"] = counts_u["deaths"]
    flow["ambiguous_among_final_cohort"] = int(cohort.stay_id.isin(
        index.loc[index.ambiguous_hospital_order | index.index_visit_not_1, "patientunitstayid"]).sum())
    flow["stays_with_unit_discharge_exactly_360"] = int(
        pd.to_numeric(index.unitdischargeoffset, errors="coerce").eq(CUTOFF_MINUTES).sum())
    return index, cohort, cohort_u, flow


def outcome_checks(patient):
    hs = patient.groupby("patienthealthsystemstayid")
    unit_dead = patient.unitdischargestatus.eq("Expired")
    return {
        "hospitalizations": int(patient.patienthealthsystemstayid.nunique()),
        "hospitalizations_with_inconsistent_status": int((hs.hospitaldischargestatus.nunique(dropna=False) > 1).sum()),
        "unit_stays_missing_hospital_status": int(patient.hospitaldischargestatus.isna().sum()),
        "unit_expired_but_hospital_not_expired": int((unit_dead & ~patient.hospitaldischargestatus.eq("Expired")).sum()),
        "expired_with_death_location_mismatch": int((patient.hospitaldischargestatus.eq("Expired")
                                                     & ~patient.hospitaldischargelocation.eq("Death")).sum()),
        "patients_with_multiple_hospitalizations": int((patient.groupby("uniquepid").patienthealthsystemstayid.nunique() > 1).sum()),
        "patients_with_2plus_hospitalizations_in_same_year": int(
            patient.groupby(["uniquepid", "hospitaldischargeyear"]).patienthealthsystemstayid.nunique().gt(1)
            .groupby(level=0).any().sum()),
        "hospitalizations_missing_unit_visit_1": int((hs.unitvisitnumber.min() != 1).sum()),
        "unit_stays_with_positive_hospitaladmitoffset": int(pd.to_numeric(patient.hospitaladmitoffset).gt(0).sum()),
        "distinct_hospitalid": int(patient.hospitalid.nunique()),
        "min_unit_stays_per_hospitalid": int(patient.groupby("hospitalid").size().min()),
        # Identifier shape only (no identifier values): re-keyed IDs are usually dense 1..n.
        "patientunitstayid_density": round(patient.patientunitstayid.nunique() / float(
            patient.patientunitstayid.max() - patient.patientunitstayid.min() + 1), 6),
        "patienthealthsystemstayid_density": round(patient.patienthealthsystemstayid.nunique() / float(
            patient.patienthealthsystemstayid.max() - patient.patienthealthsystemstayid.min() + 1), 6),
        "hospitalid_density": round(patient.hospitalid.nunique() / float(
            patient.hospitalid.max() - patient.hospitalid.min() + 1), 3),
        "uniquepid_pattern_ddd-digits_share": float(patient.uniquepid.astype(str).str.fullmatch(r"\d{3}-\d+").mean()),
        "uniquepid_distinct_3digit_prefixes": int(patient.uniquepid.astype(str).str[:3].nunique()),
        "unittype_counts": {k: suppress(v) for k, v in patient.unittype.value_counts().items()},
        "unitstaytype_counts": {k: suppress(v) for k, v in patient.unitstaytype.value_counts().items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mimic-features", type=Path, help="local bedside features.parquet (aggregate medians only)")
    args = parser.parse_args()
    demo = args.demo_dir
    patient = load(demo, "patient")
    tables = {name: load(demo, name) for name in TABLES if name != "vitalPeriodic"}
    vitals = load(demo, "vitalPeriodic", usecols=["patientunitstayid", "observationoffset", "heartrate"])
    tables["vitalPeriodic"] = vitals
    aper = load(demo, "vitalAperiodic", usecols=["patientunitstayid"])
    records = set(tables["nurseCharting"].patientunitstayid) | set(vitals.patientunitstayid) | set(aper.patientunitstayid)

    index, cohort, cohort_u, flow = cohort_flow(patient, records)
    _, _, _, flow_no_stepdown = cohort_flow(patient, records, exclude_stay_types=("stepdown/other",))
    lag_tables = {}
    for name, (off, ent) in TABLES.items():
        if ent and name in tables and name != "vitalPeriodic":
            t = tables[name]
            lag = pd.to_numeric(t[ent], errors="coerce") - pd.to_numeric(t[off], errors="coerce")
            lag_tables[name] = {"rows": int(len(t)), "entry_lag_median_min": float(lag.median()),
                                "entry_lag_p90_min": float(lag.quantile(.9)),
                                "pct_entry_before_observation": pct(int((lag < 0).sum()), len(t))}
    mimic = None
    if args.mimic_features:
        x = pd.read_parquet(args.mimic_features)
        x = x.loc[x.split == "train"]
        mimic = {c.split("__")[0]: float(x[c].median()) for c in x.columns if c.endswith("__mean")}

    rows = []
    for denominator, frame in (("all_first_stays", cohort), ("unambiguous", cohort_u)):
        # Both denominators are computed; only the all-first-stays rows are written, so the
        # 216-stay difference cannot be recovered cell by cell.
        for family, members, mimic_def, selector, conversion, status, note in SPEC:
            row = {"family": family, "members": members, "status": status, "denominator": denominator,
                   "eligible_stays": len(frame), "mimic_definition": mimic_def, "conversion_or_units": conversion,
                   "notes": note}
            if selector is None:
                row.update({"eicu_source": "none", "stays_with_value": 0, "pct_of_eligible": 0.0})
            else:
                row["eicu_source"] = f"{selector[0]} {json.dumps(selector[1])}" if selector[1] else selector[0]
                row.update(coverage(tables, patient, frame, selector, family))
            if mimic and family in mimic:
                row["mimic_train_median_of_stay_mean"] = mimic[family]
            rows.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "eICU-CRD demo v2.0.1 (PhysioNet, ODbL)", "cutoff_minutes": CUTOFF_MINUTES,
        "cohort_flow": flow, "cohort_flow_excluding_stepdown_other": flow_no_stepdown,
        "outcome_and_key_checks": outcome_checks(patient), "entry_lags": lag_tables,
        "suppression": f"counts 1-{MIN_CELL - 1} reported as <{MIN_CELL}",
    }
    for key in ("cohort_flow", "cohort_flow_excluding_stepdown_other", "outcome_and_key_checks"):
        summary[key] = {k: suppress(v) if isinstance(v, int) else v for k, v in summary[key].items()}
    full = pd.DataFrame(rows)
    a = full.loc[full.denominator.eq("all_first_stays")].set_index("family").pct_of_eligible
    u = full.loc[full.denominator.eq("unambiguous")].set_index("family").pct_of_eligible
    summary["unambiguous_vs_all_max_abs_pct_point_difference"] = float((a - u).abs().max())
    (args.output_dir / "demo_aggregates.json").write_text(json.dumps(summary, indent=2, default=str))
    frame = full.loc[full.denominator.eq("all_first_stays")].copy()
    frame["value_range"] = frame["value_range"].map(lambda v: json.dumps(v) if isinstance(v, dict) else "")
    frame.to_csv(args.output_dir / "crosswalk_coverage.csv", index=False)
    (args.output_dir / "crosswalk_table.md").write_text(
        crosswalk_markdown(frame), encoding="utf-8")
    print(json.dumps(summary["cohort_flow"], indent=1))
    view = frame.loc[:, ["family", "status", "pct_of_eligible", "feed_hospitals", "pct_with_value_given_feed",
                      "hospitals_entry_always_equals_observation", "pct_of_stays_with_value_at_those_hospitals"]]
    print(view.to_string(index=False))


if __name__ == "__main__":
    main()
