import os
import pandas as pd
import re
import numpy as np
from datetime import timedelta

def extract_demographics(cohort, hosp_path):
    """Extract demographic features including age and gender."""
    print("Extracting demographic features...")

    # Load patients table
    patients = pd.read_csv(
        os.path.join(hosp_path, "_patients.csv"),
        usecols=["subject_id", "gender", "anchor_age", "anchor_year"],
    )

    # Load admissions for timestamp data
    admissions = pd.read_csv(
        os.path.join(hosp_path, "_admissions.csv"),
        usecols=["subject_id", "hadm_id", "admittime"],
    )
    admissions["admittime"] = pd.to_datetime(admissions["admittime"])
    admissions["admittime_year"] = admissions["admittime"].dt.year

    # Convert gender to numeric (1 for M, 0 for F)
    patients["gender_numeric"] = patients["gender"].map({"M": 1, "F": 0})

    # Merge patients with cohort
    features = cohort.merge(patients, on="subject_id", how="left")

    # Merge with admissions to get admission time
    features = features.merge(
        admissions[["subject_id", "hadm_id", "admittime", "admittime_year"]],
        on=["subject_id", "hadm_id"],
        how="left",
    )

    # Calculate age at admission time
    features["age"] = features["anchor_age"] + (
        features["admittime_year"] - features["anchor_year"]
    )

    # Cap ages above 89 at 90 (for de-identification)
    features.loc[features["age"] > 89, "age"] = 90

    # Keep track of feature extraction progress
    print(
        f"Extracted demographic features for {features['subject_id'].nunique()} unique subjects"
    )

    return features


def eligible_prior_admissions(cohort, admissions):
    """Return (stay_id, hadm_id) pairs for the completed prior admissions of each stay.

    An admission is eligible history for an index ICU stay only if it belongs to the
    same subject, is not the index hospitalization, has a known discharge time, and was
    discharged strictly before the ICU admission. Diagnoses are billing codes assigned
    at discharge, so admissions that overlap the ICU admission would leak future
    information into the features.
    """
    stays = cohort[["stay_id", "subject_id", "hadm_id", "intime"]].copy()
    stays["intime"] = pd.to_datetime(stays["intime"])

    prior = admissions[["subject_id", "hadm_id", "dischtime"]].copy()
    prior["dischtime"] = pd.to_datetime(prior["dischtime"], errors="coerce")
    prior = prior.rename(columns={"hadm_id": "prior_hadm_id"})

    pairs = stays.merge(prior, on="subject_id", how="inner")
    eligible = (
        pairs["prior_hadm_id"].ne(pairs["hadm_id"])
        & pairs["dischtime"].notna()
        & (pairs["dischtime"] < pairs["intime"])
    )
    return (
        pairs.loc[eligible, ["stay_id", "prior_hadm_id"]]
        .rename(columns={"prior_hadm_id": "hadm_id"})
        .drop_duplicates()
        .reset_index(drop=True)
    )


def eligible_prior_diagnoses(cohort, admissions, diagnoses):
    """Return diagnosis rows from each stay's eligible prior admissions, with stay_id."""
    pairs = eligible_prior_admissions(cohort, admissions)
    pairs = pairs.merge(cohort[["stay_id", "subject_id"]], on="stay_id", how="left")
    return pairs.merge(diagnoses, on=["subject_id", "hadm_id"], how="inner")


def extract_prior_diagnoses(features, hosp_path):
    """Extract information about prior diagnoses with ICD chapter categorization."""
    # Load admissions and diagnoses tables
    admissions = pd.read_csv(
        os.path.join(hosp_path, "_admissions.csv"),
        usecols=["subject_id", "hadm_id", "dischtime"],
    )
    diagnoses = pd.read_csv(
        os.path.join(hosp_path, "_diagnoses_icd.csv"),
        usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
    )
    return build_prior_diagnosis_features(features, admissions, diagnoses)


def build_prior_diagnosis_features(cohort, admissions, diagnoses):
    """Build prior-diagnosis features per stay from its completed prior admissions.

    Returns one row per stay_id in cohort. Stays without eligible history get zeros.
    """
    # ICD code categorization functions
    def map_icd9_to_chapter(icd_code_str):
        """Map ICD-9 code to clinical chapter"""
        if pd.isna(icd_code_str):
            return "unknown"
        icd_code_str = str(icd_code_str).upper()

        # Handle V and E codes
        if any(prefix in icd_code_str for prefix in ["V", "E"]):
            return "other_icd9"

        # Process numeric codes
        try:
            numeric_part = int(re.match(r"([0-9]+)", icd_code_str).group(1))
            if 1 <= numeric_part <= 139:
                return "infectious_parasitic"
            if 140 <= numeric_part <= 239:
                return "neoplasms"
            if 240 <= numeric_part <= 279:
                return "endocrine_metabolic"
            if 280 <= numeric_part <= 289:
                return "blood_disorders"
            if 290 <= numeric_part <= 319:
                return "mental_disorders"
            if 320 <= numeric_part <= 389:
                return "nervous_sensory"
            if 390 <= numeric_part <= 459:
                return "circulatory"
            if 460 <= numeric_part <= 519:
                return "respiratory"
            if 520 <= numeric_part <= 579:
                return "digestive"
            if 580 <= numeric_part <= 629:
                return "genitourinary"
            if 630 <= numeric_part <= 679:
                return "pregnancy_childbirth"
            if 680 <= numeric_part <= 709:
                return "skin_subcutaneous"
            if 710 <= numeric_part <= 739:
                return "musculoskeletal_connective"
            if 740 <= numeric_part <= 759:
                return "congenital_anomalies"
            if 760 <= numeric_part <= 779:
                return "perinatal_conditions"
            if 780 <= numeric_part <= 799:
                return "symptoms_signs_illdefined"
            if 800 <= numeric_part <= 999:
                return "injury_poisoning"
            return "other_icd9"
        except:
            return "other_icd9"

    def map_icd10_to_chapter(icd_code_str):
        """Map ICD-10 code to clinical chapter"""
        if pd.isna(icd_code_str):
            return "unknown"
        icd_code_str = str(icd_code_str).upper()

        if "A" <= icd_code_str[0] <= "B":
            return "infectious_parasitic"
        if icd_code_str[0] == "C" or (
            icd_code_str[0] == "D" and "0" <= icd_code_str[1] <= "4"
        ):
            return "neoplasms"
        if icd_code_str[0] == "D" and "5" <= icd_code_str[1] <= "9":
            return "blood_disorders"
        if icd_code_str[0] == "E":
            return "endocrine_metabolic"
        if icd_code_str[0] == "F":
            return "mental_disorders"
        if icd_code_str[0] == "G":
            return "nervous_sensory"
        if icd_code_str[0] == "H" and "0" <= icd_code_str[1] <= "5":
            return "nervous_sensory"  # eye
        if icd_code_str[0] == "H" and "6" <= icd_code_str[1] <= "9":
            return "nervous_sensory"  # ear
        if icd_code_str[0] == "I":
            return "circulatory"
        if icd_code_str[0] == "J":
            return "respiratory"
        if icd_code_str[0] == "K":
            return "digestive"
        if icd_code_str[0] == "L":
            return "skin_subcutaneous"
        if icd_code_str[0] == "M":
            return "musculoskeletal_connective"
        if icd_code_str[0] == "N":
            return "genitourinary"
        if icd_code_str[0] == "O":
            return "pregnancy_childbirth"
        if icd_code_str[0] == "P":
            return "perinatal_conditions"
        if icd_code_str[0] == "Q":
            return "congenital_anomalies"
        if icd_code_str[0] == "R":
            return "symptoms_signs_illdefined"
        if "S" <= icd_code_str[0] <= "T":
            return "injury_poisoning"
        if "V" <= icd_code_str[0] <= "Y":
            return "external_causes"
        if icd_code_str[0] == "Z":
            return "factors_health_status"
        return "other_icd10"

    icd_chapters = [
        "infectious_parasitic",
        "neoplasms",
        "endocrine_metabolic",
        "blood_disorders",
        "mental_disorders",
        "nervous_sensory",
        "circulatory",
        "respiratory",
        "digestive",
        "genitourinary",
        "pregnancy_childbirth",
        "skin_subcutaneous",
        "musculoskeletal_connective",
        "congenital_anomalies",
        "perinatal_conditions",
        "symptoms_signs_illdefined",
        "injury_poisoning",
        "external_causes",
        "factors_health_status",
        "other_icd9",
        "other_icd10",
        "unknown",
    ]

    prior_dx = eligible_prior_diagnoses(cohort, admissions, diagnoses)
    prior_dx["icd_chapter"] = [
        map_icd9_to_chapter(code)
        if version == 9
        else (map_icd10_to_chapter(code) if version == 10 else "unknown")
        for code, version in zip(prior_dx["icd_code"], prior_dx["icd_version"])
    ]

    stay_ids = cohort["stay_id"].drop_duplicates().to_numpy()
    totals = prior_dx.groupby("stay_id").size().reindex(stay_ids, fill_value=0)
    chapter_counts = (
        prior_dx.groupby(["stay_id", "icd_chapter"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=stay_ids, columns=icd_chapters, fill_value=0)
    )

    prior_dx_df = pd.DataFrame({"stay_id": stay_ids})
    prior_dx_df["has_prior_diagnoses"] = (totals.to_numpy() > 0).astype(int)
    for chapter in icd_chapters:
        prior_dx_df[f"prev_dx_{chapter}_count"] = chapter_counts[chapter].to_numpy()
    prior_dx_df["prev_dx_count_total"] = totals.to_numpy()

    print(f"Extracted prior diagnosis information for {len(prior_dx_df)} stays")
    return prior_dx_df


def extract_metastatic_cancer_flag(cohort, hosp_path):
    """Extract metastatic cancer flag based on ICD diagnosis codes."""
    print("Extracting metastatic cancer flag...")

    # Load diagnoses and admissions tables
    diagnoses = pd.read_csv(
        os.path.join(hosp_path, "_diagnoses_icd.csv"),
        usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
    )
    admissions = pd.read_csv(
        os.path.join(hosp_path, "_admissions.csv"),
        usecols=["subject_id", "hadm_id", "dischtime"],
    )
    return build_metastatic_cancer_flag(cohort, admissions, diagnoses)


def build_metastatic_cancer_flag(cohort, admissions, diagnoses):
    """Flag stays whose completed prior admissions carry a metastatic cancer ICD code.

    Returns one row per stay_id in cohort with prior_metastatic_cancer (0 or 1).
    """
    # Metastatic cancer codes (Elixhauser definition). MIMIC-IV stores ICD codes
    # without dots (e.g. "1970"), so codes are normalized to dotless form and
    # matched by prefix.
    # ICD-9: 196.x-198.x secondary neoplasms, 199.0 disseminated, 199.1 other.
    icd9_prefixes = ("196", "197", "198", "1990", "1991")

    # ICD-10 codes for metastatic cancer
    icd10_metastatic = ["C77", "C78", "C79", "C7B", "C80"]

    # Flag metastatic cancer diagnoses
    def is_metastatic(icd_code, version):
        code = str(icd_code).strip().upper().replace(".", "")
        try:
            version = int(version)
        except (TypeError, ValueError):
            return False

        if version == 9:
            return code.startswith(icd9_prefixes)
        elif version == 10:
            # Check ICD-10 codes (using startswith for category)
            for metastatic_code in icd10_metastatic:
                if code.startswith(metastatic_code):
                    return True
        return False

    prior_dx = eligible_prior_diagnoses(cohort, admissions, diagnoses)
    is_flagged = pd.Series(
        [
            is_metastatic(code, version)
            for code, version in zip(prior_dx["icd_code"], prior_dx["icd_version"])
        ],
        index=prior_dx.index,
        dtype=bool,
    )
    flagged_stays = set(prior_dx.loc[is_flagged, "stay_id"])

    stay_ids = cohort["stay_id"].drop_duplicates().to_numpy()
    result = pd.DataFrame({"stay_id": stay_ids})
    result["prior_metastatic_cancer"] = result["stay_id"].isin(flagged_stays).astype(int)

    metastatic_count = result["prior_metastatic_cancer"].sum()
    print(
        f"Identified {metastatic_count} stays with metastatic cancer in completed prior admissions ({metastatic_count/len(result):.1%} of cohort)"
    )

    return result
