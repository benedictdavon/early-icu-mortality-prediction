"""Build and partition eligible first stays with a shared patient identity namespace."""

import pandas as pd


KEYS = ["subject_id", "hadm_id", "stay_id"]


def split_counts(frame):
    return {
        "patients": len(frame),
        "deaths": int(frame.mortality.sum()),
        "prevalence": float(frame.mortality.mean()) if len(frame) else None,
    }


def verify_shared_identities(left, right):
    """Fail on reused stay/admission keys that assign contradictory identities."""
    for key, columns in (("stay_id", ["subject_id", "hadm_id"]), ("hadm_id", ["subject_id"])):
        fields = [key, *columns]
        mappings = pd.concat([left[fields], right[fields]], ignore_index=True).drop_duplicates()
        if mappings[fields].isna().any().any() or mappings[key].duplicated().any():
            raise ValueError(f"Missing or contradictory identities for {key}")


def verify_first_stays(frame):
    for column in ("subject_id", "stay_id"):
        if frame[column].isna().any() or frame[column].duplicated().any():
            raise ValueError(f"Expected exactly one first stay per patient with unique {column}")


def build_eligible(raw):
    """Reuse the corrected eligibility and label functions with a streaming chart scan."""
    from cohort_selection import filter_eligible_stays, filter_first_stays, load_icustays, load_patient_dod
    from feature_extraction.labels import add_mortality_labels

    stays, patient_count = load_icustays(raw / "icu")
    verify_shared_identities(stays, stays)
    if stays.stay_id.duplicated().any() or stays.intime.isna().any():
        raise ValueError("Raw ICU stays require distinct stay IDs and known admission times")
    first, _, repeats = filter_first_stays(stays, patient_count)
    minima = []
    for chunk in pd.read_csv(raw / "icu/_chartevents.csv", usecols=["stay_id", "charttime"],
                             chunksize=500_000):
        relevant = chunk.loc[chunk.stay_id.isin(first.stay_id)].copy()
        relevant["charttime"] = pd.to_datetime(relevant.charttime)
        minima.append(relevant.groupby("stay_id").charttime.min())
    if minima:
        earliest = pd.concat(minima).groupby(level=0).min().rename("earliest_record").reset_index()
    else:
        earliest = first[["stay_id"]].iloc[:0].assign(earliest_record=pd.NaT)
    admissions = pd.read_csv(raw / "hosp/_admissions.csv",
                             usecols=["subject_id", "hadm_id", "deathtime", "hospital_expire_flag"])
    patients = load_patient_dod(raw / "hosp")
    cohort, flow = filter_eligible_stays(first, earliest, admissions, patients)
    cohort = add_mortality_labels(cohort, raw / "label", admissions=admissions)
    verify_first_stays(cohort)
    return cohort, stays, {"raw_icu_stays": len(stays), "repeat_stays": repeats, **flow}


def unseen_patients(eligible, histories):
    """Exclude patients in any prior partition, including prior cohort exports."""
    verify_first_stays(eligible)
    for historical in histories:
        verify_shared_identities(eligible, historical)
    seen = set().union(*(set(frame.subject_id) for frame in histories))
    new = eligible.loc[~eligible.subject_id.isin(seen)].copy()
    return new, len(eligible) - len(new)


def landmark_cohort(raw):
    """Rebuild the six-hour risk set without consulting chart records."""
    from cohort_selection import filter_first_stays, load_icustays, load_patient_dod
    from feature_extraction.labels import add_mortality_labels

    stays, count = load_icustays(raw / "icu")
    first, _, _ = filter_first_stays(stays, count)
    admissions = pd.read_csv(raw / "hosp/_admissions.csv", parse_dates=["deathtime"],
                             usecols=["subject_id", "hadm_id", "deathtime", "hospital_expire_flag"])
    rows = first.merge(admissions, on=["subject_id", "hadm_id"], validate="many_to_one", how="left",
                       indicator=True)
    if not rows._merge.eq("both").all() or rows.intime.isna().any():
        raise ValueError("Cannot establish six-hour eligibility for unlinked or undated stays")
    patients = load_patient_dod(raw / "hosp")
    if patients is not None:
        rows = rows.merge(patients, on="subject_id", how="left", validate="many_to_one")
    cohort = rows.loc[at_six_hour_landmark(rows), first.columns].copy()
    verify_first_stays(cohort)
    return add_mortality_labels(cohort, raw / "label", admissions=admissions)


def at_six_hour_landmark(rows):
    from feature_extraction.prediction_time import prediction_time

    cutoff = prediction_time(rows.intime)
    eligible = rows.outtime.ge(cutoff) & ~rows.deathtime.lt(cutoff)
    if "dod" in rows:
        eligible &= ~rows.dod.dt.normalize().lt(cutoff.dt.normalize())
    return eligible


def reserve_new_patients(new, holdout_fraction=0.5, seed=173):
    from sklearn.model_selection import train_test_split

    verify_first_stays(new)
    ordered = new.sort_values("subject_id").reset_index(drop=True)
    if ordered.empty:
        return ordered.assign(split=pd.Series(dtype="string"))
    if not 0 < holdout_fraction < 1:
        raise ValueError("Holdout fraction must be between zero and one")
    expansion, fresh = train_test_split(
        ordered, test_size=holdout_fraction, stratify=ordered.mortality, random_state=seed,
    )
    if fresh.mortality.nunique() != 2:
        raise ValueError("Fresh holdout requires both outcome classes")
    return pd.concat([expansion.assign(split="expansion"), fresh.assign(split="fresh")]).sort_index()
