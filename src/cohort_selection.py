import pandas as pd
from datetime import timedelta
import json
import os

from config import hosp_path, icu_path, label_path
from feature_extraction.prediction_time import OBSERVATION_HOURS, prediction_time


def setup_directories():
    """Create output directory if it doesn't exist."""
    output_dir = os.path.join(os.path.dirname(icu_path), 'processed')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir


def load_patients(hosp_path):
    """Load all patients in the database."""
    patients = pd.read_csv(os.path.join(hosp_path, '_patients.csv'),
                          usecols=['subject_id'])
    total_patients = len(patients['subject_id'].unique())
    print(f"Total patients in MIMIC database: {total_patients}")
    return total_patients


def load_icustays(icu_path):
    """Load and preprocess ICU stays data."""
    # Load only the columns we need
    icustays = pd.read_csv(os.path.join(icu_path, '_icustays.csv'),
                        usecols=['stay_id', 'subject_id', 'hadm_id', 'intime', 'outtime'])

    print(f"Loaded {len(icustays)} ICU stays")

    # Count unique ICU patients
    icu_patients = len(icustays['subject_id'].unique())
    print(f"Patients with ICU stays: {icu_patients}")

    # Convert datetime columns
    icustays['intime'] = pd.to_datetime(icustays['intime'])
    icustays['outtime'] = pd.to_datetime(icustays['outtime'])

    return icustays, icu_patients


def filter_first_stays(icustays, icu_patients):
    """Filter to only first ICU stay for each patient.

    This runs before eligibility filtering, so an excluded first stay is never
    replaced by a later stay of the same patient.
    """
    # Step 1: Mark first ICU stay for each patient (stay_id breaks intime ties)
    icustays['icu_stay_seq'] = icustays.sort_values(['subject_id', 'intime', 'stay_id'])\
                                       .groupby('subject_id').cumcount() + 1

    # Step 2: Filter to first ICU stays only
    first_stays = icustays[icustays['icu_stay_seq'] == 1]
    first_stays_count = len(first_stays)
    # Repeat stays are ICU stays beyond each subject's first one, not unique subjects minus first stays
    # (that difference is always zero).
    multiple_stays_excluded = len(icustays) - first_stays_count
    print(f"Patients with first ICU stay only: {first_stays_count}")
    print(f"Excluded {multiple_stays_excluded} repeat ICU stays")

    return first_stays, first_stays_count, multiple_stays_excluded


def load_admissions(hosp_path):
    """Load admission death times (hadm_id, deathtime)."""
    admissions = pd.read_csv(os.path.join(hosp_path, '_admissions.csv'),
                             usecols=['hadm_id', 'deathtime'])
    admissions['deathtime'] = pd.to_datetime(admissions['deathtime'])
    return admissions


def load_patient_dod(hosp_path):
    """Load patients.dod (subject_id, dod), or return None if the file lacks it.

    dod is a calendar date in MIMIC, so it is compared at day granularity.
    """
    path = os.path.join(hosp_path, '_patients.csv')
    if 'dod' not in pd.read_csv(path, nrows=0).columns:
        print("patients.dod not found; death check uses admission deathtime only")
        return None
    patients = pd.read_csv(path, usecols=['subject_id', 'dod'])
    patients['dod'] = pd.to_datetime(patients['dod'])
    return patients


def load_earliest_records(icu_path):
    """Return one row per stay_id with its first charted record time.

    earliest_record is descriptive only; eligibility does not use it.
    """
    chartevents = pd.read_csv(os.path.join(icu_path, '_chartevents.csv'),
                              usecols=['stay_id', 'charttime'])
    chartevents['charttime'] = pd.to_datetime(chartevents['charttime'])
    print(f"Loaded chart events data")

    earliest_records = chartevents.groupby('stay_id')['charttime'].min().reset_index()
    return earliest_records.rename(columns={'charttime': 'earliest_record'})


def _require_unique(df, key, name):
    if df[key].duplicated().any():
        raise ValueError(f"{name} has duplicate {key} values; merge would change row counts")


def filter_eligible_stays(first_stays, earliest_records, admissions, patients=None):
    """Apply eligibility rules at the prediction time (intime + OBSERVATION_HOURS).

    Pure function over DataFrames. ``first_stays`` must already hold one row per
    subject (see filter_first_stays).

    Inputs:
        first_stays: stay_id, subject_id, hadm_id, intime, outtime
        earliest_records: stay_id, earliest_record (descriptive only)
        admissions: hadm_id, deathtime (one row per hadm_id)
        patients: optional subject_id, dod (None when unavailable)

    Exclusions are mutually exclusive. Each stay is counted under the first rule
    it fails, in this order:
        1. no charted records
        2. left the ICU before the prediction time (outtime missing or < prediction time)
        3. died before the prediction time (deathtime, or dod day, < prediction time)

    Returns (cohort, counts). The cohort keeps earliest_record and drops the
    deathtime and dod columns.
    """
    _require_unique(admissions, 'hadm_id', 'admissions')
    stays = first_stays.copy()
    stays['intime'] = pd.to_datetime(stays['intime'])
    stays['outtime'] = pd.to_datetime(stays['outtime'])

    stays = stays.merge(earliest_records, on='stay_id', how='left')

    deaths = admissions[['hadm_id', 'deathtime']].copy()
    deaths['deathtime'] = pd.to_datetime(deaths['deathtime'])
    stays = stays.merge(deaths, on='hadm_id', how='left')

    if patients is not None:
        _require_unique(patients, 'subject_id', 'patients')
        dods = patients[['subject_id', 'dod']].copy()
        dods['dod'] = pd.to_datetime(dods['dod'])
        stays = stays.merge(dods, on='subject_id', how='left')

    # NaT comparisons are False, so a missing deathtime or dod never excludes a stay.
    pt = prediction_time(stays['intime'])
    has_records = stays['earliest_record'].notna()
    left_icu = stays['outtime'].isna() | (stays['outtime'] < pt)
    died = stays['deathtime'] < pt
    if patients is not None:
        died = died | (stays['dod'].dt.normalize() < pt.dt.normalize())

    excluded_no_records = ~has_records
    excluded_left_icu = has_records & left_icu
    excluded_died = has_records & ~left_icu & died
    keep = has_records & ~left_icu & ~died

    counts = {
        'first_icu_stays': len(stays),
        'excluded_no_records': int(excluded_no_records.sum()),
        'excluded_left_icu_before_prediction': int(excluded_left_icu.sum()),
        'excluded_died_before_prediction': int(excluded_died.sum()),
        'final_cohort': int(keep.sum()),
    }
    cohort = stays.loc[keep].drop(columns=['deathtime', 'dod'], errors='ignore')
    return cohort, counts


def check_eligibility(first_stays, icu_path, hosp_path):
    """Load eligibility inputs and apply filter_eligible_stays."""
    earliest_records = load_earliest_records(icu_path)
    admissions = load_admissions(hosp_path)
    patients = load_patient_dod(hosp_path)

    final_cohort, counts = filter_eligible_stays(
        first_stays, earliest_records, admissions, patients
    )
    print(f"Stays with records: {len(first_stays) - counts['excluded_no_records']}")
    print(f"Final cohort alive and in ICU at {OBSERVATION_HOURS}h prediction time: "
          f"{counts['final_cohort']}")
    return final_cohort, counts


def save_cohort(final_cohort, output_dir):
    """Save the final cohort to CSV files."""
    # Export the final cohort to CSV
    cohort_path = os.path.join(output_dir, 'final_cohort.csv')
    final_cohort.to_csv(cohort_path, index=False)
    print(f"Final cohort saved to: {cohort_path}")

    # Save just the patient IDs or stay IDs for easy reference
    cohort_ids_path = os.path.join(output_dir, 'cohort_stay_ids.csv')
    pd.DataFrame({'stay_id': final_cohort['stay_id']}).to_csv(cohort_ids_path, index=False)
    print(f"Cohort stay IDs saved to: {cohort_ids_path}")

    return cohort_path, cohort_ids_path


def print_statistics(total_patients, icu_patients, first_stays_count,
                     multiple_stays_excluded, counts):
    """Print cohort selection statistics for flow diagram."""
    print("\n=== COHORT SELECTION FLOW DIAGRAM STATISTICS ===")
    print(f"Total patients in MIMIC database: {total_patients}")
    print(f"Patients with ICU stays: {icu_patients}")
    print(f"Filtered to first ICU stay only: {first_stays_count}")
    print(f"  Excluded: {multiple_stays_excluded} repeat ICU stays")
    print(f"  Excluded: {counts['excluded_no_records']} with no charted records")
    print(f"  Excluded: {counts['excluded_left_icu_before_prediction']} "
          f"left ICU before {OBSERVATION_HOURS}h prediction time")
    print(f"  Excluded: {counts['excluded_died_before_prediction']} "
          f"died before {OBSERVATION_HOURS}h prediction time")
    print(f"Final cohort (eligible at {OBSERVATION_HOURS}h prediction time): "
          f"{counts['final_cohort']}")


def save_cohort_flow(output_dir, total_patients, icu_patients, first_stays_count,
                     multiple_stays_excluded, counts):
    """Write the aggregate cohort-flow counts used by the flow diagram."""
    flow = {
        "prediction_hours": OBSERVATION_HOURS,
        "patients_in_extract": int(total_patients),
        "patients_with_icu_stays": int(icu_patients),
        "excluded_repeat_icu_stays": int(multiple_stays_excluded),
        **{key: int(value) for key, value in counts.items()},
    }
    path = os.path.join(output_dir, "cohort_flow.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(flow, handle, indent=2)
    print(f"Cohort flow counts saved to {path}")
    return path


def main():
    """Main function to orchestrate the cohort selection pipeline."""
    # Setup
    output_dir = setup_directories()

    # Load all patients
    total_patients = load_patients(hosp_path)

    # Load ICU stays
    icustays, icu_patients = load_icustays(icu_path)

    # Filter to first ICU stays (before eligibility, so later stays cannot replace an excluded one)
    first_stays, first_stays_count, multiple_stays_excluded = filter_first_stays(icustays, icu_patients)

    # Apply eligibility at the prediction time
    final_cohort, counts = check_eligibility(first_stays, icu_path, hosp_path)

    # Save cohort
    cohort_path, cohort_ids_path = save_cohort(final_cohort, output_dir)

    # Print statistics
    print_statistics(total_patients, icu_patients, first_stays_count,
                     multiple_stays_excluded, counts)
    save_cohort_flow(output_dir, total_patients, icu_patients, first_stays_count,
                     multiple_stays_excluded, counts)

    print("Cohort selection completed successfully")
    return final_cohort


if __name__ == "__main__":
    main()
