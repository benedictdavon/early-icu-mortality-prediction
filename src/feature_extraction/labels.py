import os
import pandas as pd

DEATH_FILE = '_label_death.csv'
KEY_COLUMNS = ['subject_id', 'hadm_id', 'stay_id']


def _require_columns(frame, columns, source):
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ValueError(
            f"{source} is missing required column(s) {missing}; "
            f"found columns {list(frame.columns)}."
        )


def _integer_keys(frame, columns, source, hint):
    """Return the key columns as int64, raising on nulls or non-integer values."""
    keys = pd.DataFrame(index=frame.index)
    for col in columns:
        raw = frame[col]
        numeric = pd.to_numeric(raw, errors='coerce')
        bad = raw.isna() | numeric.isna() | (numeric % 1 != 0)
        if bad.any():
            examples = raw[bad].head(3).tolist()
            raise ValueError(
                f"{source}: column '{col}' has {int(bad.sum())} row(s) that are null or not "
                f"integers (examples: {examples}). {hint}"
            )
        keys[col] = numeric.astype('int64')
    return keys


def _read_death_file(death_path):
    if not os.path.exists(death_path):
        raise FileNotFoundError(
            f"Mortality label file not found: {death_path}. Generate the course death file "
            f"(columns subject_id, hadm_id, stay_id) before feature extraction. "
            f"No default labels are used."
        )
    try:
        deaths = pd.read_csv(death_path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Mortality label file {death_path} could not be parsed as CSV: {exc}. "
            f"Regenerate it from the course data."
        ) from exc
    _require_columns(deaths, KEY_COLUMNS, f"Mortality label file {death_path}")
    if deaths.empty:
        raise ValueError(
            f"Mortality label file {death_path} has no rows. An empty death list would label "
            f"every stay as alive; regenerate it from the course data."
        )
    return deaths


def _validated_death_keys(deaths, death_path):
    """Return death rows with int keys, raising on exact duplicates and contradictions.

    The file may hold one row per ICU stay, so several rows can share (subject_id, hadm_id).
    """
    source = f"Mortality label file {death_path}"
    keys = _integer_keys(
        deaths, KEY_COLUMNS, source,
        hint="Fix or regenerate the course death file so every row has integer keys.",
    )

    if keys.duplicated().any():
        examples = keys[keys.duplicated(keep=False)].head(3).values.tolist()
        raise ValueError(
            f"{source} has {int(keys.duplicated().sum())} duplicate row(s) "
            f"(examples subject_id, hadm_id, stay_id: {examples}). Remove the repeated rows."
        )

    subjects_per_hadm = keys.groupby('hadm_id')['subject_id'].nunique()
    if (subjects_per_hadm > 1).any():
        examples = subjects_per_hadm[subjects_per_hadm > 1].index[:3].tolist()
        raise ValueError(
            f"{source} lists the same hadm_id under more than one subject_id "
            f"(examples hadm_id: {examples}). Admission keys are contradictory; fix the file."
        )

    hadms_per_stay = keys.groupby('stay_id')['hadm_id'].nunique()
    if (hadms_per_stay > 1).any():
        examples = hadms_per_stay[hadms_per_stay > 1].index[:3].tolist()
        raise ValueError(
            f"{source} maps stay_id value(s) {examples} to more than one admission. "
            f"Each ICU stay belongs to one hospital admission; fix the file."
        )
    return keys


def _check_against_admissions(feature_keys, mortality, admissions):
    """Return the number of rows where the label disagrees with hospital_expire_flag."""
    source = 'Admissions frame'
    _require_columns(admissions, ['subject_id', 'hadm_id', 'hospital_expire_flag'], source)
    adm_keys = _integer_keys(
        admissions, ['subject_id', 'hadm_id'], source,
        hint="Check the _admissions.csv file used for the cross-check.",
    )
    flags = pd.to_numeric(admissions['hospital_expire_flag'], errors='coerce')
    bad_flags = ~flags.isin([0, 1])
    if bad_flags.any():
        raise ValueError(
            f"{source}: hospital_expire_flag must be 0 or 1 in every row; found "
            f"{int(bad_flags.sum())} other value(s)."
        )
    if adm_keys['hadm_id'].duplicated().any():
        raise ValueError(
            f"{source} has duplicate hadm_id values; the cross-check needs one row per admission."
        )

    flag_by_admission = pd.Series(
        flags.to_numpy(),
        index=pd.MultiIndex.from_frame(adm_keys[['subject_id', 'hadm_id']]),
    )
    index_flags = flag_by_admission.reindex(
        pd.MultiIndex.from_frame(feature_keys[['subject_id', 'hadm_id']])
    ).to_numpy()
    missing = pd.isna(index_flags)
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} cohort row(s) have no matching admission in the admissions "
            f"frame, so the labels cannot be cross-checked. Check that both files come from "
            f"the same extraction."
        )
    return int((index_flags != mortality).sum())


def add_mortality_labels(features, label_path, admissions=None):
    """Add in-hospital mortality labels for each index ICU stay.

    A stay is labelled 1 when its own admission, matched on (subject_id, hadm_id), appears
    in the course death file. Deaths in later admissions do not count. Missing or malformed
    inputs raise an error; labels are never defaulted to zero.

    admissions: optional admissions frame with subject_id, hadm_id and hospital_expire_flag.
    When supplied, the derived labels must match the index admission's flag row by row.
    """
    print("Adding mortality outcome labels...")

    death_path = os.path.join(label_path, DEATH_FILE)
    _require_columns(features, KEY_COLUMNS, 'Features frame')
    feature_keys = _integer_keys(
        features, KEY_COLUMNS, 'Features frame',
        hint="The cohort must carry hadm_id and stay_id; regenerate final_cohort.csv with cohort_selection.py.",
    )
    if feature_keys['stay_id'].duplicated().any():
        raise ValueError(
            f"Features frame has {int(feature_keys['stay_id'].duplicated().sum())} duplicated "
            f"stay_id value(s); each index stay must appear once."
        )

    deaths = _read_death_file(death_path)
    death_keys = _validated_death_keys(deaths, death_path)

    # A cohort admission listed in the death file must belong to the same subject.
    subject_by_hadm = death_keys.groupby('hadm_id')['subject_id'].first()
    shared_hadm = feature_keys['hadm_id'].isin(subject_by_hadm.index).to_numpy()
    listed_subject = subject_by_hadm.reindex(feature_keys['hadm_id']).to_numpy()
    subject_mismatch = shared_hadm & (listed_subject != feature_keys['subject_id'].to_numpy())
    if subject_mismatch.any():
        raise ValueError(
            f"{int(subject_mismatch.sum())} cohort row(s) have an hadm_id listed in {death_path} "
            f"under a different subject_id. Check the admission keys in both sources."
        )

    feature_pairs = pd.MultiIndex.from_frame(feature_keys[['subject_id', 'hadm_id']])
    death_pairs = pd.MultiIndex.from_frame(death_keys[['subject_id', 'hadm_id']])
    death_triples = pd.MultiIndex.from_frame(death_keys[KEY_COLUMNS])
    feature_triples = pd.MultiIndex.from_frame(feature_keys[KEY_COLUMNS])

    in_death = feature_pairs.isin(death_pairs)
    # Every death admission must list the cohort's own stay, not only some other stay.
    stay_mismatch = in_death & ~feature_triples.isin(death_triples)
    if stay_mismatch.any():
        raise ValueError(
            f"{int(stay_mismatch.sum())} cohort row(s) died in an admission listed in {death_path}, "
            f"but that file does not list the cohort's stay_id for it. Check that the death file "
            f"and the cohort were built from the same ICU stays."
        )

    mortality = in_death.astype(int)
    features_with_labels = features.copy()
    features_with_labels['mortality'] = mortality

    disagreements = None
    if admissions is not None:
        disagreements = _check_against_admissions(feature_keys, mortality, admissions)
        if disagreements:
            raise ValueError(
                f"Mortality labels disagree with hospital_expire_flag for {disagreements} of "
                f"{len(features)} row(s). Check the course death file against _admissions.csv "
                f"before extracting features."
            )

    cohort_size = len(features_with_labels)
    positives = int(mortality.sum())
    prevalence = positives / cohort_size if cohort_size else 0.0
    print(f"Mortality labels: cohort={cohort_size}, deaths={positives}, "
          f"prevalence={prevalence:.2%} (index-admission in-hospital death)")
    if disagreements is None:
        print("Disagreements with hospital_expire_flag: not checked (no admissions frame supplied)")
    else:
        print(f"Disagreements with hospital_expire_flag: {disagreements}")

    return features_with_labels
