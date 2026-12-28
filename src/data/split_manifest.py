"""Shared patient-grouped split manifest for every benchmark runner.

The manifest assigns each stay to one split. Runners join their rows to it by
`stay_id`, so tabular, XGBoost and MAFNet runs evaluate the same test stays in
the same order. Manifest files are private run artifacts; keep them under
`results/` or `data/processed/`, which are gitignored.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from data.splitting import assert_no_group_overlap, make_train_valid_test_split


SPLIT_NAMES = ("train", "validation", "test")
MANIFEST_COLUMNS = ("subject_id", "stay_id", "split")
HASH_FIELDS = ("stay_id", "split")

# Pandas merges leave `subject_id_x` / `subject_id_y` (possibly stacked).
_SUBJECT_ID_VARIANT = re.compile(r"subject_id(?:_[xy])*")


def subject_id_columns(columns) -> list[str]:
    """Return the subject_id column and any merge-suffixed variants."""
    return [str(col) for col in columns if _SUBJECT_ID_VARIANT.fullmatch(str(col))]


def resolve_subject_id(frame: pd.DataFrame) -> pd.Series | None:
    """Return one subject_id per row, or None when the frame has no subject column.

    Non-null values across variants must agree. Missing values are filled from
    the other variants.
    """
    variants = subject_id_columns(frame.columns)
    if not variants:
        return None
    resolved = frame[variants[0]].copy()
    for col in variants[1:]:
        other = frame[col]
        conflict = resolved.notna() & other.notna() & (resolved != other)
        if conflict.any():
            raise ValueError(
                f"subject_id variants {variants} disagree on {int(conflict.sum())} rows; "
                "fix the merge that produced them before building a split manifest"
            )
        resolved = resolved.where(resolved.notna(), other)
    return resolved


def _integer_ids(series: pd.Series, name: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"`{name}` has {int(series.isna().sum())} missing values")
    numeric = pd.to_numeric(series, errors="raise")
    if not np.all(np.mod(numeric.to_numpy(dtype=float), 1) == 0):
        raise ValueError(f"`{name}` must contain integer ids")
    return numeric.astype("int64")


def _assert_subject_isolation(manifest: pd.DataFrame) -> None:
    splits = {
        name: np.flatnonzero(manifest["split"].to_numpy() == name)
        for name in SPLIT_NAMES
    }
    assert_no_group_overlap(splits, manifest["subject_id"].to_numpy())


def _check_manifest_schema(manifest: pd.DataFrame) -> None:
    missing = [col for col in MANIFEST_COLUMNS if col not in manifest.columns]
    if missing:
        raise ValueError(f"split manifest is missing columns: {missing}")
    bad = sorted(set(manifest["split"].astype(str)) - set(SPLIT_NAMES))
    if bad:
        raise ValueError(f"split manifest has unknown split names: {bad}")
    if manifest["stay_id"].duplicated().any():
        raise ValueError("split manifest stay_id values must be unique")
    _assert_subject_isolation(manifest)


def manifest_sha256(manifest: pd.DataFrame) -> str:
    """Hash the sorted (stay_id, split) content, independent of row order."""
    ordered = manifest.sort_values("stay_id", kind="mergesort")
    payload = "".join(
        f"{stay_id},{split}\n"
        for stay_id, split in zip(ordered["stay_id"].tolist(), ordered["split"].tolist())
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def describe_splits(splits: dict, labels) -> dict:
    """Per-split row counts and positive prevalence for a set of positional splits."""
    y = np.asarray(labels).astype(int)
    described = {}
    for name in SPLIT_NAMES:
        idx = np.asarray(splits[name], dtype=int)
        n_rows = int(len(idx))
        n_positive = int(y[idx].sum())
        described[name] = {
            "n_rows": n_rows,
            "n_positive": n_positive,
            "prevalence": (n_positive / n_rows) if n_rows else None,
        }
    return described


def split_provenance(
    splits: dict,
    labels,
    *,
    source: str,
    random_state: int | None = None,
    manifest_path=None,
    metadata: dict | None = None,
) -> dict:
    """Record where a runner's splits came from, for its status JSON."""
    record = {
        "source": source,
        "split_seed": int(metadata["seed"]) if metadata else random_state,
        "splits": describe_splits(splits, labels),
    }
    if metadata is not None:
        record.update(
            {
                "manifest_path": str(manifest_path),
                "manifest_sha256": metadata["manifest_sha256"],
                "cohort_version": metadata["cohort_version"],
            }
        )
    return record


def warn_without_split_manifest(runner: str) -> None:
    print(
        f"WARNING: {runner} is splitting rows without a split manifest. Test stays "
        "are not guaranteed to match other runners. For benchmark runs, pass "
        "--split-manifest built by tools/make_split_manifest.py.",
        flush=True,
    )


_ID_COLUMNS = ("stay_id", "subject_id", "hadm_id")


def warn_if_all_rows_csv(columns, runner: str, source) -> bool:
    """Warn loudly when a CSV has no ID columns, which suggests a historical output.

    The retired course script `src/data_preprocessing.py` (git tag `legacy-pipeline`)
    dropped IDs and fit its steps on all rows, so its
    output cannot be split correctly afterwards. Returns True when the warning fired.
    """
    if any(col in set(columns) for col in _ID_COLUMNS):
        return False
    print(
        f"WARNING: {runner} input {source} has no identifier columns "
        f"({', '.join(_ID_COLUMNS)}). It looks like a historical all-rows preprocessed "
        "CSV from the retired course script src/data_preprocessing.py, which fit imputation, selection and "
        "scaling on all rows before any split. It is NOT valid input for corrected "
        "benchmark runs. Use the extracted features CSV, which keeps stay_id, with "
        "--split-manifest.",
        flush=True,
    )
    return True


def build_split_manifest(
    frame: pd.DataFrame,
    *,
    seed: int = 42,
    valid_size: float = 0.20,
    test_size: float = 0.20,
    cohort_version: str,
) -> tuple[pd.DataFrame, dict]:
    """Assign each stay to train/validation/test, grouped by patient.

    The result does not depend on input row order: stays are sorted by stay_id
    before the patient-grouped stratified split is drawn.
    """
    if not isinstance(cohort_version, str) or not cohort_version.strip():
        raise ValueError("cohort_version must be a non-empty string")
    for col in ("stay_id", "mortality"):
        if col not in frame.columns:
            raise ValueError(f"frame must contain `{col}`")
    subject = resolve_subject_id(frame)
    if subject is None:
        raise ValueError("frame must contain `subject_id`")

    keys = pd.DataFrame(
        {
            "subject_id": _integer_ids(subject, "subject_id"),
            "stay_id": _integer_ids(frame["stay_id"], "stay_id"),
        }
    )
    if keys["stay_id"].duplicated().any():
        n_dup = int(keys["stay_id"].duplicated().sum())
        raise ValueError(f"stay_id must be unique; {n_dup} duplicate rows found")

    if frame["mortality"].isna().any():
        raise ValueError("`mortality` has missing values")
    labels = pd.to_numeric(frame["mortality"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("`mortality` must be binary 0/1")
    keys["mortality"] = labels.astype("int64").to_numpy()

    keys = keys.sort_values("stay_id", kind="mergesort").reset_index(drop=True)
    splits = make_train_valid_test_split(
        keys["mortality"].to_numpy(),
        patient_ids=keys["subject_id"].to_numpy(),
        test_size=test_size,
        valid_size=valid_size,
        stratify=True,
        group_by_patient=True,
        random_state=seed,
    )
    split_labels = np.empty(len(keys), dtype=object)
    for name in SPLIT_NAMES:
        split_labels[splits[name]] = name
    manifest = pd.DataFrame(
        {
            "subject_id": keys["subject_id"].to_numpy(),
            "stay_id": keys["stay_id"].to_numpy(),
            "split": pd.Series(split_labels, dtype=object),
        }
    )
    _check_manifest_schema(manifest)

    total = len(manifest)
    described = describe_splits(splits, keys["mortality"].to_numpy())
    for name in SPLIT_NAMES:
        described[name]["split_fraction"] = described[name]["n_rows"] / total
        described[name]["n_subjects"] = int(
            manifest.loc[manifest["split"] == name, "subject_id"].nunique()
        )
    metadata = {
        "manifest_version": 1,
        "cohort_version": cohort_version,
        "seed": int(seed),
        "valid_size": float(valid_size),
        "test_size": float(test_size),
        "stratified": True,
        "group_by_patient": True,
        "n_stays": int(total),
        "n_subjects": int(manifest["subject_id"].nunique()),
        "splits": described,
        "hash_fields": list(HASH_FIELDS),
        "manifest_sha256": manifest_sha256(manifest),
    }
    return manifest, metadata


def save_split_manifest(manifest: pd.DataFrame, metadata: dict, path) -> dict:
    """Write the manifest CSV and a sidecar JSON with the same stem."""
    path = Path(path)
    _check_manifest_schema(manifest)
    if manifest_sha256(manifest) != metadata.get("manifest_sha256"):
        raise ValueError("metadata manifest_sha256 does not match the manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = manifest.loc[:, list(MANIFEST_COLUMNS)].sort_values(
        "stay_id", kind="mergesort"
    )
    ordered.to_csv(path, index=False)
    sidecar = path.with_suffix(".json")
    with sidecar.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True, allow_nan=True)
    return {"csv": str(path), "json": str(sidecar)}


def load_split_manifest(path) -> tuple[pd.DataFrame, dict]:
    """Load a manifest and its sidecar, and fail if the content hash changed."""
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if not path.exists() or not sidecar.exists():
        raise FileNotFoundError(
            f"split manifest needs both {path} and {sidecar}; "
            "rebuild it with tools/make_split_manifest.py"
        )
    manifest = pd.read_csv(
        path, dtype={"subject_id": "int64", "stay_id": "int64", "split": object}
    )
    _check_manifest_schema(manifest)
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    actual = manifest_sha256(manifest)
    if actual != metadata.get("manifest_sha256"):
        raise ValueError(
            f"split manifest hash mismatch for {path}: sidecar records "
            f"{metadata.get('manifest_sha256')}, content hashes to {actual}"
        )
    return manifest, metadata


def apply_split_manifest(
    frame: pd.DataFrame,
    manifest: pd.DataFrame,
    id_col: str = "stay_id",
    allow_subset: bool = False,
) -> dict[str, np.ndarray]:
    """Return positional split indices into `frame`, ordered by stay_id.

    Every frame stay must be in the manifest. Manifest stays absent from the
    frame are an error unless `allow_subset=True`.
    """
    if id_col not in frame.columns:
        raise ValueError(
            f"frame must contain `{id_col}` to apply a split manifest. Keep the stay "
            "identifier in the feature CSV; identifier columns are excluded from "
            "model inputs."
        )
    _check_manifest_schema(manifest)
    frame_ids = _integer_ids(frame[id_col], id_col).to_numpy()
    if len(np.unique(frame_ids)) != len(frame_ids):
        n_dup = len(frame_ids) - len(np.unique(frame_ids))
        raise ValueError(f"`{id_col}` must be unique in the frame; {n_dup} duplicates found")

    manifest_ids = manifest["stay_id"].to_numpy()
    missing_from_manifest = np.setdiff1d(frame_ids, manifest_ids)
    missing_from_frame = np.setdiff1d(manifest_ids, frame_ids)
    if len(missing_from_manifest) or (len(missing_from_frame) and not allow_subset):
        raise ValueError(
            "split manifest does not cover the frame: "
            f"{len(missing_from_manifest)} frame stays are absent from the manifest, "
            f"{len(missing_from_frame)} manifest stays are absent from the frame "
            f"(frame={len(frame_ids)} stays, manifest={len(manifest_ids)} stays)"
        )

    by_stay = manifest.set_index("stay_id")
    expected_subjects = by_stay["subject_id"].loc[frame_ids].to_numpy()
    subject = resolve_subject_id(frame)
    if subject is not None:
        actual_subjects = _integer_ids(subject, "subject_id").to_numpy()
        mismatch = actual_subjects != expected_subjects
        if mismatch.any():
            first = frame_ids[mismatch][:5].tolist()
            raise ValueError(
                f"subject_id disagrees with the split manifest for {int(mismatch.sum())} "
                f"stays, e.g. stay_id {first}"
            )

    row_split = by_stay["split"].loc[frame_ids].to_numpy()
    order = np.argsort(frame_ids, kind="mergesort")
    splits = {name: order[row_split[order] == name] for name in SPLIT_NAMES}
    assert_no_group_overlap(splits, expected_subjects)
    return splits


def save_test_stay_ids(stay_ids, path) -> dict:
    """Write the ordered test stay ids locally and return a hash for the status JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = [int(value) for value in stay_ids]
    pd.DataFrame({"test_position": range(len(ids)), "stay_id": ids}).to_csv(path, index=False)
    digest = hashlib.sha256(",".join(str(value) for value in ids).encode("utf-8")).hexdigest()
    return {"path": str(path), "n": len(ids), "sha256": digest}
