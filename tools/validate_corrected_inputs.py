"""Gate the corrected-benchmark inputs before any model step consumes them.

The checks read CSV headers and only the minimal columns (stay identifiers),
never row-level values, and report counts only. Every path is optional: the
runners call this in partial mode to gate one cached file at a time, and
cross-file checks run only when both sides are supplied. The final gate passes
every artifact.

Checks:
* cohort: stay_id, subject_id, hadm_id, intime, outtime present; no duration_hours.
* extracted features (one or more): stay_id, hadm_id, mortality and
  prior_metastatic_cancer present; no retired has_metastatic_cancer; a subject_id
  (or merge variant) present; unique stay_id.
* events: event_time, storetime and stay_id present.
* split manifest: loads with its sidecar, and the content hash verifies.
* stay sets: cohort == manifest; each features CSV == cohort and == manifest;
  events stay set is a subset of the manifest (or of the cohort without one).
* run record (with run_dir): the manifest hash recorded by this run must match.
  A run dir that already holds stage outputs but no record is treated as
  historical and rejected.

Usage:
  python tools/validate_corrected_inputs.py --cohort data/processed/final_cohort.csv \
      --features data/processed/extracted_features.csv \
      --features data/processed/extracted_features_expanded.csv \
      --events data/processed/first6h_events.csv \
      --manifest data/processed/split_manifest.csv \
      --run-dir results/<run> --report results/<run>/corrected_input_validation.json
Exit status is 0 when every supplied check passes, and 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.split_manifest import load_split_manifest, subject_id_columns  # noqa: E402


COHORT_REQUIRED_COLUMNS = ("stay_id", "subject_id", "hadm_id", "intime", "outtime")
COHORT_FORBIDDEN_COLUMNS = ("duration_hours",)
FEATURE_REQUIRED_COLUMNS = ("stay_id", "hadm_id", "mortality", "prior_metastatic_cancer")
FEATURE_FORBIDDEN_COLUMNS = ("has_metastatic_cancer",)
EVENT_REQUIRED_COLUMNS = ("stay_id", "event_time", "storetime")

RUN_RECORD_NAME = "split_manifest_record.json"
# Stage outputs that a run only writes after its inputs were validated. A run dir
# holding any of these without a manifest record predates the corrected protocol.
RUN_STAGE_OUTPUTS = (
    "model_suite",
    "xgboost_expanded_ablation",
    "corrected_benchmark",
    "mafnet_full",
    "mafnet_ablations",
    "final_summary.md",
)
CHUNK_ROWS = 500_000


def _check(name: str, passed: bool, message: str = "", **counts) -> dict:
    return {"name": name, "passed": bool(passed), "message": message, "counts": counts}


def _header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return next(csv.reader(handle), [])


def _read_stay_ids(path: Path, chunked: bool = False) -> tuple[np.ndarray, int, int]:
    """Return (valid stay ids, rows read, invalid rows) using only the stay_id column."""
    chunks = (
        pd.read_csv(path, usecols=["stay_id"], chunksize=CHUNK_ROWS)
        if chunked
        else [pd.read_csv(path, usecols=["stay_id"])]
    )
    pieces: list[np.ndarray] = []
    n_rows = 0
    n_invalid = 0
    for chunk in chunks:
        numeric = pd.to_numeric(chunk["stay_id"], errors="coerce")
        n_rows += len(chunk)
        invalid = numeric.isna() | ((numeric % 1) != 0)
        n_invalid += int(invalid.sum())
        pieces.append(numeric[~invalid].astype("int64").to_numpy())
    ids = np.concatenate(pieces) if pieces else np.array([], dtype="int64")
    return ids, n_rows, n_invalid


def _missing(header: list[str], required) -> list[str]:
    return [col for col in required if col not in header]


def _check_cohort(path: Path) -> tuple[dict, np.ndarray | None]:
    name = "cohort"
    if not path.exists():
        return _check(name, False, f"cohort CSV not found: {path}. Run src/cohort_selection.py."), None
    header = _header(path)
    problems = []
    missing = _missing(header, COHORT_REQUIRED_COLUMNS)
    if missing:
        problems.append(f"missing column(s) {missing}")
    present_forbidden = [col for col in COHORT_FORBIDDEN_COLUMNS if col in header]
    if present_forbidden:
        problems.append(
            f"still has {present_forbidden}, written by the pre-repair eligibility rule"
        )
    if "stay_id" not in header:
        return _check(
            name,
            False,
            f"cohort CSV {path.name}: {'; '.join(problems)}. Regenerate it with src/cohort_selection.py.",
        ), None
    ids, n_rows, n_invalid = _read_stay_ids(path)
    if n_rows == 0:
        problems.append("has no data rows (header only)")
    if n_invalid:
        problems.append(f"{n_invalid} rows have a missing or non-integer stay_id")
    n_unique = len(np.unique(ids))
    if n_unique != len(ids):
        problems.append(f"stay_id is not unique: {len(ids) - n_unique} duplicate rows")
    if problems:
        return _check(
            name,
            False,
            f"cohort CSV {path.name}: {'; '.join(problems)}. "
            "Regenerate it with src/cohort_selection.py.",
            rows=n_rows,
        ), None
    return _check(name, True, rows=n_rows, stays=n_unique), np.unique(ids)


def _check_features(path: Path) -> tuple[dict, np.ndarray | None]:
    name = f"features:{path.name}"
    if not path.exists():
        return _check(name, False, f"features CSV not found: {path}. Run src/extract_features.py."), None
    header = _header(path)
    problems = []
    missing = _missing(header, FEATURE_REQUIRED_COLUMNS)
    if missing:
        problems.append(f"missing column(s) {missing}")
    retired = [col for col in FEATURE_FORBIDDEN_COLUMNS if col in header]
    if retired:
        problems.append(
            f"still has retired column(s) {retired}; regenerate with src/extract_features.py"
        )
    if not subject_id_columns(header):
        problems.append(
            "no subject_id column (or merge variant). Use the extracted feature CSV; "
            "the retired course preprocessing output drops IDs"
        )
    if "stay_id" not in header:
        return _check(name, False, f"{path.name}: {'; '.join(problems)}"), None
    ids, n_rows, n_invalid = _read_stay_ids(path)
    if n_rows == 0:
        problems.append("has no data rows (header only)")
    if n_invalid:
        problems.append(f"{n_invalid} rows have a missing or non-integer stay_id")
    n_unique = len(np.unique(ids))
    if n_unique != len(ids):
        problems.append(f"stay_id is not unique: {len(ids) - n_unique} duplicate rows")
    if problems:
        return _check(name, False, f"{path.name}: {'; '.join(problems)}.", rows=n_rows), None
    return _check(name, True, rows=n_rows, stays=n_unique), np.unique(ids)


def _check_events(path: Path) -> tuple[dict, np.ndarray | None]:
    name = "events"
    if not path.exists():
        return _check(name, False, f"events CSV not found: {path}. Run tools/build_first6h_events.py."), None
    header = _header(path)
    problems = []
    missing = _missing(header, EVENT_REQUIRED_COLUMNS)
    if missing:
        problems.append(
            f"missing column(s) {missing}. Events without storetime predate the "
            "availability rule; rebuild with tools/build_first6h_events.py"
        )
    if "stay_id" not in header:
        return _check(name, False, f"{path.name}: {'; '.join(problems)}"), None
    ids, n_rows, n_invalid = _read_stay_ids(path, chunked=True)
    if n_rows == 0:
        problems.append("has no data rows (header only). Rebuild with tools/build_first6h_events.py")
    if n_invalid:
        problems.append(f"{n_invalid} rows have a missing or non-integer stay_id")
    if problems:
        return _check(name, False, f"{path.name}: {'; '.join(problems)}.", rows=n_rows), None
    return _check(name, True, rows=n_rows, stays=len(np.unique(ids))), np.unique(ids)


def _check_manifest(path: Path) -> tuple[dict, np.ndarray | None, str | None]:
    name = "split_manifest"
    if not path.exists():
        return (
            _check(name, False, f"split manifest not found: {path}. Run tools/make_split_manifest.py."),
            None,
            None,
        )
    try:
        manifest, metadata = load_split_manifest(path)
    except FileNotFoundError as exc:
        return _check(name, False, str(exc)), None, None
    except Exception as exc:  # hash mismatch, schema or subject-isolation failures
        return (
            _check(
                name,
                False,
                f"split manifest {path.name} failed to load: {exc}. Rebuild only into a new "
                "file; never overwrite a manifest a run already used.",
            ),
            None,
            None,
        )
    ids = np.unique(manifest["stay_id"].to_numpy().astype("int64"))
    if ids.size == 0:
        return (
            _check(name, False, f"split manifest {path.name} has no stays. Rebuild it with tools/make_split_manifest.py."),
            None,
            None,
        )
    return (
        _check(
            name,
            True,
            f"hash verified ({metadata['manifest_sha256'][:12]}...)",
            stays=len(ids),
            subjects=int(manifest["subject_id"].nunique()),
        ),
        ids,
        metadata["manifest_sha256"],
    )


def _compare(name: str, a_name: str, a: np.ndarray, b_name: str, b: np.ndarray, subset: bool = False) -> dict:
    only_a = int(np.setdiff1d(a, b).size)
    only_b = 0 if subset else int(np.setdiff1d(b, a).size)
    if subset:
        passed = only_a == 0
        message = (
            f"{a_name} has {only_a} stays absent from {b_name}"
            if not passed
            else ""
        )
    else:
        passed = only_a == 0 and only_b == 0
        message = (
            f"{a_name} and {b_name} disagree: {only_a} stays only in {a_name}, "
            f"{only_b} stays only in {b_name}"
            if not passed
            else ""
        )
    if not passed:
        message += (
            ". Row-level ids are withheld from this report; rebuild the derived file from "
            "the same cohort, or rebuild the manifest into a new file."
        )
    return _check(name, passed, message, **{f"{a_name}_stays": int(a.size), f"{b_name}_stays": int(b.size)})


def _check_run_record(run_dir: Path, manifest_sha256: str, manifest_path: Path) -> dict:
    name = "run_manifest_record"
    record_path = run_dir / RUN_RECORD_NAME
    if record_path.exists():
        recorded = json.loads(record_path.read_text(encoding="utf-8")).get("manifest_sha256")
        if recorded != manifest_sha256:
            return _check(
                name,
                False,
                f"{run_dir} recorded manifest {recorded} when it first ran, but {manifest_path.name} "
                f"now hashes to {manifest_sha256}. Stop: do not resume this run with a changed "
                "manifest. Use a new run dir.",
            )
        return _check(name, True, "manifest matches the hash this run recorded")
    outputs = [item for item in RUN_STAGE_OUTPUTS if (run_dir / item).exists()]
    if outputs:
        return _check(
            name,
            False,
            f"{run_dir} has stage output(s) {outputs} but no manifest record, so it looks "
            "historical or predates the corrected protocol. Use a new run dir (omit RUN_NAME "
            "and RESULTS_ROOT).",
        )
    return _check(name, True, "no prior record; this run will record the manifest hash")


def validate_corrected_inputs(
    cohort_path=None,
    features_paths=(),
    events_path=None,
    manifest_path=None,
    run_dir=None,
) -> dict:
    """Run every check for the supplied artifacts and return a structured result.

    Result keys: `passed` (bool), `checks` (list of dicts with name, passed,
    message and counts), `failures` (messages of failed checks), and `run_record`
    (the manifest hash written on a passing run, or None).
    """
    checks: list[dict] = []
    ids: dict[str, np.ndarray] = {}

    if cohort_path is not None:
        result, cohort_ids = _check_cohort(Path(cohort_path))
        checks.append(result)
        if cohort_ids is not None:
            ids["cohort"] = cohort_ids

    seen_features: list[Path] = []
    for raw in features_paths or ():
        path = Path(raw)
        if path in seen_features:
            continue
        seen_features.append(path)
        result, feature_ids = _check_features(path)
        checks.append(result)
        if feature_ids is not None:
            ids[f"features:{path.name}"] = feature_ids

    if events_path is not None:
        result, event_ids = _check_events(Path(events_path))
        checks.append(result)
        if event_ids is not None:
            ids["events"] = event_ids

    manifest_sha256 = None
    if manifest_path is not None:
        result, manifest_ids, manifest_sha256 = _check_manifest(Path(manifest_path))
        checks.append(result)
        if manifest_ids is not None:
            ids["manifest"] = manifest_ids

    anchor = "manifest" if "manifest" in ids else "cohort"
    if "cohort" in ids and "manifest" in ids:
        checks.append(_compare("cohort_matches_manifest", "cohort", ids["cohort"], "manifest", ids["manifest"]))
    for key in ids:
        if key.startswith("features:"):
            if "cohort" in ids:
                checks.append(_compare(f"{key}_matches_cohort", key, ids[key], "cohort", ids["cohort"]))
            if "manifest" in ids:
                checks.append(_compare(f"{key}_matches_manifest", key, ids[key], "manifest", ids["manifest"]))
    if "events" in ids and anchor in ids:
        checks.append(
            _compare(
                "events_within_manifest" if anchor == "manifest" else "events_within_cohort",
                "events",
                ids["events"],
                anchor,
                ids[anchor],
                subset=True,
            )
        )

    if run_dir is not None and manifest_sha256 is not None:
        checks.append(_check_run_record(Path(run_dir), manifest_sha256, Path(manifest_path)))

    if not checks:
        checks.append(_check("inputs", False, "no inputs were supplied"))

    passed = all(item["passed"] for item in checks)
    run_record = None
    if passed and run_dir is not None and manifest_sha256 is not None:
        record_path = Path(run_dir) / RUN_RECORD_NAME
        if not record_path.exists():
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(
                json.dumps(
                    {"manifest_path": str(manifest_path), "manifest_sha256": manifest_sha256},
                    indent=2,
                ),
                encoding="utf-8",
            )
            run_record = str(record_path)

    return {
        "passed": passed,
        "checks": checks,
        "failures": [f"{item['name']}: {item['message']}" for item in checks if not item["passed"]],
        "run_record": run_record,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate corrected-benchmark inputs before training (counts only)."
    )
    parser.add_argument("--cohort", default=None, help="Cohort CSV from src/cohort_selection.py")
    parser.add_argument(
        "--features",
        action="append",
        default=[],
        help="Extracted feature CSV (repeatable: baseline and expanded)",
    )
    parser.add_argument("--events", default=None, help="Long-form event CSV from build_first6h_events")
    parser.add_argument("--manifest", default=None, help="Split manifest CSV (sidecar JSON beside it)")
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Run directory. Records the manifest hash on first pass; fails on a changed hash.",
    )
    parser.add_argument("--report", default=None, help="Optional JSON path for the structured result")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = validate_corrected_inputs(
        cohort_path=args.cohort,
        features_paths=args.features,
        events_path=args.events,
        manifest_path=args.manifest,
        run_dir=args.run_dir,
    )
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for item in result["checks"]:
        status = "PASS" if item["passed"] else "FAIL"
        print(f"[{status}] {item['name']}" + (f": {item['message']}" if item["message"] else ""))
    if result["passed"]:
        print("Corrected inputs validated.")
        return 0
    print(
        f"CORRECTED INPUT VALIDATION FAILED: {len(result['failures'])} check(s) failed. "
        "Fix every item below before training; no model step was run.",
        file=sys.stderr,
    )
    for failure in result["failures"]:
        print(f"  - {failure}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
