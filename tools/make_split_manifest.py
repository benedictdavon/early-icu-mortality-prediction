"""Build the shared patient-grouped split manifest from an extracted feature CSV.

Manifest files are private run artifacts. The default output lives under
`data/processed/`, which is gitignored. Do not commit them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.split_manifest import (  # noqa: E402
    build_split_manifest,
    save_split_manifest,
    subject_id_columns,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a patient-grouped split manifest keyed by stay_id"
    )
    parser.add_argument(
        "--features-path",
        default=str(ROOT / "data" / "processed" / "extracted_features_expanded.csv"),
        help="Extracted feature CSV with stay_id, subject_id (or merge variants), mortality",
    )
    parser.add_argument(
        "--output-path",
        default=str(ROOT / "data" / "processed" / "split_manifest.csv"),
        help="Manifest CSV path. A sidecar JSON with the same stem is written beside it.",
    )
    parser.add_argument(
        "--cohort-version",
        required=True,
        help="Label for the corrected cohort, for example the cohort build date or commit",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-size", type=float, default=0.20)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing manifest. Runs that used the old one become unverifiable.",
    )
    return parser.parse_args()


def _read_features(path: Path) -> pd.DataFrame:
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    for required in ("stay_id", "mortality"):
        if required not in columns:
            raise ValueError(f"{path} must contain `{required}` to build a split manifest")
    wanted = subject_id_columns(columns) + ["stay_id", "mortality"]
    return pd.read_csv(path, usecols=wanted)


def main() -> None:
    args = parse_args()
    features_path = Path(args.features_path)
    output_path = Path(args.output_path)
    if not features_path.exists():
        raise FileNotFoundError(f"Features CSV not found: {features_path}")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_path} already exists. Pass --overwrite to replace it."
        )

    frame = _read_features(features_path)
    manifest, metadata = build_split_manifest(
        frame,
        seed=args.seed,
        valid_size=args.valid_size,
        test_size=args.test_size,
        cohort_version=args.cohort_version,
    )
    paths = save_split_manifest(manifest, metadata, output_path)

    print(f"Stays: {metadata['n_stays']}  subjects: {metadata['n_subjects']}")
    for name, info in metadata["splits"].items():
        prevalence = "n/a" if info["prevalence"] is None else f"{info['prevalence']:.4f}"
        print(
            f"  {name}: stays={info['n_rows']} positives={info['n_positive']} "
            f"prevalence={prevalence}"
        )
    print(f"manifest_sha256: {metadata['manifest_sha256']}")
    print(f"Saved split manifest: {paths['csv']}")
    print(f"Saved sidecar metadata: {paths['json']}")


if __name__ == "__main__":
    main()
