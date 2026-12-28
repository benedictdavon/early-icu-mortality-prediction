"""Helpers the stages share: config writers, output checks through the existing validator, result collection."""

from __future__ import annotations

import csv
import itertools
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

from .profiles import ROOT, deep_merge

TOOLS_DIR = ROOT / "tools"
SRC_DIR = ROOT / "src"
MODEL_CONFIG_DIR = ROOT / "configs" / "models"
MAFNET_CONFIG = ROOT / "configs" / "mafnet.yaml"

# Parameters applied only when the device is cuda. Matches the GPU edits the old wrappers wrote.
GPU_MODEL_PARAMS: dict[str, dict[str, Any]] = {
    "xgboost": {"device": "cuda", "tree_method": "hist"},
    "catboost": {"task_type": "GPU", "devices": "0"},
}
LIGHTGBM_GPU_PARAMS = {"device_type": "gpu"}

RESULT_SOURCES = (
    ("model_suite_results", "model_suite/model_suite_results.csv"),
    ("model_suite_comparison", "model_suite/model_comparison_table.csv"),
    ("xgboost_expanded_ablation", "xgboost_expanded_ablation/ablation_threshold_policy_results.csv"),
    ("corrected_benchmark", "corrected_benchmark/benchmark_report.csv"),
)
COMBINED_NAME = "all_training_results.csv"
INDEX_NAME = "result_csv_index.csv"
# Must equal tools/validate_corrected_inputs.RUN_RECORD_NAME; tests/test_pipeline_orchestrator.py checks it.
RUN_RECORD_NAME = "split_manifest_record.json"


def _ensure_paths() -> None:
    for folder in (SRC_DIR, TOOLS_DIR):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def _validator():
    _ensure_paths()
    import validate_corrected_inputs  # tools/validate_corrected_inputs.py

    return validate_corrected_inputs


def _load_split_manifest():
    _ensure_paths()
    from data.split_manifest import load_split_manifest

    return load_split_manifest


def _text(path: Path | None) -> str | None:
    return None if path is None else str(path)


def file_sha(path: Path) -> str | None:
    from .records import sha256_file

    return sha256_file(path) if Path(path).is_file() else None


def run_validation(
    *,
    cohort: Path | None = None,
    features: Iterable[Path] = (),
    events: Path | None = None,
    manifest: Path | None = None,
    run_dir: Path | None = None,
) -> dict:
    """Call tools/validate_corrected_inputs.validate_corrected_inputs with any subset of inputs."""
    return _validator().validate_corrected_inputs(
        cohort_path=_text(cohort),
        features_paths=[str(path) for path in features],
        events_path=_text(events),
        manifest_path=_text(manifest),
        run_dir=_text(run_dir),
    )


def failures(**kwargs: Any) -> list[str]:
    return list(run_validation(**kwargs)["failures"])


def manifest_content_sha(manifest: Path) -> str:
    """Content hash recorded in the manifest sidecar. load_split_manifest verifies it first."""
    _, metadata = _load_split_manifest()(manifest)
    return str(metadata["manifest_sha256"])


def run_record_problems(run_dir: Path, manifest: Path) -> list[str]:
    """Compare the manifest hash this run recorded with the manifest on disk now."""
    record = Path(run_dir) / RUN_RECORD_NAME
    if not record.exists():
        return []
    recorded = json.loads(record.read_text(encoding="utf-8")).get("manifest_sha256")
    try:
        current = manifest_content_sha(manifest)
    except Exception as exc:  # hash mismatch, missing sidecar or schema failure
        return [f"split manifest {manifest} does not load: {exc}"]
    if recorded != current:
        return [
            f"this run recorded manifest {recorded} but {manifest.name} now hashes to {current}"
        ]
    return []


def manifest_sidecar_problems(manifest: Path, *, seed: int, cohort_version: str) -> list[str]:
    """An existing manifest is reused only when the seed and cohort label match the profile."""
    sidecar = manifest.with_suffix(".json")
    if not sidecar.exists():
        return [f"{sidecar.name} is missing beside {manifest.name}"]
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    problems = []
    if int(metadata.get("seed", -1)) != int(seed):
        problems.append(f"manifest was built with seed {metadata.get('seed')}, the profile asks for {seed}")
    if str(metadata.get("cohort_version")) != str(cohort_version):
        problems.append(
            f"manifest cohort_version is {metadata.get('cohort_version')!r}, the profile asks for {cohort_version!r}"
        )
    return problems


def benchmark_manifest_problems(run_dir: Path, manifest: Path) -> list[str]:
    report = Path(run_dir) / "corrected_benchmark" / "benchmark_report.json"
    if not report.exists():
        return []
    recorded = json.loads(report.read_text(encoding="utf-8")).get("manifest_sha256")
    try:
        current = manifest_content_sha(manifest)
    except Exception as exc:
        return [f"split manifest does not load for the benchmark check: {exc}"]
    if recorded != current:
        return [f"benchmark report used manifest {recorded}, the manifest on disk is {current}"]
    return []


def csv_problems(path: Path, label: str) -> list[str]:
    path = Path(path)
    if not path.is_file():
        return [f"{label}: {path.name} was not written"]
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(itertools.islice(csv.reader(handle), 2))
    if len(rows) < 2:
        return [f"{label}: {path.name} has no data rows"]
    return []


def csv_row_count(path: Path) -> int:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return max(sum(1 for _ in csv.reader(handle)) - 1, 0)


def write_model_configs(target: Path, *, device: str, overrides: dict | None, lightgbm_gpu: bool) -> Path:
    """Copy configs/models into the run dir and apply device and profile parameter overrides."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for source in sorted(MODEL_CONFIG_DIR.glob("*.yaml")):
        shutil.copy2(source, target / source.name)
    updates: dict[str, dict[str, Any]] = {}
    if device == "cuda":
        updates = {name: dict(params) for name, params in GPU_MODEL_PARAMS.items()}
        if lightgbm_gpu:
            updates["lightgbm"] = dict(LIGHTGBM_GPU_PARAMS)
    for name, params in (overrides or {}).items():
        updates.setdefault(name, {}).update(params or {})
    for name, params in updates.items():
        path = target / f"{name}.yaml"
        if not path.exists():
            raise ValueError(f"model_configs refers to unknown model {name!r}; known: {sorted(p.stem for p in MODEL_CONFIG_DIR.glob('*.yaml'))}")
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data.setdefault("model", {}).setdefault("params", {}).update(params)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return target


def write_mafnet_config(target: Path, overrides: dict | None) -> Path:
    base = yaml.safe_load(MAFNET_CONFIG.read_text(encoding="utf-8")) or {}
    merged = deep_merge(base, overrides or {})
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(merged, sort_keys=False), encoding="utf-8")
    return target


def collect_results(run_dir: Path, run_name: str) -> dict:
    """Stack the per-model result tables into one CSV and index every CSV in the run dir."""
    import pandas as pd

    run_dir = Path(run_dir)
    records: list[dict] = []
    for stage, relative in RESULT_SOURCES:
        path = run_dir / relative
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame.insert(0, "run_name", run_name)
        frame.insert(1, "stage", stage)
        frame.insert(2, "source_file", str(path))
        records.extend(frame.to_dict(orient="records"))
    combined = pd.DataFrame(records)
    combined_path = run_dir / COMBINED_NAME
    combined.to_csv(combined_path, index=False)
    index_rows = [
        {"run_name": run_name, "csv_file": str(path)}
        for path in sorted(run_dir.rglob("*.csv"))
        if path.name not in (COMBINED_NAME, INDEX_NAME)
    ]
    index_path = run_dir / INDEX_NAME
    pd.DataFrame(index_rows, columns=["run_name", "csv_file"]).to_csv(index_path, index=False)
    return {"combined": combined_path, "index": index_path, "rows": int(len(combined))}


def read_json_file(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
