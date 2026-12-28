"""Pipeline profiles: YAML under configs/pipeline/, with dotted --set overrides.

A profile sets data paths, device, seeds, model sizes, epochs, the feature-selection
budget and which stages run. Overrides are applied after the file is read, one dotted
key at a time, with each value parsed as YAML:

    python -m pipeline run --profile full --set seed=7 --set stages.report=false
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "configs" / "pipeline"
PROFILE_NAMES = ("demo", "full")
DEVICES = ("cpu", "cuda")
FEATURE_METHODS = ("none", "xgboost", "logistic")
STAGE_TOGGLES = ("storetime_report", "train_suite", "train_xgboost", "train_benchmark", "evaluate", "report")
PATH_KEYS = ("cohort", "baseline_features", "expanded_features", "events", "split_manifest")
TOP_LEVEL_KEYS = (
    "name",
    "description",
    "data_dir",
    "device",
    "require_gpu",
    "seed",
    "seeds",
    "min_seeds",
    "cohort_version",
    "skip_existing_artifacts",
    "rebuild_split_manifest",
    "preflight_tests",
    "target_col",
    "bootstrap_iterations",
    "n_boot",
    "bootstrap_seed",
    "models",
    "feature_selection",
    "xgboost_ablation",
    "model_configs",
    "mafnet",
    "stages",
    "report",
    "paths",
)


class ProfileError(ValueError):
    """A profile file or a --set override is malformed."""


def deep_merge(base: dict | None, override: dict | None) -> dict:
    """Recursively merge two mappings without mutating either input."""
    merged = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_override(text: str) -> tuple[str, Any]:
    """Split KEY=VALUE and parse VALUE as YAML. Dates stay strings (cohort labels look like dates)."""
    if "=" not in text:
        raise ProfileError(f"--set expects KEY=VALUE, got {text!r}")
    key, raw = text.split("=", 1)
    key = key.strip()
    if not key:
        raise ProfileError(f"--set has an empty key: {text!r}")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ProfileError(f"--set {key}: value {raw!r} is not valid YAML ({exc})") from exc
    if isinstance(value, (_dt.date, _dt.datetime)):
        value = raw.strip()
    return key, value


def set_dotted(data: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    if not all(keys):
        raise ProfileError(f"--set key {dotted!r} has an empty segment")
    node = data
    for key in keys[:-1]:
        child = node.get(key)
        if child is None:
            child = {}
            node[key] = child
        elif not isinstance(child, dict):
            raise ProfileError(f"--set {dotted}: '{key}' is not a mapping in the profile")
        node = child
    node[keys[-1]] = value


@dataclass(frozen=True)
class Profile:
    name: str
    source: str
    data: dict
    sha256: str

    def get(self, dotted: str, default: Any = None) -> Any:
        """Dotted lookup. Missing keys and explicit nulls return the default."""
        node: Any = self.data
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return default if node is None else node


def resolve_profile_path(name_or_path: str) -> Path:
    if name_or_path in PROFILE_NAMES:
        return PROFILE_DIR / f"{name_or_path}.yaml"
    candidate = Path(name_or_path)
    if candidate.suffix.lower() in (".yaml", ".yml") or candidate.exists():
        return candidate
    raise ProfileError(f"unknown profile {name_or_path!r}: use {', '.join(PROFILE_NAMES)} or a YAML path")


def load_profile(name_or_path: str, overrides: Iterable[str] = ()) -> Profile:
    path = resolve_profile_path(name_or_path)
    if not path.exists():
        raise ProfileError(f"profile file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ProfileError(f"{path}: a profile must be a mapping")
    data = copy.deepcopy(raw)
    for text in overrides:
        key, value = parse_override(text)
        set_dotted(data, key, value)
    validate_profile(data, source=str(path))
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return Profile(name=str(data.get("name") or path.stem), source=str(path), data=data, sha256=digest)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item for item in value)


def validate_profile(data: dict, source: str = "profile") -> None:
    problems: list[str] = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    unknown = sorted(set(data) - set(TOP_LEVEL_KEYS))
    need(not unknown, f"unknown key(s) {unknown}; known keys are {list(TOP_LEVEL_KEYS)}")
    need(isinstance(data.get("data_dir"), str) and bool(data.get("data_dir")), "data_dir must be a non-empty path")
    need(data.get("device") in DEVICES, f"device must be one of {DEVICES}")
    for key in ("require_gpu", "skip_existing_artifacts", "rebuild_split_manifest", "preflight_tests"):
        if key in data:
            need(isinstance(data[key], bool), f"{key} must be true or false")
    need(_is_int(data.get("seed")), "seed must be an integer")
    seeds = data.get("seeds")
    seeds_ok = (
        isinstance(seeds, list)
        and bool(seeds)
        and all(_is_int(s) for s in seeds)
        and len(set(seeds)) == len(seeds)
    )
    need(seeds_ok, "seeds must be a non-empty list of distinct integers")
    min_seeds = data.get("min_seeds")
    need(_is_int(min_seeds) and min_seeds >= 1, "min_seeds must be an integer >= 1")
    if seeds_ok and _is_int(min_seeds) and min_seeds >= 1:
        need(
            len(seeds) >= min_seeds,
            f"seeds has {len(seeds)} entries but min_seeds is {min_seeds}; "
            "run_corrected_benchmark refuses fewer seeds than min_seeds",
        )
    need(data.get("cohort_version") is None or isinstance(data.get("cohort_version"), str), "cohort_version must be a string or null")
    need(isinstance(data.get("target_col", "mortality"), str), "target_col must be a string")
    for key in ("bootstrap_iterations", "n_boot", "bootstrap_seed"):
        if key in data:
            need(_is_int(data[key]) and data[key] >= 1, f"{key} must be an integer >= 1")
    if "models" in data:
        need(_is_str_list(data["models"]), "models must be a non-empty list of model names")
    selection = data.get("feature_selection", {}) or {}
    need(isinstance(selection, dict), "feature_selection must be a mapping")
    if isinstance(selection, dict):
        method = selection.get("method", "none")
        need(method in FEATURE_METHODS, f"feature_selection.method must be one of {FEATURE_METHODS}")
        max_features = selection.get("max_features")
        need(max_features is None or (_is_int(max_features) and max_features >= 1), "feature_selection.max_features must be a positive integer or null")
        if method != "none":
            need(max_features is not None, "feature_selection.max_features is required when the method is not none")
    ablation = data.get("xgboost_ablation", {}) or {}
    need(isinstance(ablation, dict), "xgboost_ablation must be a mapping")
    if isinstance(ablation, dict):
        for key in ("n_estimators", "early_stopping_rounds"):
            if key in ablation:
                need(_is_int(ablation[key]) and ablation[key] >= 1, f"xgboost_ablation.{key} must be an integer >= 1")
    stages = data.get("stages", {}) or {}
    need(isinstance(stages, dict), "stages must be a mapping")
    if isinstance(stages, dict):
        need(set(stages) <= set(STAGE_TOGGLES), f"stages keys must be among {STAGE_TOGGLES}")
        need(all(isinstance(v, bool) for v in stages.values()), "stages values must be true or false")
    report = data.get("report", {}) or {}
    need(isinstance(report, dict) and isinstance(report.get("final_summary", True), bool), "report.final_summary must be true or false")
    paths = data.get("paths", {}) or {}
    need(isinstance(paths, dict) and set(paths) <= set(PATH_KEYS), f"paths keys must be among {PATH_KEYS}")
    model_configs = data.get("model_configs", {}) or {}
    need(isinstance(model_configs, dict), "model_configs must be a mapping")
    if isinstance(model_configs, dict):
        need(isinstance(model_configs.get("lightgbm_gpu", False), bool), "model_configs.lightgbm_gpu must be true or false")
        overrides = model_configs.get("overrides", {}) or {}
        need(
            isinstance(overrides, dict) and all(isinstance(v, dict) for v in overrides.values()),
            "model_configs.overrides must map model names to parameter mappings",
        )
    need(isinstance(data.get("mafnet", {}) or {}, dict), "mafnet must be a mapping of model/training overrides")
    if problems:
        raise ProfileError(f"{source}: " + "; ".join(problems))


@dataclass(frozen=True)
class Layout:
    """Every path a stage reads or writes. Relative profile paths resolve against the checkout root."""

    data_dir: Path
    run_dir: Path
    cohort: Path
    baseline_features: Path
    expanded_features: Path
    events: Path
    split_manifest: Path

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def icu_dir(self) -> Path:
        return self.data_dir / "icu"

    @property
    def hosp_dir(self) -> Path:
        return self.data_dir / "hosp"


def _absolute(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def resolve_layout(profile: Profile, run_dir: str | Path) -> Layout:
    data_dir = _absolute(profile.get("data_dir"))
    processed = data_dir / "processed"
    overrides = profile.get("paths", {}) or {}

    def pick(key: str, default: Path) -> Path:
        value = overrides.get(key)
        return _absolute(value) if value else default

    return Layout(
        data_dir=data_dir,
        run_dir=_absolute(run_dir),
        cohort=pick("cohort", processed / "final_cohort.csv"),
        baseline_features=pick("baseline_features", processed / "extracted_features.csv"),
        expanded_features=pick("expanded_features", processed / "extracted_features_expanded.csv"),
        events=pick("events", processed / "first6h_events.csv"),
        split_manifest=pick("split_manifest", processed / "split_manifest.csv"),
    )
