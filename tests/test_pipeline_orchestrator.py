"""Tests for the single orchestrator (`python -m pipeline`) and its two wrappers.

Nothing heavy runs here. A FakeRunner stands in for every subprocess and writes tiny synthetic
CSVs or JSON in the shape the real entry points write. The real validator, the real stage
records and the real resume logic run on those files. The wrapper parity checks run the
wrappers' --list-stages path only (no run directory, no commands).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"
for folder in (ROOT, SRC, TOOLS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from data.split_manifest import build_split_manifest, save_split_manifest  # noqa: E402
from pipeline import artifacts  # noqa: E402
from pipeline.cli import main as cli_main  # noqa: E402
from pipeline.engine import Orchestrator, select_stages  # noqa: E402
from pipeline.profiles import ProfileError, load_profile, resolve_layout  # noqa: E402
from pipeline.stages import STAGES  # noqa: E402

N_STAYS = 60
STAGE_NAMES = [
    "cohort",
    "features",
    "events",
    "storetime_report",
    "split_manifest",
    "validate_inputs",
    "train_suite",
    "train_xgboost",
    "train_benchmark",
    "evaluate",
    "report",
]
FULL_RUN_COMMANDS = [
    "cohort_selection",
    "feature_extraction_baseline",
    "feature_extraction_expanded",
    "build_first6h_events",
    "storetime_availability_report",
    "make_split_manifest",
    "model_suite",
    "xgboost_ablation",
    "corrected_benchmark",
    "final_summary",
]


# ---- synthetic data ----------------------------------------------------------------


def _cohort_frame() -> pd.DataFrame:
    ids = np.arange(N_STAYS)
    return pd.DataFrame(
        {
            "stay_id": 1000 + ids,
            "subject_id": 5000 + ids,
            "hadm_id": 9000 + ids,
            "intime": "2150-01-01 00:00:00",
            "outtime": "2150-01-02 00:00:00",
        }
    )


def _features_frame(expanded: bool) -> pd.DataFrame:
    cohort = _cohort_frame()
    frame = pd.DataFrame(
        {
            "stay_id": cohort["stay_id"],
            "subject_id": cohort["subject_id"],
            "hadm_id": cohort["hadm_id"],
            "mortality": (np.arange(N_STAYS) % 4 == 0).astype(int),
            "prior_metastatic_cancer": 0,
            "heart_rate_mean": np.linspace(60.0, 120.0, N_STAYS),
        }
    )
    if expanded:
        frame["lactate_max"] = np.linspace(0.5, 4.0, N_STAYS)
    return frame


def _events_frame(with_event_time: bool = True) -> pd.DataFrame:
    rows = []
    for stay in _cohort_frame()["stay_id"]:
        row = {"stay_id": int(stay), "storetime": "2150-01-01 00:30:00", "itemid": 220045, "value": 80.0}
        if with_event_time:
            row["event_time"] = "2150-01-01 01:00:00"
        rows.append(row)
    return pd.DataFrame(rows)


def _write_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _write_manifest(path: Path, features_path: Path, *, seed: int = 42, cohort_version: str = "test-cohort") -> None:
    frame = pd.read_csv(features_path, usecols=["stay_id", "subject_id", "mortality"])
    manifest, metadata = build_split_manifest(frame, seed=seed, cohort_version=cohort_version)
    save_split_manifest(manifest, metadata, path)


def _arg(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class FakeRunner:
    """Stands in for ProcessRunner. Each label writes what the real entry point would write."""

    def __init__(self, layout, *, events_valid: bool = True, fail_label: str | None = None):
        self.layout = layout
        self.events_valid = events_valid
        self.fail_label = fail_label
        self.calls: list[tuple[str, list[str]]] = []
        self._handlers = {
            "cohort_selection": self._cohort,
            "feature_extraction_baseline": self._features_baseline,
            "feature_extraction_expanded": self._features_expanded,
            "build_first6h_events": self._events,
            "storetime_availability_report": self._storetime,
            "make_split_manifest": self._manifest,
            "model_suite": self._model_suite,
            "xgboost_ablation": self._xgboost,
            "corrected_benchmark": self._benchmark,
            "final_summary": self._summary,
        }

    def run(self, label, argv, *, cwd):
        self.calls.append((label, [str(a) for a in argv]))
        if label == self.fail_label:
            return 1
        handler = self._handlers.get(label)
        if handler is None:
            raise AssertionError(f"unexpected command {label}")
        return handler([str(a) for a in argv])

    def log_path(self, label):
        return self.layout.run_dir / "logs" / f"{label}.log"

    def labels(self) -> list[str]:
        return [label for label, _ in self.calls]

    def _cohort(self, argv):
        _write_csv(self.layout.cohort, _cohort_frame())
        return 0

    def _features_baseline(self, argv):
        _write_csv(self.layout.baseline_features, _features_frame(expanded=False))
        return 0

    def _features_expanded(self, argv):
        _write_csv(self.layout.expanded_features, _features_frame(expanded=True))
        return 0

    def _events(self, argv):
        _write_csv(Path(_arg(argv, "--output-path")), _events_frame(with_event_time=self.events_valid))
        return 0

    def _storetime(self, argv):
        out = Path(_arg(argv, "--output-dir"))
        _write_csv(out / "storetime_availability.csv", pd.DataFrame({"bucket": ["all"], "n": [N_STAYS]}))
        (out / "storetime_availability.json").write_text("{}", encoding="utf-8")
        return 0

    def _manifest(self, argv):
        _write_manifest(
            Path(_arg(argv, "--output-path")),
            Path(_arg(argv, "--features-path")),
            seed=int(_arg(argv, "--seed")),
            cohort_version=_arg(argv, "--cohort-version"),
        )
        return 0

    def _model_suite(self, argv):
        out = Path(_arg(argv, "--output-dir"))
        _write_csv(out / "model_suite_results.csv", pd.DataFrame({"model": ["logistic"], "auc_roc": [0.7]}))
        _write_csv(out / "model_comparison_table.csv", pd.DataFrame({"model": ["logistic"]}))
        return 0

    def _xgboost(self, argv):
        out = Path(_arg(argv, "--output-dir"))
        _write_csv(out / "ablation_threshold_policy_results.csv", pd.DataFrame({"feature_set": ["expanded"]}))
        return 0

    def _benchmark(self, argv):
        out = Path(_arg(argv, "--output-dir"))
        seeds = [int(s) for s in _arg(argv, "--seeds").split(",")]
        min_seeds = int(_arg(argv, "--min-seeds"))
        if len(seeds) < min_seeds:  # the same guard run_corrected_benchmark applies
            return 1
        out.mkdir(parents=True, exist_ok=True)
        manifest_sha = artifacts.manifest_content_sha(Path(_arg(argv, "--split-manifest")))
        (out / "benchmark_report.json").write_text(
            json.dumps({"manifest_sha256": manifest_sha, "seeds": seeds, "min_seeds": min_seeds}),
            encoding="utf-8",
        )
        _write_csv(out / "benchmark_report.csv", pd.DataFrame({"section": ["model"], "model": ["LightGBM"]}))
        (out / "benchmark_report.md").write_text("# benchmark\n", encoding="utf-8")
        (out / "selection.json").write_text("{}", encoding="utf-8")
        return 0

    def _summary(self, argv):
        Path(_arg(argv, "--output-path")).write_text("# summary\n", encoding="utf-8")
        return 0


def _profile_file(tmp_path: Path, data_dir: Path) -> Path:
    data = {
        "name": "test",
        "description": "synthetic test profile",
        "data_dir": str(data_dir),
        "device": "cpu",
        "require_gpu": False,
        "preflight_tests": False,
        "seed": 42,
        "seeds": [1, 2],
        "min_seeds": 2,
        "cohort_version": "test-cohort",
        "skip_existing_artifacts": True,
        "rebuild_split_manifest": False,
        "target_col": "mortality",
        "bootstrap_iterations": 5,
        "n_boot": 5,
        "bootstrap_seed": 42,
        "models": ["logistic"],
        "feature_selection": {"method": "xgboost", "max_features": 5},
        "xgboost_ablation": {"n_estimators": 2, "early_stopping_rounds": 1},
        "model_configs": {"lightgbm_gpu": False, "overrides": {}},
        "mafnet": {"training": {"max_epochs": 1}},
        "stages": {},
        "report": {"final_summary": True},
        "paths": {},
    }
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture()
def setup(tmp_path):
    data_dir = tmp_path / "data"
    profile_path = _profile_file(tmp_path, data_dir)
    run_dir = tmp_path / "results" / "run_a"
    return {"profile": profile_path, "run_dir": run_dir, "tmp": tmp_path}


def _layout(profile_path: Path, run_dir: Path):
    return resolve_layout(load_profile(str(profile_path)), run_dir)


def _orchestrate(
    profile_path: Path,
    run_dir: Path,
    *,
    overrides=(),
    from_stage=None,
    only=None,
    dry_run=False,
    events_valid=True,
    fail_label=None,
):
    profile = load_profile(str(profile_path), overrides)
    layout = resolve_layout(profile, run_dir)
    runner = FakeRunner(layout, events_valid=events_valid, fail_label=fail_label)
    lines: list[str] = []
    orchestrator = Orchestrator(profile, layout, runner, python=sys.executable, echo=lines.append)
    rc = orchestrator.run(from_stage=from_stage, only=only, dry_run=dry_run, invocation=["test"])
    return rc, runner, lines


def _record(run_dir: Path, stage: str) -> dict:
    return json.loads((run_dir / "stage_records" / f"{stage}.json").read_text(encoding="utf-8"))


def _header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle))


# ---- stage plan and selection ----------------------------------------------------------


def test_stage_order_and_groups_are_fixed():
    assert [stage.name for stage in STAGES] == STAGE_NAMES
    groups = {stage.name: stage.group for stage in STAGES if stage.group}
    assert groups == {"train_suite": "train", "train_xgboost": "train", "train_benchmark": "train"}


def test_select_stages_applies_from_stage_and_only_and_group_alias():
    assert [s.name for s in select_stages(from_stage="events")][:2] == ["events", "storetime_report"]
    assert [s.name for s in select_stages(only="train")] == ["train_suite", "train_xgboost", "train_benchmark"]
    picked = select_stages(from_stage="events", only="train,evaluate")
    assert [s.name for s in picked] == ["train_suite", "train_xgboost", "train_benchmark", "evaluate"]
    with pytest.raises(ValueError, match="unknown stage"):
        select_stages(only="nope")
    with pytest.raises(ValueError, match="unknown stage"):
        select_stages(from_stage="nope")


def test_list_stages_prints_plan_and_runs_nothing(setup, capsys):
    rc = cli_main(["list-stages", "--profile", str(setup["profile"]), "--set", "stages.storetime_report=false"])
    assert rc == 0
    rows = [line.split("\t") for line in capsys.readouterr().out.splitlines() if line[:2].isdigit()]
    assert [row[1] for row in rows] == STAGE_NAMES
    assert rows[3][1:3] == ["storetime_report", "disabled"]
    assert rows[0][2] == "enabled"
    assert not setup["run_dir"].exists()


def test_dry_run_prints_decisions_and_writes_nothing(setup):
    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"], dry_run=True)
    assert rc == 0
    assert runner.calls == []
    assert not (setup["run_dir"] / "stage_records").exists()
    assert any(line.startswith("PLAN  cohort") and "run" in line for line in lines)


# ---- full run, records, hashes -----------------------------------------------------------


def test_full_run_writes_stage_records_with_hashes(setup):
    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"])
    assert rc == 0, lines
    assert runner.labels() == FULL_RUN_COMMANDS

    run_dir = setup["run_dir"]
    for stage in STAGE_NAMES:
        record = _record(run_dir, stage)
        assert record["status"] == "completed", stage
        assert {"started_at", "ended_at", "parameters", "inputs", "outputs", "commands"} <= set(record)
        for entry in record["outputs"].values():
            assert Path(entry["path"]).exists()
            assert entry["sha256"] == artifacts.file_sha(Path(entry["path"]))

    events_record = _record(run_dir, "events")
    assert events_record["inputs"]["cohort"]["sha256"] == artifacts.file_sha(_layout(setup["profile"], run_dir).cohort)
    assert _record(run_dir, "split_manifest")["parameters"]["seed"] == 42

    state = json.loads((run_dir / "pipeline_run.json").read_text(encoding="utf-8"))
    assert state["invocations"][-1]["result"] == "completed"
    assert (run_dir / "split_manifest_record.json").exists()
    assert json.loads((run_dir / "overnight_manifest.json").read_text(encoding="utf-8"))["n_combined_rows"] > 0


def test_demo_profile_passes_min_seeds_guard_explicitly(setup):
    rc, runner, _ = _orchestrate(setup["profile"], setup["run_dir"])
    assert rc == 0
    argv = dict(runner.calls)["corrected_benchmark"]
    assert _arg(argv, "--min-seeds") == "2"
    assert _arg(argv, "--seeds") == "1,2"


def test_resume_skips_completed_validated_stages(setup):
    assert _orchestrate(setup["profile"], setup["run_dir"])[0] == 0
    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"])
    assert rc == 0
    assert runner.calls == []
    assert any(line.startswith("SKIP  cohort") for line in lines)


def test_adopts_validated_outputs_when_records_are_missing(setup):
    assert _orchestrate(setup["profile"], setup["run_dir"])[0] == 0
    shutil.rmtree(setup["run_dir"] / "stage_records")
    rc, runner, _ = _orchestrate(setup["profile"], setup["run_dir"])
    assert rc == 0
    assert runner.calls == []
    assert _record(setup["run_dir"], "events")["outcome"] == "adopted"


def test_interrupted_stage_is_rerun_and_downstream_follows(setup):
    assert _orchestrate(setup["profile"], setup["run_dir"])[0] == 0
    record_file = setup["run_dir"] / "stage_records" / "train_xgboost.json"
    record = json.loads(record_file.read_text(encoding="utf-8"))
    record["status"] = "running"  # what an interrupted run leaves behind
    record_file.write_text(json.dumps(record), encoding="utf-8")

    rc, runner, _ = _orchestrate(setup["profile"], setup["run_dir"])
    assert rc == 0
    # The rebuilt ablation forces evaluate and report, which read it. Nothing else reruns.
    assert runner.labels() == ["xgboost_ablation", "final_summary"]


def test_stale_events_without_event_time_are_rebuilt_not_reused(setup):
    assert _orchestrate(setup["profile"], setup["run_dir"])[0] == 0
    layout = _layout(setup["profile"], setup["run_dir"])
    _write_csv(layout.events, _events_frame(with_event_time=False))  # the stale file
    assert "event_time" not in _header(layout.events)

    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"], events_valid=True)
    assert rc == 0, lines
    assert "event_time" in _header(layout.events)
    # Rebuilding events forces the validator, the three train stages, evaluate and report.
    assert runner.labels() == [
        "build_first6h_events",
        "model_suite",
        "xgboost_ablation",
        "corrected_benchmark",
        "final_summary",
    ]
    assert _record(setup["run_dir"], "events")["outcome"] == "built"


def test_rebuilt_events_that_still_lack_event_time_stop_the_run(setup):
    assert _orchestrate(setup["profile"], setup["run_dir"])[0] == 0
    layout = _layout(setup["profile"], setup["run_dir"])
    _write_csv(layout.events, _events_frame(with_event_time=False))

    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"], events_valid=False)
    assert rc == 1
    assert runner.labels() == ["build_first6h_events"]
    assert any("event_time" in line for line in lines if line.startswith("STOP"))
    assert _record(setup["run_dir"], "events")["status"] == "failed"


def test_changed_manifest_stops_the_run_before_any_stage(setup):
    assert _orchestrate(setup["profile"], setup["run_dir"])[0] == 0
    layout = _layout(setup["profile"], setup["run_dir"])
    _write_manifest(layout.split_manifest, layout.expanded_features, seed=7)  # a different split

    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"])
    assert rc == 1
    assert runner.calls == []
    assert any(line.startswith("STOP") and "changed" in line for line in lines)


def test_existing_manifest_with_another_seed_is_not_reused(setup):
    layout = _layout(setup["profile"], setup["run_dir"])
    # Build the cohort and features first, then a manifest for a different seed beside them.
    _write_csv(layout.cohort, _cohort_frame())
    _write_csv(layout.baseline_features, _features_frame(expanded=False))
    _write_csv(layout.expanded_features, _features_frame(expanded=True))
    _write_manifest(layout.split_manifest, layout.expanded_features, seed=7)

    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"])
    assert rc == 1
    assert "make_split_manifest" not in runner.labels()
    assert any("seed 7" in line for line in lines if line.startswith("STOP"))

    rc, runner, lines = _orchestrate(
        setup["profile"], setup["run_dir"], overrides=["rebuild_split_manifest=true"]
    )
    assert "make_split_manifest" in runner.labels()
    assert _record(setup["run_dir"], "split_manifest")["status"] == "completed"


def test_command_failure_is_recorded_and_stops(setup):
    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"], fail_label="cohort_selection")
    assert rc == 1
    record = _record(setup["run_dir"], "cohort")
    assert record["status"] == "failed"
    assert "cohort_selection exited with status 1" in record["message"]
    assert runner.labels() == ["cohort_selection"]


def test_from_stage_and_only_select_the_right_stages(setup):
    assert _orchestrate(setup["profile"], setup["run_dir"])[0] == 0
    layout = _layout(setup["profile"], setup["run_dir"])

    layout.events.unlink()
    rc, runner, _ = _orchestrate(setup["profile"], setup["run_dir"], only="events")
    assert rc == 0
    assert runner.labels() == ["build_first6h_events"]

    rc, runner, _ = _orchestrate(
        setup["profile"], setup["run_dir"], only="train", overrides=["skip_existing_artifacts=false"]
    )
    assert rc == 0
    # --only train selects the three train stages only; evaluate and report are not selected.
    assert runner.labels() == ["model_suite", "xgboost_ablation", "corrected_benchmark"]

    rc, runner, _ = _orchestrate(
        setup["profile"], setup["run_dir"], from_stage="train_benchmark", overrides=["skip_existing_artifacts=false"]
    )
    assert rc == 0
    assert runner.labels() == ["corrected_benchmark", "final_summary"]


def test_selected_stage_with_missing_input_stops(setup):
    rc, runner, lines = _orchestrate(setup["profile"], setup["run_dir"], only="train_benchmark")
    assert rc == 1
    assert runner.calls == []
    assert any("input 'events' is missing" in line for line in lines)


def test_cli_rejects_unknown_stage_with_usage_error(setup):
    rc = cli_main(["run", "--profile", str(setup["profile"]), "--run-dir", str(setup["run_dir"]), "--only", "nope"])
    assert rc == 2
    assert not setup["run_dir"].exists()


def test_run_record_name_matches_the_validator():
    vci = pytest.importorskip("validate_corrected_inputs", reason="needs tools on sys.path")
    assert artifacts.RUN_RECORD_NAME == vci.RUN_RECORD_NAME


# ---- profiles -----------------------------------------------------------------------


def test_real_profiles_load_with_their_guards():
    demo = load_profile("demo")
    assert demo.get("device") == "cpu"
    assert demo.get("seeds") == [1, 2]
    assert demo.get("min_seeds") == 2

    full = load_profile("full")
    assert full.get("device") == "cuda"
    assert full.get("require_gpu") is True
    assert len(full.get("seeds")) >= 3
    assert full.get("min_seeds") == 3


def test_profile_overrides_apply_without_touching_the_file():
    overridden = load_profile(
        "demo",
        ["seed=7", "stages.report=false", "cohort_version=2026-11-26", "feature_selection.max_features=9"],
    )
    assert overridden.get("seed") == 7
    assert overridden.get("stages.report") is False
    assert overridden.get("cohort_version") == "2026-11-26"
    assert overridden.get("feature_selection.max_features") == 9
    assert load_profile("demo").get("seed") == 42


@pytest.mark.parametrize(
    "name, overrides",
    [
        ("demo", ["unknown_key=1"]),
        ("full", ["seeds=[1]"]),  # fewer seeds than min_seeds
        ("demo", ["stages.bogus=true"]),
        ("demo", ["seed"]),  # no KEY=VALUE
        ("demo", ["device=tpu"]),
    ],
)
def test_bad_profiles_and_overrides_are_rejected(name, overrides):
    with pytest.raises(ProfileError):
        load_profile(name, overrides)


def test_model_config_writer_applies_gpu_params_only_on_cuda(tmp_path):
    gpu = artifacts.write_model_configs(tmp_path / "gpu", device="cuda", overrides={"xgboost": {"n_estimators": 20}}, lightgbm_gpu=True)
    cpu = artifacts.write_model_configs(tmp_path / "cpu", device="cpu", overrides={}, lightgbm_gpu=True)
    gpu_xgb = yaml.safe_load((gpu / "xgboost.yaml").read_text(encoding="utf-8"))["model"]["params"]
    cpu_xgb = yaml.safe_load((cpu / "xgboost.yaml").read_text(encoding="utf-8"))["model"]["params"]
    assert gpu_xgb["device"] == "cuda" and gpu_xgb["n_estimators"] == 20
    assert cpu_xgb.get("device") != "cuda"
    gpu_lgb = yaml.safe_load((gpu / "lightgbm.yaml").read_text(encoding="utf-8"))["model"]["params"]
    assert gpu_lgb["device_type"] == "gpu"


def test_collect_results_stacks_available_tables(tmp_path):
    run_dir = tmp_path / "run"
    _write_csv(run_dir / "model_suite" / "model_suite_results.csv", pd.DataFrame({"model": ["logistic"]}))
    _write_csv(run_dir / "corrected_benchmark" / "benchmark_report.csv", pd.DataFrame({"section": ["model"]}))
    result = artifacts.collect_results(run_dir, "run")
    combined = pd.read_csv(result["combined"])
    assert list(combined["stage"]) == ["model_suite_results", "corrected_benchmark"]
    assert set(combined["run_name"]) == {"run"}
    assert result["rows"] == 2


# ---- wrappers -----------------------------------------------------------------------

SH_WRAPPER = ROOT / "scripts" / "run_overnight_training.sh"
PS_WRAPPER = ROOT / "scripts" / "run_overnight_training.ps1"


def test_wrappers_delegate_to_the_orchestrator_and_run_no_stage_directly():
    for wrapper in (SH_WRAPPER, PS_WRAPPER):
        text = wrapper.read_text(encoding="utf-8")
        assert "-m pipeline run" in text, wrapper.name
        assert "list-stages" in text, wrapper.name
        for direct in (
            "src/experiments/run_model_suite.py",
            "tools/run_xgboost_ablation.py",
            "run_corrected_benchmark.py",
            "build_first6h_events.py",
            "cohort_selection.py",
            "train_mafnet.py",
            "make_split_manifest.py",
            "<<'PY'",
        ):
            assert direct not in text, f"{wrapper.name} still runs {direct}"


def _bash() -> str | None:
    found = shutil.which("bash")
    if found and "system32" not in found.lower():  # skip the WSL launcher
        return found
    return None


def _powershell() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def _plan_lines(text: str) -> list[str]:
    return [line.rstrip("\r") for line in text.splitlines() if line.strip() and (line.startswith("#") or line[:2].isdigit())]


def _direct_plan(profile: str = "full", overrides: tuple[str, ...] = ()) -> list[str]:
    args = [sys.executable, "-m", "pipeline", "list-stages", "--profile", profile]
    for item in overrides:
        args += ["--set", item]
    done = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True)
    return _plan_lines(done.stdout)


@pytest.mark.skipif(_bash() is None, reason="needs Git Bash")
def test_bash_wrapper_list_stages_matches_orchestrator():
    env = {**os.environ, "PYTHON": sys.executable, "PYTHONNOUSERSITE": "1"}
    env.pop("PIPELINE_PROFILE", None)
    done = subprocess.run([_bash(), SH_WRAPPER.as_posix(), "--list-stages"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert _plan_lines(done.stdout) == _direct_plan("full")


@pytest.mark.skipif(_bash() is None, reason="needs Git Bash")
def test_bash_wrapper_maps_knobs_onto_overrides():
    env = {**os.environ, "PYTHON": sys.executable, "RUN_STORETIME_REPORT": "0", "PIPELINE_PROFILE": "demo"}
    done = subprocess.run([_bash(), SH_WRAPPER.as_posix(), "--list-stages"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert _plan_lines(done.stdout) == _direct_plan("demo", ("stages.storetime_report=false",))


@pytest.mark.skipif(_powershell() is None or sys.platform != "win32", reason="needs Windows PowerShell")
def test_powershell_wrapper_list_stages_matches_orchestrator():
    env = {**os.environ, "PYTHON": sys.executable}
    done = subprocess.run(
        [_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PS_WRAPPER), "-ListStages"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert _plan_lines(done.stdout) == _direct_plan("full")
