"""The fixed stage list, in order. Each stage calls an existing entry point; none reimplements one.

Entry points used (CLI unless noted):
  cohort               src/cohort_selection.py (no arguments; reads ICU_DATA_DIR, writes <data_dir>/processed)
  features             src/feature_extraction.py --disable/--enable-expanded-features (same location)
  events               tools/build_first6h_events.py
  storetime_report     tools/report_storetime_availability.py
  split_manifest       tools/make_split_manifest.py
  validate_inputs      tools/validate_corrected_inputs.validate_corrected_inputs (function)
  train_suite          src/experiments/run_model_suite.py
  train_xgboost        tools/run_xgboost_ablation.py
  train_benchmark      src/experiments/run_corrected_benchmark.py (static-only + MAFNet-T+S + MAFNet-Full x seeds, LightGBM)
  evaluate             collects the CSV outputs (artifacts.collect_results) and checks manifest hashes
  report               src/experiments/generate_final_summary.py and the run manifest
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import artifacts
from .base import Context, Stage, StageError
from .profiles import ROOT
from .records import read_record, utc_now, write_json

SPLIT_VALID_SIZE = 0.20  # tools/make_split_manifest.py defaults, recorded so a changed split is visible
SPLIT_TEST_SIZE = 0.20
STORETIME_STEM = "storetime_availability"


def _selection_args(ctx: Context) -> list[str]:
    method = ctx.get("feature_selection.method", "none")
    args = ["--feature-selection", method]
    if method != "none":
        args += ["--max-features", str(ctx.get("feature_selection.max_features"))]
    return args


def _cohort_version(ctx: Context) -> str:
    return str(ctx.get("cohort_version") or ctx.layout.run_dir.name)


class CohortStage(Stage):
    name = "cohort"
    summary = "Cohort selection"

    def parameters(self, ctx: Context) -> dict[str, Any]:
        return {"data_dir": str(ctx.layout.data_dir)}

    def outputs(self, ctx: Context) -> dict[str, Path]:
        return {"cohort": ctx.layout.cohort}

    def execute(self, ctx: Context) -> str:
        ctx.run("cohort_selection", ctx.cmd("src/cohort_selection.py"))
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        return artifacts.failures(cohort=ctx.layout.cohort)


class FeaturesStage(Stage):
    name = "features"
    summary = "Extracted features, baseline and expanded"
    depends_on = ("cohort",)

    def inputs(self, ctx: Context) -> dict[str, Path]:
        return {"cohort": ctx.layout.cohort}

    def outputs(self, ctx: Context) -> dict[str, Path]:
        return {"baseline": ctx.layout.baseline_features, "expanded": ctx.layout.expanded_features}

    def parameters(self, ctx: Context) -> dict[str, Any]:
        return {"feature_config_sha256": artifacts.file_sha(ROOT / "configs" / "features_expanded.yaml")}

    def execute(self, ctx: Context) -> str:
        ctx.run("feature_extraction_baseline", ctx.cmd("src/feature_extraction.py", "--disable-expanded-features"))
        ctx.run("feature_extraction_expanded", ctx.cmd("src/feature_extraction.py", "--enable-expanded-features"))
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        return artifacts.failures(
            cohort=ctx.layout.cohort,
            features=[ctx.layout.baseline_features, ctx.layout.expanded_features],
        )


class EventsStage(Stage):
    name = "events"
    summary = "Six-hour long-form events with event_time and storetime"
    depends_on = ("cohort",)

    def inputs(self, ctx: Context) -> dict[str, Path]:
        return {"cohort": ctx.layout.cohort}

    def outputs(self, ctx: Context) -> dict[str, Path]:
        return {"events": ctx.layout.events}

    def execute(self, ctx: Context) -> str:
        layout = ctx.layout
        ctx.run(
            "build_first6h_events",
            ctx.cmd(
                "tools/build_first6h_events.py",
                "--cohort-path", layout.cohort,
                "--icu-dir", layout.icu_dir,
                "--hosp-dir", layout.hosp_dir,
                "--output-path", layout.events,
            ),
        )
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        return artifacts.failures(cohort=ctx.layout.cohort, events=ctx.layout.events)


class StoretimeStage(Stage):
    name = "storetime_report"
    summary = "Storetime availability report (measured before any exclusion)"
    depends_on = ("cohort",)
    toggle = "storetime_report"

    def inputs(self, ctx: Context) -> dict[str, Path]:
        return {"cohort": ctx.layout.cohort}

    def _out_dir(self, ctx: Context) -> Path:
        return ctx.layout.run_dir / STORETIME_STEM

    def outputs(self, ctx: Context) -> dict[str, Path]:
        out = self._out_dir(ctx)
        return {"csv": out / f"{STORETIME_STEM}.csv", "json": out / f"{STORETIME_STEM}.json"}

    def execute(self, ctx: Context) -> str:
        layout = ctx.layout
        ctx.run(
            "storetime_availability_report",
            ctx.cmd(
                "tools/report_storetime_availability.py",
                "--cohort-path", layout.cohort,
                "--icu-dir", layout.icu_dir,
                "--hosp-dir", layout.hosp_dir,
                "--output-dir", self._out_dir(ctx),
            ),
        )
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        return artifacts.csv_problems(self.outputs(ctx)["csv"], "storetime report")


class SplitManifestStage(Stage):
    name = "split_manifest"
    summary = "Shared patient-grouped split manifest"
    depends_on = ("cohort", "features")

    def inputs(self, ctx: Context) -> dict[str, Path]:
        return {"cohort": ctx.layout.cohort, "expanded_features": ctx.layout.expanded_features}

    def outputs(self, ctx: Context) -> dict[str, Path]:
        return {"manifest": ctx.layout.split_manifest}

    def parameters(self, ctx: Context) -> dict[str, Any]:
        return {
            "seed": ctx.get("seed"),
            "cohort_version": _cohort_version(ctx),
            "valid_size": SPLIT_VALID_SIZE,
            "test_size": SPLIT_TEST_SIZE,
        }

    def validate(self, ctx: Context) -> list[str]:
        layout = ctx.layout
        problems = artifacts.failures(
            cohort=layout.cohort, features=[layout.expanded_features], manifest=layout.split_manifest
        )
        if layout.split_manifest.exists():
            problems += artifacts.manifest_sidecar_problems(
                layout.split_manifest, seed=ctx.get("seed"), cohort_version=_cohort_version(ctx)
            )
        return problems

    def execute(self, ctx: Context) -> str:
        layout = ctx.layout
        manifest = layout.split_manifest
        if manifest.exists() and not ctx.get("rebuild_split_manifest", False):
            problems = self.validate(ctx)
            if problems:
                raise StageError(
                    "the existing split manifest is not reused silently: "
                    + "; ".join(problems)
                    + ". Restore the matching cohort, features and seed, or set rebuild_split_manifest=true "
                    "to replace it on purpose (runs that used the old manifest will then stop)."
                )
            return "reused"
        args: list[Any] = [
            "--features-path", layout.expanded_features,
            "--output-path", manifest,
            "--cohort-version", _cohort_version(ctx),
            "--seed", ctx.get("seed"),
        ]
        if manifest.exists():
            args.append("--overwrite")
        ctx.run("make_split_manifest", ctx.cmd("tools/make_split_manifest.py", *args))
        return "built"


class ValidateInputsStage(Stage):
    name = "validate_inputs"
    summary = "Validate every model input together (hard stop before any model)"
    depends_on = ("cohort", "features", "events", "split_manifest")

    def inputs(self, ctx: Context) -> dict[str, Path]:
        layout = ctx.layout
        return {
            "cohort": layout.cohort,
            "baseline_features": layout.baseline_features,
            "expanded_features": layout.expanded_features,
            "events": layout.events,
            "split_manifest": layout.split_manifest,
        }

    def outputs(self, ctx: Context) -> dict[str, Path]:
        run_dir = ctx.layout.run_dir
        return {
            "report": run_dir / "corrected_input_validation.json",
            "manifest_record": run_dir / artifacts.RUN_RECORD_NAME,
        }

    def validate(self, ctx: Context) -> list[str]:
        layout = ctx.layout
        problems = artifacts.failures(
            cohort=layout.cohort,
            features=[layout.baseline_features, layout.expanded_features],
            events=layout.events,
            manifest=layout.split_manifest,
        )
        return problems + artifacts.run_record_problems(layout.run_dir, layout.split_manifest)

    def execute(self, ctx: Context) -> str:
        layout = ctx.layout
        result = artifacts.run_validation(
            cohort=layout.cohort,
            features=[layout.baseline_features, layout.expanded_features],
            events=layout.events,
            manifest=layout.split_manifest,
            run_dir=layout.run_dir,
        )
        write_json(layout.run_dir / "corrected_input_validation.json", result)
        if not result["passed"]:
            raise StageError(
                "corrected inputs failed validation; no model step was run: " + "; ".join(result["failures"])
            )
        return "built"


class _TrainStage(Stage):
    group = "train"
    depends_on = ("validate_inputs",)


class TrainSuiteStage(_TrainStage):
    name = "train_suite"
    summary = "Tabular model suite on the expanded features"
    toggle = "train_suite"

    def inputs(self, ctx: Context) -> dict[str, Path]:
        return {"expanded_features": ctx.layout.expanded_features, "split_manifest": ctx.layout.split_manifest}

    def outputs(self, ctx: Context) -> dict[str, Path]:
        out = ctx.layout.run_dir / "model_suite"
        return {"results": out / "model_suite_results.csv", "comparison": out / "model_comparison_table.csv"}

    def parameters(self, ctx: Context) -> dict[str, Any]:
        return {
            "models": ctx.get("models", []),
            "seed": ctx.get("seed"),
            "target_col": ctx.get("target_col", "mortality"),
            "bootstrap_iterations": ctx.get("bootstrap_iterations", 200),
            "feature_selection": ctx.get("feature_selection", {}),
            "device": ctx.get("device"),
            "model_configs": ctx.get("model_configs", {}),
        }

    def execute(self, ctx: Context) -> str:
        layout = ctx.layout
        config_dir = artifacts.write_model_configs(
            layout.run_dir / "model_configs",
            device=ctx.get("device"),
            overrides=ctx.get("model_configs.overrides", {}),
            lightgbm_gpu=bool(ctx.get("model_configs.lightgbm_gpu", False)),
        )
        ctx.run(
            "model_suite",
            ctx.cmd(
                "src/experiments/run_model_suite.py",
                "--data-path", layout.expanded_features,
                "--target-col", ctx.get("target_col", "mortality"),
                "--split-manifest", layout.split_manifest,
                "--output-dir", layout.run_dir / "model_suite",
                "--config-dir", config_dir,
                "--models", ",".join(ctx.get("models", [])),
                "--seed", ctx.get("seed"),
                "--bootstrap-iterations", ctx.get("bootstrap_iterations", 200),
                *_selection_args(ctx),
            ),
        )
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        outputs = self.outputs(ctx)
        return artifacts.csv_problems(outputs["results"], "model suite") + artifacts.csv_problems(
            outputs["comparison"], "model suite comparison"
        )


class TrainXgboostStage(_TrainStage):
    name = "train_xgboost"
    summary = "XGBoost baseline versus expanded features"
    toggle = "train_xgboost"

    def inputs(self, ctx: Context) -> dict[str, Path]:
        layout = ctx.layout
        return {
            "baseline_features": layout.baseline_features,
            "expanded_features": layout.expanded_features,
            "split_manifest": layout.split_manifest,
        }

    def outputs(self, ctx: Context) -> dict[str, Path]:
        return {"ablation": ctx.layout.run_dir / "xgboost_expanded_ablation" / "ablation_threshold_policy_results.csv"}

    def parameters(self, ctx: Context) -> dict[str, Any]:
        return {
            "device": ctx.get("device"),
            "n_estimators": ctx.get("xgboost_ablation.n_estimators", 1000),
            "early_stopping_rounds": ctx.get("xgboost_ablation.early_stopping_rounds", 50),
            "feature_selection": ctx.get("feature_selection", {}),
        }

    def execute(self, ctx: Context) -> str:
        layout = ctx.layout
        ctx.run(
            "xgboost_ablation",
            ctx.cmd(
                "tools/run_xgboost_ablation.py",
                "--baseline-data-path", layout.baseline_features,
                "--expanded-data-path", layout.expanded_features,
                "--split-manifest", layout.split_manifest,
                "--output-dir", layout.run_dir / "xgboost_expanded_ablation",
                "--device", ctx.get("device"),
                "--n-estimators", ctx.get("xgboost_ablation.n_estimators", 1000),
                "--early-stopping-rounds", ctx.get("xgboost_ablation.early_stopping_rounds", 50),
                *_selection_args(ctx),
            ),
        )
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        return artifacts.csv_problems(self.outputs(ctx)["ablation"], "xgboost ablation")


class TrainBenchmarkStage(_TrainStage):
    name = "train_benchmark"
    summary = "Corrected benchmark: static-only, MAFNet-T+S, MAFNet-Full over seeds, plus LightGBM"
    toggle = "train_benchmark"

    def inputs(self, ctx: Context) -> dict[str, Path]:
        layout = ctx.layout
        return {
            "events": layout.events,
            "cohort": layout.cohort,
            "expanded_features": layout.expanded_features,
            "split_manifest": layout.split_manifest,
        }

    def outputs(self, ctx: Context) -> dict[str, Path]:
        out = ctx.layout.run_dir / "corrected_benchmark"
        return {
            "selection": out / "selection.json",
            "report_json": out / "benchmark_report.json",
            "report_csv": out / "benchmark_report.csv",
            "report_md": out / "benchmark_report.md",
        }

    def parameters(self, ctx: Context) -> dict[str, Any]:
        return {
            "seeds": ctx.get("seeds"),
            "min_seeds": ctx.get("min_seeds"),
            "n_boot": ctx.get("n_boot", 1000),
            "bootstrap_seed": ctx.get("bootstrap_seed", 42),
            "device": ctx.get("device"),
            "mafnet": ctx.get("mafnet", {}),
        }

    def execute(self, ctx: Context) -> str:
        layout = ctx.layout
        config_path = artifacts.write_mafnet_config(layout.run_dir / "configs" / "mafnet.yaml", ctx.get("mafnet", {}))
        ctx.run(
            "corrected_benchmark",
            ctx.cmd(
                "src/experiments/run_corrected_benchmark.py",
                "--events-path", layout.events,
                "--cohort-path", layout.cohort,
                "--features-path", layout.expanded_features,
                "--split-manifest", layout.split_manifest,
                "--config", config_path,
                "--output-dir", layout.run_dir / "corrected_benchmark",
                "--device", ctx.get("device"),
                "--seeds", ",".join(str(s) for s in ctx.get("seeds")),
                "--min-seeds", ctx.get("min_seeds"),
                "--n-boot", ctx.get("n_boot", 1000),
                "--bootstrap-seed", ctx.get("bootstrap_seed", 42),
            ),
        )
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        outputs = self.outputs(ctx)
        problems = []
        for key in ("selection", "report_csv", "report_md"):
            if not outputs[key].is_file():
                problems.append(f"corrected benchmark: {outputs[key].name} was not written")
        if not outputs["report_json"].is_file():
            return problems + ["corrected benchmark: benchmark_report.json was not written"]
        metadata = artifacts.read_json_file(outputs["report_json"])
        if [int(s) for s in metadata.get("seeds", [])] != [int(s) for s in ctx.get("seeds")]:
            problems.append("corrected benchmark: report seeds differ from the profile")
        if int(metadata.get("min_seeds", -1)) != int(ctx.get("min_seeds")):
            problems.append("corrected benchmark: report min_seeds differs from the profile")
        try:
            current = artifacts.manifest_content_sha(ctx.layout.split_manifest)
        except Exception as exc:
            problems.append(f"corrected benchmark: manifest does not load: {exc}")
        else:
            if metadata.get("manifest_sha256") != current:
                problems.append("corrected benchmark: report was written against a different split manifest")
        return problems


class EvaluateStage(Stage):
    name = "evaluate"
    summary = "Collect per-model results into one table, check manifest hashes"
    depends_on = ("train_suite", "train_xgboost", "train_benchmark")
    toggle = "evaluate"

    def outputs(self, ctx: Context) -> dict[str, Path]:
        run_dir = ctx.layout.run_dir
        return {"combined": run_dir / artifacts.COMBINED_NAME, "index": run_dir / artifacts.INDEX_NAME}

    def inputs(self, ctx: Context) -> dict[str, Path]:
        return {"split_manifest": ctx.layout.split_manifest}

    def execute(self, ctx: Context) -> str:
        problems = artifacts.benchmark_manifest_problems(ctx.layout.run_dir, ctx.layout.split_manifest)
        if problems:
            raise StageError("; ".join(problems))
        artifacts.collect_results(ctx.layout.run_dir, ctx.layout.run_dir.name)
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        problems = [
            f"{key} was not written: {path.name}" for key, path in self.outputs(ctx).items() if not path.is_file()
        ]
        if not problems:
            problems += artifacts.benchmark_manifest_problems(ctx.layout.run_dir, ctx.layout.split_manifest)
        return problems


class ReportStage(Stage):
    name = "report"
    summary = "Final summary and run manifest"
    depends_on = ("evaluate", "train_suite")
    toggle = "report"

    def _summary_requested(self, ctx: Context) -> bool:
        return bool(ctx.get("report.final_summary", True)) and bool(ctx.get("stages.train_suite", True))

    def outputs(self, ctx: Context) -> dict[str, Path]:
        run_dir = ctx.layout.run_dir
        out = {"manifest": run_dir / "overnight_manifest.json"}
        if self._summary_requested(ctx):
            out["summary"] = run_dir / "final_summary.md"
        return out

    def parameters(self, ctx: Context) -> dict[str, Any]:
        return {"final_summary": self._summary_requested(ctx)}

    def execute(self, ctx: Context) -> str:
        layout = ctx.layout
        if self._summary_requested(ctx):
            suite_dir = layout.run_dir / "model_suite"
            if not (suite_dir / "model_suite_results.csv").exists():
                raise StageError("the final summary reads the model suite output, which is missing")
            ctx.run(
                "final_summary",
                ctx.cmd(
                    "src/experiments/generate_final_summary.py",
                    "--model-suite-dir", suite_dir,
                    "--output-path", layout.run_dir / "final_summary.md",
                ),
            )
        combined = layout.run_dir / artifacts.COMBINED_NAME
        stage_status = {}
        for stage in STAGES:
            record = read_record(layout.run_dir, stage.name)
            if record is not None:
                stage_status[stage.name] = {"status": record.get("status"), "outcome": record.get("outcome")}
        write_json(
            layout.run_dir / "overnight_manifest.json",
            {
                "run_name": layout.run_dir.name,
                "run_dir": str(layout.run_dir),
                "profile": ctx.profile.name,
                "profile_sha256": ctx.profile.sha256,
                "generated_at": utc_now(),
                "combined_results_csv": str(combined),
                "result_csv_index": str(layout.run_dir / artifacts.INDEX_NAME),
                "n_combined_rows": artifacts.csv_row_count(combined) if combined.exists() else 0,
                "stages": stage_status,
            },
        )
        return "built"

    def validate(self, ctx: Context) -> list[str]:
        return [f"{key} was not written: {path.name}" for key, path in self.outputs(ctx).items() if not path.is_file()]


STAGES: tuple[Stage, ...] = (
    CohortStage(),
    FeaturesStage(),
    EventsStage(),
    StoretimeStage(),
    SplitManifestStage(),
    ValidateInputsStage(),
    TrainSuiteStage(),
    TrainXgboostStage(),
    TrainBenchmarkStage(),
    EvaluateStage(),
    ReportStage(),
)
GROUPS: dict[str, tuple[str, ...]] = {}
for _stage in STAGES:
    if _stage.group:
        GROUPS[_stage.group] = GROUPS.get(_stage.group, ()) + (_stage.name,)
