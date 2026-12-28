"""Stage selection, resume decisions, stage records and the run state file.

Resume rules, applied to each selected stage in order:
  * disabled in the profile            -> not run, no record
  * an upstream stage was rebuilt      -> run (downstream outputs must follow their inputs)
  * skip_existing_artifacts is false   -> run
  * the last record is not "completed" -> run (interrupted, failed or corrupt)
  * an output is missing or fails its validation -> run; a stale output is rebuilt, never reused
  * no record, but the outputs exist and validate -> adopt: write a record, run nothing
  * record present, parameters or output hashes changed -> run
  * otherwise                          -> skip
A run stops (PipelineStop) when the split manifest hash recorded in the run dir no longer
matches the manifest on disk, when a stage's rebuilt output still fails validation, or when a
stage input is missing. Stop messages say what to do.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Sequence

from . import artifacts
from .base import CommandRunner, Context, PipelineStop, Stage, StageError
from .profiles import Layout, Profile
from .records import RUN_STATE_NAME, file_entry, read_json, read_record, sha256_file, utc_now, write_json, write_record
from .stages import GROUPS, STAGES

CUDA_CHECK = (
    "import torch\n"
    "if not torch.cuda.is_available():\n"
    "    raise SystemExit('CUDA is required but torch.cuda.is_available() is False')\n"
    "print('CUDA available:', torch.cuda.get_device_name(0))\n"
)


def select_stages(
    stages: Sequence[Stage] = STAGES,
    *,
    from_stage: str | None = None,
    only: str | None = None,
) -> list[Stage]:
    """Apply --from-stage (suffix of the plan) and --only (names; a group such as `train` expands)."""
    names = [stage.name for stage in stages]
    wanted: set[str] | None = None
    if only:
        wanted = set()
        for token in (part.strip() for part in only.split(",")):
            if not token:
                continue
            if token in names:
                wanted.add(token)
            elif token in GROUPS:
                wanted.update(GROUPS[token])
            else:
                raise ValueError(
                    f"unknown stage {token!r} in --only; stages are {', '.join(names)}; "
                    f"groups are {', '.join(sorted(GROUPS))}"
                )
    start = 0
    if from_stage:
        if from_stage not in names:
            raise ValueError(f"unknown stage {from_stage!r} in --from-stage; stages are {', '.join(names)}")
        start = names.index(from_stage)
    return [stage for index, stage in enumerate(stages) if index >= start and (wanted is None or stage.name in wanted)]


def _normalise(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


class Orchestrator:
    def __init__(
        self,
        profile: Profile,
        layout: Layout,
        runner: CommandRunner,
        *,
        python: str | None = None,
        stages: Sequence[Stage] = STAGES,
        echo: Callable[[str], None] | None = None,
    ):
        self.profile = profile
        self.layout = layout
        self.runner = runner
        self.python = python or sys.executable
        self.stages = tuple(stages)
        self.echo = echo or (lambda text: print(text, flush=True))
        self._state: dict | None = None
        self._state_path: Path | None = None

    # ---- public -----------------------------------------------------------------

    def run(
        self,
        *,
        from_stage: str | None = None,
        only: str | None = None,
        dry_run: bool = False,
        invocation: Sequence[str] = (),
    ) -> int:
        selected = select_stages(self.stages, from_stage=from_stage, only=only)
        ctx = Context(self.profile, self.layout, self.runner, self.python)
        entry = None
        if not dry_run:
            self.layout.run_dir.mkdir(parents=True, exist_ok=True)
            entry = self._begin(invocation, from_stage, only)
        try:
            self._run_selected(ctx, selected, dry_run=dry_run)
        except PipelineStop as exc:
            self.echo(f"STOP  {exc}")
            self._finish(entry, "stopped", str(exc))
            return 1
        except KeyboardInterrupt:
            self.echo("INTERRUPTED. Finished stages keep their records; rerun the same command to resume.")
            self._finish(entry, "interrupted", "keyboard interrupt")
            return 130
        if dry_run:
            self.echo("DRY RUN finished. Nothing was executed and no record was written.")
            return 0
        self._finish(entry, "completed", "")
        self.echo(f"Pipeline finished. Run dir: {self.layout.run_dir}")
        return 0

    # ---- one pass over the selected stages ----------------------------------------

    def _run_selected(self, ctx: Context, selected: list[Stage], *, dry_run: bool) -> None:
        if dry_run:
            self.echo("DRY RUN: decisions only. No command runs and no record is written.")
        else:
            self._preflight(ctx)
        self._guard_manifest()
        rebuilt: set[str] = set()
        for stage in selected:
            if not stage.enabled(ctx):
                self.echo(f"OFF   {stage.name} (disabled in profile)")
                continue
            decision, reason = self._decide(stage, ctx, rebuilt)
            if dry_run:
                self.echo(f"PLAN  {stage.name:<16} {decision:<5} {reason}")
                if decision == "run":
                    rebuilt.add(stage.name)
                continue
            if decision == "skip":
                self.echo(f"SKIP  {stage.name} ({reason})")
            elif decision == "adopt":
                self._adopt(stage, ctx)
                self.echo(f"ADOPT {stage.name} ({reason})")
            else:
                self.echo(f"RUN   {stage.name} ({reason})")
                outcome = self._execute(stage, ctx)
                self.echo(f"DONE  {stage.name} ({outcome})")
                if outcome == "built":
                    rebuilt.add(stage.name)

    def _preflight(self, ctx: Context) -> None:
        try:
            if ctx.get("require_gpu", False):
                try:
                    ctx.run("check_cuda", [self.python, "-c", CUDA_CHECK])
                except StageError as exc:
                    raise PipelineStop(
                        "require_gpu is true but CUDA is not available to torch; "
                        f"set require_gpu=false for a CPU run. {exc}"
                    ) from exc
            if ctx.get("preflight_tests", False):
                run_dir = self.layout.run_dir
                ctx.run(
                    "pytest_preflight",
                    [
                        self.python, "-m", "pytest",
                        "-W", "ignore::requests.exceptions.RequestsDependencyWarning",
                        "--ignore", "results",
                        "--basetemp", run_dir / "pytest_tmp",
                        "-o", f"cache_dir={run_dir / '.pytest_cache'}",
                    ],
                )
        except StageError as exc:
            raise PipelineStop(f"preflight failed: {exc}") from exc

    def _guard_manifest(self) -> None:
        manifest = self.layout.split_manifest
        if not manifest.exists():
            return  # the split_manifest stage rebuilds it; validate_inputs compares it with the record
        problems = artifacts.run_record_problems(self.layout.run_dir, manifest)
        if problems:
            raise PipelineStop(
                "stopping before any stage: the split manifest changed since this run recorded it "
                f"({'; '.join(problems)}). Resume with the original manifest, or start a new run dir."
            )

    # ---- decisions --------------------------------------------------------------

    def _decide(self, stage: Stage, ctx: Context, rebuilt: set[str]) -> tuple[str, str]:
        forced = sorted(dep for dep in stage.depends_on if dep in rebuilt)
        if forced:
            return "run", f"upstream rebuilt: {', '.join(forced)}"
        if not ctx.get("skip_existing_artifacts", True):
            return "run", "skip_existing_artifacts is false"
        run_dir = self.layout.run_dir
        record = read_record(run_dir, stage.name)
        if record is not None and record.get("status") != "completed":
            return "run", f"previous attempt is {record.get('status')}"
        outputs = stage.outputs(ctx)
        missing = [key for key, path in outputs.items() if not Path(path).exists()]
        if missing:
            return "run", f"outputs missing: {', '.join(missing)}"
        problems = stage.validate(ctx)
        if problems:
            return "run", "stale or invalid output: " + "; ".join(problems)
        if record is None:
            return "adopt", "outputs exist and validate; no prior record"
        if record.get("parameters") != _normalise(stage.parameters(ctx)):
            return "run", "parameters changed since the stage record"
        recorded = record.get("outputs") or {}
        for key, path in outputs.items():
            if (recorded.get(key) or {}).get("sha256") != sha256_file(path):
                return "run", f"output {key} changed since it was recorded"
        return "skip", "completed and validated"

    # ---- execution --------------------------------------------------------------

    def _record(self, stage: Stage, ctx: Context, *, status: str) -> dict:
        inputs = stage.inputs(ctx)
        return {
            "stage": stage.name,
            "status": status,
            "outcome": None,
            "message": "",
            "started_at": utc_now(),
            "ended_at": None,
            "parameters": _normalise(stage.parameters(ctx)),
            "inputs": {key: file_entry(path) for key, path in inputs.items()},
            "outputs": {},
            "commands": [],
        }

    def _finish_record(self, stage: Stage, ctx: Context, record: dict, *, status: str, outcome=None, message="") -> None:
        record.update(
            status=status,
            outcome=outcome,
            message=message,
            ended_at=utc_now(),
            commands=list(ctx.commands),
        )
        if status == "completed":
            record["outputs"] = {key: file_entry(path) for key, path in stage.outputs(ctx).items()}
        write_record(self.layout.run_dir, stage.name, record)

    def _execute(self, stage: Stage, ctx: Context) -> str:
        for key, path in stage.inputs(ctx).items():
            if not Path(path).exists():
                raise PipelineStop(
                    f"{stage.name}: input '{key}' is missing at {path}. Run the stage that writes it first, "
                    "or drop --only/--from-stage so it runs."
                )
        ctx.commands.clear()
        record = self._record(stage, ctx, status="running")
        write_record(self.layout.run_dir, stage.name, record)
        try:
            outcome = stage.execute(ctx)
            problems = stage.validate(ctx)
            if problems:
                raise StageError("output failed validation: " + "; ".join(problems))
        except KeyboardInterrupt:
            self._finish_record(stage, ctx, record, status="interrupted", message="keyboard interrupt")
            raise
        except PipelineStop as exc:
            self._finish_record(stage, ctx, record, status="failed", message=str(exc))
            raise
        except StageError as exc:
            self._finish_record(stage, ctx, record, status="failed", message=str(exc))
            raise PipelineStop(f"{stage.name} failed: {exc}. Record: {self._record_path(stage)}") from exc
        except Exception as exc:  # an unexpected error is still a failed stage with a record
            message = f"{type(exc).__name__}: {exc}"
            self._finish_record(stage, ctx, record, status="failed", message=message)
            raise PipelineStop(f"{stage.name} raised {message}. Record: {self._record_path(stage)}") from exc
        self._finish_record(stage, ctx, record, status="completed", outcome=outcome)
        return outcome

    def _adopt(self, stage: Stage, ctx: Context) -> None:
        ctx.commands.clear()
        record = self._record(stage, ctx, status="running")
        self._finish_record(stage, ctx, record, status="completed", outcome="adopted", message="adopted existing validated outputs")

    def _record_path(self, stage: Stage) -> Path:
        return self.layout.run_dir / "stage_records" / f"{stage.name}.json"

    # ---- run state ----------------------------------------------------------------

    def _begin(self, invocation: Sequence[str], from_stage: str | None, only: str | None) -> dict:
        path = self.layout.run_dir / RUN_STATE_NAME
        state = read_json(path) if path.exists() else {"invocations": []}
        state.update(profile=self.profile.name, profile_sha256=self.profile.sha256, run_dir=str(self.layout.run_dir))
        entry = {
            "started_at": utc_now(),
            "ended_at": None,
            "argv": list(invocation),
            "from_stage": from_stage,
            "only": only,
            "result": "running",
            "message": "",
        }
        state.setdefault("invocations", []).append(entry)
        self._state = state
        self._state_path = path
        write_json(path, state)
        return entry

    def _finish(self, entry: dict | None, result: str, message: str) -> None:
        if entry is None or self._state is None or self._state_path is None:
            return
        entry.update(result=result, message=message, ended_at=utc_now())
        write_json(self._state_path, self._state)


