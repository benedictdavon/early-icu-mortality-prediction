"""Shared types: the run context, the stage base class and the two stop signals."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from .profiles import ROOT, Layout, Profile


class StageError(RuntimeError):
    """A stage's command or output check failed. The stage record keeps the reason."""


class PipelineStop(RuntimeError):
    """The run must stop. The message says what happened and what to do next."""


class CommandRunner(Protocol):
    def run(self, label: str, argv: Sequence[str], *, cwd: Path) -> int: ...

    def log_path(self, label: str) -> Path: ...


@dataclass
class Context:
    profile: Profile
    layout: Layout
    runner: CommandRunner
    python: str
    commands: list[dict] = field(default_factory=list)

    def get(self, dotted: str, default: Any = None) -> Any:
        return self.profile.get(dotted, default)

    def cmd(self, script: str, *args: Any) -> list[str]:
        """Command line for an existing script, run with the orchestrator's interpreter."""
        return [self.python, script, *[str(arg) for arg in args]]

    def run(self, label: str, argv: Sequence[str]) -> None:
        argv = [str(arg) for arg in argv]
        returncode = self.runner.run(label, argv, cwd=ROOT)
        self.commands.append({"label": label, "argv": argv, "returncode": returncode})
        if returncode != 0:
            raise StageError(f"{label} exited with status {returncode}; see {self.runner.log_path(label)}")


class Stage:
    """One fixed, named stage. Subclasses declare inputs and outputs and call an existing entry point."""

    name: str = ""
    summary: str = ""
    depends_on: tuple[str, ...] = ()
    group: str | None = None
    toggle: str | None = None

    def enabled(self, ctx: Any) -> bool:
        """`ctx` is a Context or a Profile; both answer .get()."""
        if self.toggle is None:
            return True
        return bool(ctx.get(f"stages.{self.toggle}", True))

    def inputs(self, ctx: Context) -> dict[str, Path]:
        return {}

    def outputs(self, ctx: Context) -> dict[str, Path]:
        return {}

    def parameters(self, ctx: Context) -> dict[str, Any]:
        return {}

    def execute(self, ctx: Context) -> str:
        """Run the entry point(s). Return "built" when outputs were (re)written, "reused" otherwise."""
        raise NotImplementedError

    def validate(self, ctx: Context) -> list[str]:
        """Return failure messages for the outputs. An empty list means the outputs are usable."""
        return []
