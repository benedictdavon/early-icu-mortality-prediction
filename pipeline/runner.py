"""Runs one command at a time. Output goes to the console and to logs/<label>.log in the run dir."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .profiles import Layout

PYTHONWARNINGS_FILTER = "ignore:Unable to find acceptable character detection dependency"


def build_env(layout: Layout, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for every stage command: data root for config.py, unbuffered output, run-local temp."""
    env = dict(os.environ if base is None else base)
    env["ICU_DATA_DIR"] = str(layout.data_dir)
    env["PYTHONUNBUFFERED"] = "1"
    warnings = env.get("PYTHONWARNINGS", "")
    if PYTHONWARNINGS_FILTER not in warnings:
        env["PYTHONWARNINGS"] = f"{warnings},{PYTHONWARNINGS_FILTER}" if warnings else PYTHONWARNINGS_FILTER
    tmp = str(layout.run_dir / "tmp")
    env["TMPDIR"] = env["TMP"] = env["TEMP"] = tmp
    return env


class ProcessRunner:
    def __init__(self, run_dir: Path, env: Mapping[str, str], *, echo: Callable[[str], None] | None = None):
        self.run_dir = Path(run_dir)
        self.log_dir = self.run_dir / "logs"
        self.env = dict(env)
        self.echo = echo or (lambda text: print(text, end="", flush=True))

    def log_path(self, label: str) -> Path:
        return self.log_dir / f"{label}.log"

    def run(self, label: str, argv: Sequence[str], *, cwd: Path) -> int:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        Path(self.env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        header = "$ " + " ".join(argv) + "\n"
        with self.log_path(label).open("w", encoding="utf-8") as log:
            log.write(header)
            self.echo(header)
            process = subprocess.Popen(
                list(argv),
                cwd=str(cwd),
                env=self.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    self.echo(line)
                return process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
