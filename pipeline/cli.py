"""Command line for the orchestrator.

Run from the checkout root (the directory that holds this `pipeline` package):

    python -m pipeline list-stages --profile demo
    python -m pipeline run --profile demo --run-dir results/demo_run
    python -m pipeline run --profile full --run-dir results/overnight_gpu_001 --from-stage train_suite
    python -m pipeline run --profile full --only train_benchmark --set skip_existing_artifacts=false
    python -m pipeline run --profile demo --dry-run

Options:
    --profile      demo, full, or a YAML path (configs/pipeline/*.yaml)
    --set KEY=VAL  dotted profile override; repeatable (values are parsed as YAML)
    --run-dir DIR  run directory. An existing one is resumed. Default: results/<profile>_<timestamp>
    --from-stage S run S and every later stage in the plan
    --only A,B     run only these stages; `train` means train_suite, train_xgboost, train_benchmark
    --dry-run      print each stage's decision (run, skip, adopt) without running anything

Exit status: 0 completed (or dry run), 1 stopped by a stage or a guard, 2 bad profile or arguments,
130 interrupted.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .engine import Orchestrator, select_stages
from .profiles import PROFILE_NAMES, ROOT, Profile, ProfileError, load_profile, resolve_layout
from .runner import ProcessRunner, build_env
from .stages import STAGES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pipeline", description="Corrected ICU benchmark orchestrator.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the stages in order, skipping completed and validated ones.")
    _add_profile_args(run)
    run.add_argument("--run-dir", help="Run directory. An existing one is resumed.")
    run.add_argument("--from-stage", metavar="STAGE", help="Start at this stage.")
    run.add_argument("--only", metavar="STAGES", help="Comma-separated stage names; `train` selects the three train stages.")
    run.add_argument("--dry-run", action="store_true", help="Print each decision. Runs nothing, writes nothing.")

    listing = sub.add_parser("list-stages", help="Print the ordered stage plan. Runs nothing.")
    _add_profile_args(listing)
    return parser


def _add_profile_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", required=True, help=f"{', '.join(PROFILE_NAMES)}, or a profile YAML path")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Dotted profile override (repeatable)")


def default_run_dir(profile: Profile) -> Path:
    return ROOT / "results" / f"{profile.name}_{datetime.now():%Y%m%d_%H%M%S}"


def list_stages(profile: Profile, out=print) -> int:
    out(f"# profile={profile.name} source={profile.source} sha256={profile.sha256[:12]}")
    for index, stage in enumerate(STAGES, start=1):
        state = "enabled" if stage.enabled(profile) else "disabled"
        depends = ",".join(stage.depends_on) or "-"
        out(f"{index:02d}\t{stage.name}\t{state}\t{stage.group or '-'}\tdepends={depends}")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_args)
    try:
        profile = load_profile(args.profile, args.set)
    except ProfileError as exc:
        print(f"profile error: {exc}", file=sys.stderr)
        return 2

    if args.command == "list-stages":
        return list_stages(profile)

    try:
        select_stages(STAGES, from_stage=args.from_stage, only=args.only)
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir) if args.run_dir else default_run_dir(profile)
    layout = resolve_layout(profile, run_dir)
    runner = ProcessRunner(layout.run_dir, build_env(layout))
    orchestrator = Orchestrator(profile, layout, runner, python=sys.executable)
    return orchestrator.run(
        from_stage=args.from_stage,
        only=args.only,
        dry_run=args.dry_run,
        invocation=["python -m pipeline", *raw_args],
    )


__all__ = ["main", "build_parser", "list_stages"]
