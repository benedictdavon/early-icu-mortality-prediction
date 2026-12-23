"""External evaluation of the frozen MIMIC XGBoost bundles on eICU-CRD v2.0.

Protocol: docs/external_validation_protocol.md and configs/external/eicu_external_v2.yaml (both hash-pinned below).

    check            protocol/config/spec hashes and frozen-bundle checks (no eICU data read)
    rehearse         outcome-free demo plumbing check through the score path, then a fresh-process reload check
    verify-release   release integrity/identity and demo-to-full separation audit only (reads no outcome)
    score            the external evaluation: runs every gate again, then scores once

Future full-release run (one command; it refuses to read outcomes unless every gate passes):

    python tools/eicu_external_v2.py score --full-dir <path to eicu-crd/2.0> --demo-dir data/eicu-crd-demo-2.0.1

Row-level outputs go under results/eicu_external_v2/ (gitignored); the runner refuses other locations.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from external import eicu_external as ee  # noqa: E402
from external import shared_inputs as si  # noqa: E402

CONFIG = ROOT / "configs/external/eicu_external_v2.yaml"
PROTOCOL = ROOT / "docs/external_validation_protocol.md"
CONFIG_SHA256 = "91e783896685f7676e181fc8aadb5180010c1a9250f377b7acdea8877793e1c9"
# Re-pinned 2026-12-23 after a link-only edit. Hash at freezing: ef3db627…, in commit 89b50b6.
PROTOCOL_SHA256 = "cc8f5b515ad102adab433130d85e56f1dafeb42572876d04981647a8d38b275a"
OUT = ROOT / "results/eicu_external_v2"
MIMIC_COVERAGE = ROOT / "docs/eicu_feasibility/spec_v1/validation.json"   # local, aggregate-only


def load():
    found = {"config": si.sha256(CONFIG), "protocol": si.sha256(PROTOCOL)}
    if found != {"config": CONFIG_SHA256, "protocol": PROTOCOL_SHA256}:
        raise SystemExit(f"protocol files changed after freezing: {found}")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    spec = si.load_spec(ROOT / cfg["spec"]["path"])
    if spec["_sha256"] != cfg["spec"]["sha256"]:
        raise SystemExit("shared-input spec hash differs from the protocol")
    return cfg, spec, {"config_sha256": CONFIG_SHA256, "protocol_sha256": PROTOCOL_SHA256, "spec_sha256": spec["_sha256"]}


def ignored(path: Path) -> bool:
    probe = path / "row_level" / "probe.parquet"
    r = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", str(probe)], capture_output=True)
    return r.returncode == 0


def jdump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def mimic_coverage():
    if not MIMIC_COVERAGE.exists():
        return None
    cov = json.loads(MIMIC_COVERAGE.read_text(encoding="utf-8"))["mimic_training"]["coverage"]
    return {k: v.get("pct") for k, v in cov.items()}


def check(args):
    cfg, spec, hashes = load()
    out = {"hashes": hashes, "bundles": {}}
    for p in ee.PROFILES:
        _, meta = ee.load_bundle(cfg["bundles"][p], p, spec, ROOT)
        out["bundles"][p] = {"checks": meta["_checks"], "n_tabular_columns": len(meta["tabular_columns"]),
                             "n_temporal_channels": len(meta["temporal_channels"]), "seeds": meta["seeds"]}
    print(json.dumps(out, indent=1))


def rehearse(args):
    cfg, spec, hashes = load()
    out = args.out_dir
    if not ignored(out):
        raise SystemExit(f"{out} is not gitignored; row-level outputs must stay local")
    rep = ee.rehearse(cfg, spec, args.demo_dir, out, root=ROOT, chunksize=args.chunksize)
    rep["hashes"] = hashes
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "rehearse-reload", "--demo-dir", str(args.demo_dir),
                        "--out-dir", str(out), "--chunksize", str(args.chunksize)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr[-2000:])
    rep["fresh_process_reload"] = json.loads(r.stdout.strip().splitlines()[-1])
    jdump(rep, out / "rehearsal.json")
    print(json.dumps(rep, indent=1, default=str))


def rehearse_reload(args):
    cfg, spec, _ = load()
    print(json.dumps(ee.rehearse_reload(cfg, spec, args.demo_dir, args.out_dir, root=ROOT, chunksize=args.chunksize)))


def verify_release(args):
    cfg, spec, hashes = load()
    out = {"hashes": hashes, "release": ee.release_checks(args.full_dir, cfg)}
    if out["release"]["passed"]:
        rep, _, _ = ee.separation_audit(ee.read_patient(args.demo_dir), ee.read_patient(args.full_dir), cfg)
        out["separation"] = {k: (ee.pub(v) if isinstance(v, int) and not isinstance(v, bool) else v) for k, v in rep.items()}
    jdump(out, args.out_dir / "verify_release.json")
    print(json.dumps(out, indent=1, default=str))
    if not (out["release"]["passed"] and out.get("separation", {}).get("passed")):
        raise SystemExit("release or separation not established; full-release performance stays unscored")


def score(args):
    cfg, spec, hashes = load()
    if not ignored(args.out_dir):
        raise SystemExit(f"{args.out_dir} is not gitignored; row-level outputs must stay local")
    try:
        agg = ee.score(cfg, spec, args.full_dir, args.demo_dir, args.out_dir, root=ROOT, chunksize=args.chunksize,
                       overwrite=args.overwrite, mimic_coverage=mimic_coverage(), hashes=hashes)
    except ee.GateError as e:
        raise SystemExit(f"NOT SCORED: {e}. See {args.out_dir / 'gate.json'}")
    a = agg["analyses"]["primary"]
    print(json.dumps({"primary": a.get("metrics"), "paired": a.get("paired_primary_minus_tier1")}, indent=1, default=str))
    print(f"aggregate report: {args.out_dir / 'results.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    for name, default in (("rehearse", OUT / "rehearsal"), ("rehearse-reload", OUT / "rehearsal")):
        r = sub.add_parser(name)
        r.add_argument("--demo-dir", type=Path, default=ROOT / "data/eicu-crd-demo-2.0.1")
        r.add_argument("--out-dir", type=Path, default=default)
        r.add_argument("--chunksize", type=int, default=20_000)
    for name, default in (("verify-release", OUT / "verify_release"), ("score", OUT / "score")):
        s = sub.add_parser(name)
        s.add_argument("--full-dir", type=Path, required=True)
        s.add_argument("--demo-dir", type=Path, default=ROOT / "data/eicu-crd-demo-2.0.1")
        s.add_argument("--out-dir", type=Path, default=default)
        s.add_argument("--chunksize", type=int, default=2_000_000)
        if name == "score":
            s.add_argument("--overwrite", action="store_true", help="replace an existing scored output (a second look)")
    args = ap.parse_args()
    {"check": check, "rehearse": rehearse, "rehearse-reload": rehearse_reload, "verify-release": verify_release,
     "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
