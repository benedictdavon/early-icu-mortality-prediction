# External validation status

**Runner ready, not scored.**

As of 2026-11-29, **no external performance estimate was produced.** An authorized
full eICU-CRD v2.0 release is not present on this machine, so the demo-to-full
patient separation could not be checked. Everything needed for the scored run is
frozen, tested and rehearsed. Running it takes one command, given below.

## What exists

| Item | Path | In the public repository |
|---|---|---|
| Protocol (human-readable, hash-frozen) | [`docs/external_validation_protocol.md`](../external_validation_protocol.md) | yes |
| Protocol (machine-readable: release checks, separation rules, cohort, bundle hashes, metrics, disclosure) | [`configs/external/eicu_external_v2.yaml`](../../configs/external/eicu_external_v2.yaml) | yes |
| Library: gates, chunked readers, frozen-bundle inference, metrics, disclosure | [`src/external/eicu_external.py`](../../src/external/eicu_external.py) | yes |
| Runner CLI | [`tools/eicu_external_v2.py`](../../tools/eicu_external_v2.py) | yes |
| Synthetic tests (18) | [`tests/test_eicu_external_v2.py`](../../tests/test_eicu_external_v2.py) | yes |
| Frozen bundles (contain MIMIC patient lists) | `results/mimic_benchmark_v2/bundles/` | no, gitignored |
| Rehearsal output, including row-level demo predictions | `results/eicu_external_v2/rehearsal/` | no, gitignored |

## Blocker

The scored run needs two things:

1. **An authorized eICU-CRD v2.0 copy on this machine.** It must be the files from
   PhysioNet's credentialed `eicu-crd/2.0` release, including its `SHA256SUMS.txt`.
2. **A passing separation audit on that copy.** The audit runs automatically inside
   `score`. Until it passes, no full-release outcome is read.

**Where I looked:**
- `configs/paths.yaml` does not exist; only `paths.example.yaml`, with placeholders, does.
- `data/` holds MIMIC-IV extracts and `eicu-crd-demo-2.0.1` only.
- The project tree has no other eICU `patient` table and no eICU environment
  variable. The search was limited to these documented locations.

**Command to run once the release is in place:**

```bash
python tools/eicu_external_v2.py score --full-dir <path to the eicu-crd 2.0 files> --demo-dir data/eicu-crd-demo-2.0.1
```

`score` also needs the two frozen bundles under `results/mimic_benchmark_v2/bundles/`.
They hold MIMIC patient lists, so they are not published. A credentialed user can
rebuild them with `tools/mimic_benchmark_v2.py refit` (see the
[shared-input benchmark](shared_input_benchmark.md#reproduce)), but `check` accepts them
only if every inference file matches the hashes pinned in the protocol config. A
rebuild on another platform or library version may not match byte for byte.
The MIMIC coverage column comes from the local
`docs/eicu_feasibility/spec_v1/validation.json`, written by
`tools/eicu_shared_spec.py validate` (see the
[shared-input spec](../methods/shared_input_spec.md#reproduce)). Without it, that
column is left empty.

What `score` does, in order:

1. **Freeze checks.** It re-checks the protocol, config, spec and bundle hashes.
2. **Release checks.** It verifies every required table against the release's
   `SHA256SUMS.txt` and checks the published v2.0 facts.
3. **Separation audit.** It runs the demo-to-full audit and removes every stay of
   every demo patient.
4. **Outcomes.** Only after all three gates pass does it read outcomes.
5. **Scoring.** It scores both bundles once and writes
   `results/eicu_external_v2/score/{gate.json, aggregate.json, results.md, reliability.png}`
   plus a gitignored `row_level/` folder.

`score` refuses a second run unless `--overwrite` is passed. To check the gates on
their own first, without reading any outcome, swap `score` for `verify-release`.

## Checks run in this phase

**Frozen inputs (`check`).** Both bundles' 8 inference files match their pinned
SHA-256 values, and both bundles carry the spec v2 hash.

| Bundle | Tabular columns | Channels | Seeds | Lactate or other excluded inputs |
|---|---|---|---|---|
| `xgboost_primary` | 264, in spec order | 43, in spec order | 1–3 | absent |
| `xgboost_tier1_sensitivity` | 126, in spec order | 20, in spec order | 1–3 | absent |

**Demo identity.** All 32 table files of the eICU-CRD Demo v2.0.1 match its own
`SHA256SUMS.txt`, whose hash is `eadde92e…` and is pinned in the protocol. The
optional SQLite file listed there was never downloaded.

**Release identity facts used as stop conditions.** They come from PhysioNet's
eICU-CRD 2.0 page, read on 2026-11-29:
- "208 hospitals" (exact);
- "over 200 thousand patient unit encounters";
- "over 139 thousand unique patients";
- admissions "between 2014 and 2015".

The page publishes no exact counts and no checksum file. The demo page says the demo
was "derived from" v2.0 and that "hospital and unit identifiers have also been
removed". So the audit compares 16 non-site identity fields and only reports
`hospitalid` and `wardid` agreement.

**Fail-closed demonstration.** I ran `score` with the demo passed as the "full
release". It stopped at the release gate: the hospital, stay and patient checks
failed, while integrity and the year range passed. It never ran the separation
audit, read no outcome and wrote only `gate.json`.

**Demo rehearsal (`rehearse`): a plumbing check, not a performance estimate.** It
ran on about 1,500 outcome-free demo stays: unambiguous first stays with records, in
the unit at minute 360, and the adult rule. No outcome or discharge-location column
was loaded.

| Check | Result |
|---|---|
| Chunked full-release reader against the whole-table in-memory build (records, cohort, event table) | identical (chunk size 20,000) |
| Value columns read as text in the chunked reader | yes, so dedup and RASS pairing match |
| Both bundles: real prediction path, including the saved MIMIC Platt calibrators | ran |
| Row alignment (stay order kept through features and predictions) | checked |
| Probabilities finite and in [0, 1] | yes, both bundles |
| Input audit: names, order and shapes 264 / 24 × 43 and 126 / 24 × 20, lactate absent, mask equals non-missing, tabular and temporal inputs see the same observations | passed |
| S1 coincident-entry rule and the stepdown cohort | both run |
| Fresh-process reload: rebuild from raw files, reload bundles, compare with saved probabilities | identical (max abs diff 0.0; tolerance 1e-9) |
| Cohort built from string-typed patient table against a plain type-inferred read | identical stay list |

**Synthetic tests.** `tests/test_eicu_external_v2.py` drives the `score` entry point
on a generated release, demo and bundle. It checks:
- a full pass, in which every stay of each demo patient is excluded, including one
  absent from the demo;
- unknown outcomes excluded and never scored;
- refusal on an identity mismatch with matching IDs, with no outcome column ever
  requested;
- refusal on a tampered bundle hash, a failed release-identity check, a missing demo
  stay or a remapped patient;
- that outcome columns are rejected by the audit;
- a checksum mismatch;
- numeric identity fields compared by value in both directions (`170` = `170.00`),
  while text fields and real differences still fail;
- nested separation counts that pass through disclosure control;
- the stepdown flow, which is published only as its denominator and only when that
  analysis is publishable;
- that the chunked reader equals the in-memory build at a chunk size of 7;
- one-class subsets reported as not estimable;
- reliability bins that each hold at least 10 deaths and 10 survivors;
- a cohort flow from which no step of 1–9 stays can be recovered by subtraction;
- the publication rule for restricted cohorts;
- the rehearsal's fresh reload;
- refusal of a single-look rerun.

## Interpreting the future result

- **Primary result:** AP of `xgboost_primary` on the A8 cohort. Each cohort's
  prevalence is reported next to AP, because AP scales with prevalence.
- **Lab gain:** primary minus Tier 1 on the same patients, with paired
  patient-bootstrap intervals.
- **Calibration:** reported as observed, with no recalibration.
  - In the MIMIC development check the bundles already under-predicted slightly:
    mean predicted 0.170 against 0.182 observed, intercept +0.19 for primary and
    +0.24 for Tier 1.
  - eICU's different prevalence and charting practices may shift this further in
    either direction.
  - Recalibrating would be a separate study.
- **Missingness:** eICU coverage is reported beside MIMIC training coverage. On the
  demo, GCS and RASS were charted far less often than in MIMIC: GCS 40% vs 88–89%,
  RASS 14% vs 68%, per the [shared-input spec](../methods/shared_input_spec.md). A lower external AP may reflect
  those sparser inputs as well as genuine transport loss.

## Reproduce this phase

```bash
PY=python                                      # the environment from the README setup
$PY tools/eicu_external_v2.py check
$PY tools/eicu_external_v2.py rehearse          # writes results/eicu_external_v2/rehearsal/ (gitignored)
$PY tools/eicu_external_v2.py score --full-dir data/eicu-crd-demo-2.0.1 --out-dir results/eicu_external_v2/gate_demo_as_full   # expected refusal
$PY -m pytest -q tests                         # synthetic only
```

The eICU demo is open access. Download it, with its `SHA256SUMS.txt`, from
[PhysioNet](https://physionet.org/content/eicu-crd-demo/2.0.1/) into
`data/eicu-crd-demo-2.0.1/` (gitignored).

Measured runtimes: `check` took 3 s and `rehearse` 22 s, including the fresh-process reload. The full
suite passed 513 tests in about 2 minutes.

**Untested at full scale.**
- Memory use and runtime on the full release are unknown. The readers make one
  chunked pass per table and keep only rows from minutes 0–360 for candidate stays.
  `--chunksize` (default 2,000,000 rows) sets memory use.
- Keep the release's files as PhysioNet ships them (`.csv.gz`). A decompressed
  `.csv` copy fails the checksum gate, because `SHA256SUMS.txt` lists the compressed
  files.

## Hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `docs/external_validation_protocol.md` (LF), as frozen | `ef3db62742532cb2147340a6b6433b6017a2917364ce670e7637e857d295d13b` |
| `configs/external/eicu_external_v2.yaml` (LF) | `91e783896685f7676e181fc8aadb5180010c1a9250f377b7acdea8877793e1c9` |
| `configs/external/eicu_shared_inputs_v2.yaml` (LF) | `37e687a91a4dbbc53a610a53a73e426205b33cfe9b4d838d5584cb882a8c26b3` |
| `src/external/eicu_external.py` (LF) | `be069e906c4a6932deb6416a102cd64574953bb60a352adf694da859d964d20a` |
| `tools/eicu_external_v2.py` (LF) | `87b258c3ebfbe65c9409e42ea0b070a7d26078e8cc18981b76f8b25a7c8783a1` |
| `tests/test_eicu_external_v2.py` (LF) | `54739e5af7822bdb5152875eb99c2ab908d3c660bfcab6e6a4f57dde89c708c8` |
| Demo `SHA256SUMS.txt` (raw) | `eadde92e7e73248ce1c70e99fa8499c61c7239d6e7b32d1b4cf4746814870e21` |
| Bundle inference files (raw) | listed per file in the protocol config |

The earlier MIMIC benchmark and v1 files are unchanged: `benchmark_v2.py`
`939a0db4…`, `mimic_benchmark_v2.py` `3c1518c9…`, `shared_inputs.py` `5d3c11bc…`
and the v1 spec `6841dc36…`.

Source revision: this phase ran on `fe260b5` plus the files above, which were then
uncommitted. They were committed unchanged, with these hashes, in `89b50b6`.

**Later link and path edits.** The documents were renamed in December 2026. `eicu_external.py`,
`tools/eicu_external_v2.py`, `benchmark_v2.py` and `tools/mimic_benchmark_v2.py` now point to
the new names, so their hashes differ from the ones recorded here. Only document
paths in comments, messages, the protocol location and its pinned hash changed.
In the protocol itself, only the link to the benchmark report changed. Its hash is now
`cc8f5b515ad102adab433130d85e56f1dafeb42572876d04981647a8d38b275a`.
The configs and bundles are byte-identical.

Rebuilding the bundles would change their hashes and require a new protocol
version.
