# CLAUDE.md

All repository rules live in `AGENTS.md`, imported below. The most important
ones:

- **The repo is public and the data is MIMIC-IV (PhysioNet DUA).** Never commit,
  push, print into docs, or send to an external service any row-level or
  patient-level data: identifiers, per-patient timestamps or values, extracted
  or preprocessed CSVs, row-level predictions, or model checkpoints.
- **Clear notebook outputs before committing.**
  `git grep -l '"output_type"' -- '*.ipynb'` must print nothing.
- **Never use `--no-verify`.** The pre-push hook in `tools/git-hooks/pre-push`
  is the last guard.
- `main` was rewritten on 2026-11-28 to purge leaked notebook outputs. Do not
  push branches built on the old history (old tip `a6a0479`). Rebase them first
  as described in `AGENTS.md`.

@AGENTS.md
