# Agent Instructions

Rules for anyone, human or AI agent, who changes this repository.

## Data safety comes first

This project uses MIMIC-IV, which is credentialed data under the PhysioNet
Data Use Agreement. **The GitHub repository is public.** The agreement forbids
sharing the data in any form, including small excerpts and de-identified rows.

In November 2026 the saved outputs of `notebooks/analysis.ipynb` were found to
contain patient rows (`subject_id`, `hadm_id`, `stay_id`, `intime`, `outtime`)
and timestamp frequency tables. They had been public since May 2025. The fix
needed a rewrite of `main`'s history and a force-push. The rules below exist so
this does not happen again.

### Never commit or push

- Raw MIMIC-IV files or anything derived from them at row level: cohort tables,
  extracted or preprocessed feature CSVs, first-6-hour event files, tensors.
- Row-level predictions, probabilities, or labels, even without identifiers.
- Model artifacts: `*.pt`, `*.pth`, `*.ckpt`, `*.pkl`, `*.joblib`, `*.npy`.
- Anything under `data/`, `results/`, `checkpoints/`, `outputs/`, or
  `predictions/`.
- **Jupyter notebooks with saved outputs.** A `df.head()`, `print(row)`, or
  `value_counts()` on a timestamp column puts patient data in the file.
- Patient identifiers (`subject_id`, `hadm_id`, `stay_id`), per-patient
  timestamps (`intime`, `outtime`, `admittime`, `charttime`, `dod`, ...), or
  per-patient values. This also applies to docs, reports, logs, test fixtures,
  commit messages, issues, and PR descriptions.

### Allowed

- Code, configs, and documentation.
- Aggregate results: metrics, confidence intervals, cohort-level counts and
  rates, and plots of aggregate distributions. Do not report a subgroup or cell
  that describes fewer than 10 patients.
- Synthetic fixtures in `tests/fixtures/`. They must be generated, never
  sampled or copied from real rows.

### Notebooks

Clear all outputs before staging a notebook:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```

Without Jupyter installed:

```bash
python -c "import json,sys
for p in sys.argv[1:]:
    nb=json.load(open(p,encoding='utf-8'))
    for c in nb['cells']:
        if c['cell_type']=='code': c['outputs']=[]; c['execution_count']=None
    open(p,'w',encoding='utf-8',newline='\n').write(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')" notebooks/*.ipynb
```

This must print nothing before you commit:

```bash
git grep -l '"output_type"' -- '*.ipynb'
```

### Before every commit and push

1. Run `git diff --cached --stat` and read the list. Patient data hides in
   files you did not mean to stage. `.gitignore` is a safety net, not a check,
   and `git add -f` bypasses it.
2. Do not open, print, or paste real data contents into a chat, issue, PR,
   web search, or any external service. That includes LLM prompts sent outside
   this machine. Describe data by schema and aggregate statistics only.
3. Push only with the pre-push hook installed (next section). Never use
   `--no-verify`.

### Pre-push guard

`tools/git-hooks/pre-push` blocks a push when a pushed commit:

- is built on the old leaked history (see below),
- contains a notebook with saved outputs, or
- adds or modifies data or model artifact files.

Install it once per clone. It then applies to every worktree of that clone:

```bash
cp tools/git-hooks/pre-push "$(git rev-parse --git-common-dir)/hooks/pre-push"
```

If the hook blocks a push, fix the commit. Do not bypass the hook.

## History rewrite of 2026-11-28

On 2026-11-28 `main` was rewritten to remove the notebook outputs from every
commit. Only `notebooks/analysis.ipynb` changed. Commit messages, authors,
dates, and every other file are the same, but every commit from `871c3d6`
onward has a new SHA.

| | Old `main` tip | New `main` tip |
|---|---|---|
| SHA | `a6a0479` | `f0810a8` |

A local branch created before the rewrite still carries the old commits. If you
push it as-is, the leaked data goes public again. To move only your own commits
onto the clean history:

```bash
git fetch origin
git rebase --onto origin/main <old-base> <your-branch>
# <old-base> is the old main commit the branch started from, usually a6a0479:
git merge-base <your-branch> a6a0479
```

A branch with no commits of its own can simply move. `--keep` keeps
uncommitted changes:

```bash
git reset --keep origin/main
```

Old SHAs cited in older notes or docs refer to the pre-rewrite history.

## Project conventions

- Splits keep each patient in exactly one split. Fit preprocessing, imputation,
  scaling, calibration, and threshold selection on training or validation data
  only. The held-out test split is used once, for final reporting. See
  `docs/evaluation_protocol.md` and `docs/leakage_checklist.md`.
- Tests must run on synthetic data only: `python -m pytest -q`.
- This is academic research, not a clinical tool. Do not describe results as
  clinically useful. See `MODEL_CARD.md`.
