# June 2026 course benchmark

> **Evidence status: exploratory.** Every patient in this cohort has already
> been seen in a test partition whose scores were inspected during development.
> No independent holdout exists, so these results are exploratory and do not
> confirm a prior finding.

Generated from local run `results/corrected_001`, completed on 2026-11-26 with
`python -m pipeline run --profile full`.

The later bedside, trajectory and medication experiments build on this
cohort and are reported separately in
[`bedside_benchmark.md`](bedside_benchmark.md) and
[`cohort_admission_reason.md`](cohort_admission_reason.md).

This file records aggregate, non-row-level results only. Raw MIMIC-IV files,
processed patient-level CSVs, row-level predictions, checkpoints, and model
artifacts must remain local and uncommitted.

## Run Status

- Pipeline: all 11 stages completed on GPU (cohort through report).
- Test suite at run time: 412 passed, 2 skipped.
- Cohort version `corrected_001`: 16,651 ICU stays (first stay per subject,
  alive and in the ICU at the 6-hour prediction time).
- Mortality rate: 18.18% (3,027 / 16,651).
- Train / validation / test stays: 9,990 / 3,330 / 3,331, from one frozen split
  manifest shared by every model (SHA-256 `2c325b2d…5b41763`).
- Preprocessing scope: imputers, scalers, encoders and feature selection fit on
  training rows only; checkpoints, calibrators and thresholds chosen on
  validation rows only.
- Model selection was frozen in `selection.json` before any test scoring,
  ranking by validation average precision, then validation AUROC.

Cohort flow:

| Step | Stays |
|---|---:|
| ICU stays loaded | 21,347 |
| Excluded: repeat ICU stays | 4,031 |
| Excluded: no charted records | fewer than 10 |
| Excluded: left the ICU before 6 h | 512 |
| Excluded: died before 6 h | 148 |
| Final cohort | 16,651 |

## Corrected Benchmark (primary result)

Test split, mean [min, max] across seeds 1, 2 and 3. Average precision (AP) is
the primary metric. Test prevalence is 0.1819 (3,331 stays).

| Model | AP | AUROC | Brier |
|---|---|---|---|
| MAFNet-T+S | 0.4857 [0.4738, 0.4951] | 0.7852 [0.7803, 0.7878] | 0.1218 [0.1209, 0.1233] |
| LightGBM | 0.4829 [0.4813, 0.4845] | 0.7875 [0.7869, 0.7886] | 0.1346 [0.1344, 0.1347] |
| MAFNet-Full | 0.4816 [0.4774, 0.4847] | 0.7846 [0.7817, 0.7889] | 0.1227 [0.1222, 0.1229] |
| MAFNet-S | 0.2733 [0.2732, 0.2735] | 0.6480 [0.6479, 0.6481] | 0.1429 [0.1428, 0.1430] |

Paired bootstrap differences (95% interval, stay-level resampling since every
subject has one stay):

| Comparison | AP difference | AUROC difference | Brier difference | Flag |
|---|---|---|---|---|
| MAFNet-T+S − MAFNet-S | 0.2221 [0.1839, 0.2623] | 0.1443 [0.1191, 0.1719] | −0.0225 [−0.0272, −0.0181] | beyond seed variance |
| MAFNet-Full − MAFNet-T+S | −0.0048 [−0.0253, 0.0140] | −0.0012 [−0.0137, 0.0093] | 0.0009 [−0.0013, 0.0032] | within seed variance |

A difference is flagged "within seed variance" when it is smaller than the
seed-to-seed range of either variant.

Interpretation:

- The temporal branch matters: adding first-6-hour time series to static
  features (MAFNet-S → MAFNet-T+S) raises AP by about 0.22, well beyond seed
  variance.
- The aggregate branch adds nothing measurable: MAFNet-Full and MAFNet-T+S are
  within seed variance on every metric.
- MAFNet-T+S and LightGBM are a practical tie on discrimination (AP gap 0.003,
  smaller than MAFNet-T+S's seed range of 0.021). No paired test between them
  was run. MAFNet-T+S has the lower Brier score, but MAFNet is
  Platt-calibrated on validation data and this LightGBM is not.
- MAFNet-S produced almost identical results across seeds, so its seed range
  says little about uncertainty.

## Tabular Model Suite

Single seed (42), 152 features chosen by train-only XGBoost selection, with the
validation-selected `balanced_f1` threshold applied unchanged to the test split.
CatBoost and EBM were skipped because their optional packages were not installed
in the run environment.

| Model | Test AUC-ROC | Test AP | Brier | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.7950 | 0.4857 | 0.1739 | 0.4256 | 0.5759 | 0.8272 | 0.4895 |
| Random forest | 0.7919 | 0.4740 | 0.1237 | 0.3970 | 0.6205 | 0.7905 | 0.4842 |
| ExtraTrees | 0.7875 | 0.4716 | 0.1270 | 0.3620 | 0.6799 | 0.7336 | 0.4725 |
| LightGBM | 0.7888 | 0.4714 | 0.1398 | 0.4176 | 0.5561 | 0.8275 | 0.4770 |
| Logistic regression | 0.7684 | 0.4355 | 0.1935 | 0.3403 | 0.6997 | 0.6983 | 0.4579 |

XGBoost was the validation-selected suite model. The boosted and bagged tree
models are within about 0.015 AP of each other. No paired tests were run among
them, so treat them as a near-tie.

## XGBoost Feature Expansion Ablation

| Feature set | Test AUC-ROC | Test AP | Brier | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline features | 0.7870 | 0.4673 | 0.1452 | 0.4018 | 0.5842 | 0.8066 | 0.4761 |
| Expanded features | 0.7874 | 0.4590 | 0.1445 | 0.3880 | 0.6172 | 0.7835 | 0.4764 |

The expanded first-6-hour feature set does not improve XGBoost: AUROC, Brier
and F1 are essentially unchanged and AP is 0.008 lower.

## Final Takeaways

- Corrected discrimination is AUROC about 0.79 and AP about 0.48 at 18%
  prevalence, for both the best neural and the best tabular models.
- Temporal first-6-hour data is the main source of signal beyond static
  features. The MAFNet aggregate branch and the expanded tabular features add
  little.
- No model is a clear winner. MAFNet-T+S, MAFNet-Full, LightGBM and XGBoost all
  fall within a narrow band.
- These results are exploratory. This project is not a clinical deployment and
  should not be described as clinically useful without external validation and
  governance.

## Commit Policy For Results

Safe to commit:

- `README.md` result summary.
- This `docs/results_summary.md` file.
- Code needed to reproduce the run.

Keep local and uncommitted:

- `data/`
- `results/`
- `*.csv` patient-level files
- `*.pt`, `*.joblib`, `*.pkl`, and checkpoints
- raw MIMIC-IV files
- row-level predictions
- large logs
