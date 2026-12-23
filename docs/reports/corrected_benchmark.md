# Corrected benchmark

This is the first benchmark run after the [leakage audit](leakage_audit.md). It
compares MAFNet variants with LightGBM and a tabular model suite on the corrected
cohort, using the original six-hour features. The bedside, trajectory and
medication experiments build on it; see the [bedside and trajectory report](bedside_benchmark.md) and
the [medication report](medication_experiment.md).

These results are exploratory: every patient in the cohort was in a test split
during earlier development, so there is no independent holdout.

## Run

- `python -m pipeline run --profile full`, run `corrected_001` (2026-11-26),
  reproduced exactly on 2026-11-29 ([record](reproducibility.md)).
- 16,651 first ICU stays, alive and still in the ICU at hour six; 3,027 deaths
  (18.18%).
- One patient-grouped, stratified split shared by every model: 9,990 training,
  3,330 validation and 3,331 test stays (manifest SHA-256 `2c325b2d…5b41763`).
- Preprocessing and feature selection are fit on training rows. Checkpoints,
  calibrators and thresholds are chosen on validation rows. Model selection was
  frozen before the test split was scored.

| Cohort step | Stays |
|---|---:|
| ICU stays | 21,347 |
| Excluded: repeat ICU stays | 4,031 |
| Excluded: no charted records | fewer than 10 |
| Excluded: left the ICU before hour six | 512 |
| Excluded: died before hour six | 148 |
| Final cohort | 16,651 |

## MAFNet and LightGBM

Test split, mean [min, max] across seeds 1, 2 and 3. Test prevalence is 18.2%.

| Model | AP | AUROC | Brier |
|---|---|---|---|
| MAFNet-T+S (temporal + static) | 0.4857 [0.4738, 0.4951] | 0.7852 [0.7803, 0.7878] | 0.1218 [0.1209, 0.1233] |
| LightGBM | 0.4829 [0.4813, 0.4845] | 0.7875 [0.7869, 0.7886] | 0.1346 [0.1344, 0.1347] |
| MAFNet-Full (+ aggregate branch) | 0.4816 [0.4774, 0.4847] | 0.7846 [0.7817, 0.7889] | 0.1227 [0.1222, 0.1229] |
| MAFNet-S (static only) | 0.2733 [0.2732, 0.2735] | 0.6480 [0.6479, 0.6481] | 0.1429 [0.1428, 0.1430] |

Paired bootstrap differences, 95% intervals:

| Comparison | AP | AUROC | Brier |
|---|---|---|---|
| MAFNet-T+S − MAFNet-S | +0.222 [0.184, 0.262] | +0.144 [0.119, 0.172] | −0.023 [−0.027, −0.018] |
| MAFNet-Full − MAFNet-T+S | −0.005 [−0.025, 0.014] | −0.001 [−0.014, 0.009] | +0.001 [−0.001, 0.003] |

- Adding the six-hour sequence to static features raises AP by 0.22, far more
  than the variation between seeds.
- The aggregate branch does not help: MAFNet-Full and MAFNet-T+S differ by less
  than their seed-to-seed variation on every metric.
- MAFNet-T+S and LightGBM perform about the same. Their AP differs by 0.003, while
  MAFNet's AP varies by 0.021 across seeds. MAFNet's lower Brier score comes from
  Platt scaling on validation data; this LightGBM was not recalibrated.

I treat a difference smaller than either model's seed-to-seed range as noise.

## Tabular model suite

Single seed, 152 features chosen by XGBoost selection on training rows, with the
`balanced_f1` threshold chosen on validation and applied unchanged to test.
CatBoost and EBM are optional backends and were not installed for this run.

| Model | AUROC | AP | Brier | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.7950 | 0.4857 | 0.1739 | 0.4256 | 0.5759 | 0.8272 | 0.4895 |
| Random forest | 0.7919 | 0.4740 | 0.1237 | 0.3970 | 0.6205 | 0.7905 | 0.4842 |
| ExtraTrees | 0.7875 | 0.4716 | 0.1270 | 0.3620 | 0.6799 | 0.7336 | 0.4725 |
| LightGBM | 0.7888 | 0.4714 | 0.1398 | 0.4176 | 0.5561 | 0.8275 | 0.4770 |
| Logistic regression | 0.7684 | 0.4355 | 0.1935 | 0.3403 | 0.6997 | 0.6983 | 0.4579 |

XGBoost was selected on validation. The tree models are within about 0.015 AP of
each other and were not compared with paired tests, so I treat them as roughly
equal.

## Expanded features

XGBoost on each feature set, with 150 features selected on training rows:

| Feature set | AUROC | AP | Brier | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (468 columns) | 0.7870 | 0.4673 | 0.1451 | 0.4018 | 0.5842 | 0.8066 | 0.4761 |
| Expanded (1,774 columns) | 0.7874 | 0.4590 | 0.1445 | 0.3880 | 0.6172 | 0.7835 | 0.4764 |

The expanded set (hourly bins, trajectories, instability and
measurement-process features) did not improve XGBoost. The later experiments
added new clinical inputs instead of more summaries of the same measurements.

## Summary

- On the corrected cohort, the best neural and tabular models both reach an
  AUROC of about 0.79 and an AP of about 0.48, at 18% prevalence.
- The six-hour time series adds 0.22 AP over static features alone.
- No model clearly outperforms the others at this stage. The later improvement
  came from adding bedside inputs; see the [bedside and trajectory report](bedside_benchmark.md).
