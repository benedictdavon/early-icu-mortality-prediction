# Subgroup analysis by age, sex and first ICU unit

Both final models discriminate well in every subgroup that has enough deaths to
evaluate (test AUROC 0.81 to 0.89). Calibration is close in most groups, with
the same mild under-prediction seen overall. The main gap shows up at a single
screening threshold: because baseline risk differs so much between groups, one
cut-off catches 90% of deaths in patients aged 80 and over but only 67% in
patients under 50 and 46% in the CVICU. The trajectory hybrid's small gain over
the bedside ensemble is spread evenly across groups. No group is reliably worse
off with it.

## Setup

- Models: the frozen trajectory hybrid and bedside ensemble described in
  [bedside_benchmark.md](bedside_benchmark.md). Nothing was refitted. Replaying
  the saved models on the test split reproduced the recorded overall AP and
  AUROC exactly before any subgroup was scored.
- Patients: the 3,331 test patients (606 deaths).
- Subgroups:
  - Age at ICU admission: under 50, 50 to 64, 65 to 79, 80 and over.
  - Sex as recorded in MIMIC-IV.
  - First ICU unit. The Neuro Intermediate and Neuro Stepdown units are pooled
    because each has very few deaths.
- Metrics, computed within each group:
  - Discrimination: AUROC and AP.
  - Calibration: Brier score, observed / predicted deaths (calibration in the
    large; above 1 means the model under-predicts), logistic calibration slope
    (above 1 means predictions are not spread out enough).
  - Screening: sensitivity and the share of patients flagged at one threshold
    per model. The threshold was chosen on validation patients as the score that
    flags 80% of validation deaths (0.138 for the trajectory hybrid, 0.143 for
    the bedside ensemble) and was then applied unchanged to the test split.
  - Paired differences between the two models in AP and AUROC.
- Uncertainty: 95% percentile intervals from 1,000 patient bootstrap resamples
  drawn within each group. Paired differences use the same resamples for both
  models.
- Small numbers: following the [data contract](data_contract.md), no group,
  count or derived count below 10 patients is published. A group with fewer
  than 10 deaths or survivors reports only its size. Sensitivity and the
  flagged share are withheld when any cell of the screening table (true and
  false positives and negatives) holds fewer than 10 patients. Calibration
  curve bins are merged until each has at least 10 deaths and 10 survivors.

## Figures

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/subgroup_forest_dark.png">
  <img alt="Forest plot of AUROC, observed-to-predicted deaths and sensitivity at the validation threshold for each age group, sex and first ICU unit, for the trajectory hybrid and bedside ensemble" src="../figures/subgroup_forest_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/subgroup_gain_dark.png">
  <img alt="Paired differences in AP and AUROC between the trajectory hybrid and bedside ensemble in each subgroup; the differences are small and nearly all intervals include zero" src="../figures/subgroup_gain_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/subgroup_calibration_dark.png">
  <img alt="Calibration curves for each subgroup with enough deaths to bin; most curves sit close to the diagonal" src="../figures/subgroup_calibration_light.png">
</picture>

## Findings

**Discrimination holds across groups.** Trajectory-hybrid AUROC ranges from 0.81
(TSICU) to 0.89 (CCU). It is lower in patients aged 80 and over (0.83, 95% CI
0.80 to 0.86) and in the MICU (0.82, 0.77 to 0.86), the two groups whose
intervals sit below the overall 0.863. Part of the drop is expected: age and
unit both predict death, so within a single age band or unit there is less
spread in risk for the model to separate. AP follows each group's mortality
rate (0.45 in the CVICU at 5.9% mortality, 0.76 in the Neuro SICU at 34.6%), so
it should not be compared directly across groups.

**Sex.** Results are similar for women and men: AUROC 0.852 and 0.873 with
overlapping intervals, and observed / predicted 1.06 and 1.11.

**Calibration is close, with mild under-prediction.** Overall the trajectory
hybrid predicts 8% fewer deaths than occur (observed / predicted 1.08, 1.01 to
1.14). The under-prediction is clearest in the MICU (1.15), SICU (1.16) and the
65 to 79 group (1.13). Patients under 50 lean the other way (0.87, 0.65 to
1.09), though the interval includes 1. Calibration slopes are near 1 everywhere
except the CCU, where both models' predictions are too compressed (slope 1.27,
1.01 to 1.63 for the trajectory hybrid; 1.37 for the bedside ensemble).

**One threshold does not treat groups alike.** At the validation threshold, the
trajectory hybrid flags 82% of test deaths overall, close to the 80% target.
Within groups, sensitivity tracks baseline risk: 0.90 in patients 80 and over,
where 59% of patients are flagged, but 0.67 in patients under 50 (15% flagged)
and 0.46 in the CVICU (7% flagged, 5.9% mortality). This is what any single
risk cut-off does when groups differ in base rate, but it means a deployed
alert would miss proportionally more deaths among younger and cardiac surgery
patients. A deployment would need to decide whether that is acceptable or use
group-aware thresholds, and either choice should be checked prospectively.

**The trajectory hybrid's gain is uniform.** Its AP and AUROC differences from
the bedside ensemble are small in every group. All but one interval include
zero. The exception is AUROC in patients under 50 (+0.013, 0.000 to 0.029),
whose lower bound only just clears zero. The CVICU leans the other way (AUROC
−0.010, −0.023 to 0.000) but its interval includes zero. With 13 subgroups per
metric, one or two borderline intervals are expected by chance.

## Caveats

- These are exploratory results. Every patient was in a test split during
  earlier development, there is no external validation, and no correction is
  made for the number of subgroups examined.
- Several groups are small (39 deaths under 50, 35 in the CVICU, 37 in the Neuro
  SICU), so their intervals are wide.
- Sex is the administrative field recorded in MIMIC-IV. Race and ethnicity,
  insurance and language were not analyzed.
- Groups were examined one at a time. Combinations such as older patients in a
  given unit were not.

## Full results

Every number here is in [`report/subgroup_results.json`](../report/subgroup_results.json),
including reliability-curve bins. "Withheld" marks screening metrics suppressed
under the small-number rule.


### Trajectory hybrid (threshold 0.138)

| Group | Patients | Deaths | Mortality | AUROC (95% CI) | AP (95% CI) | Brier | Observed / predicted (95% CI) | Calibration slope (95% CI) | Sensitivity (95% CI) | Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All patients | 3,331 | 606 | 18.2% | 0.863 (0.848–0.879) | 0.650 (0.613–0.686) | 0.099 | 1.08 (1.01–1.14) | 1.03 (0.95–1.11) | 0.82 (0.79–0.85) | 34.5% |
| Age group: <50 | 508 | 39 | 7.7% | 0.872 (0.794–0.934) | 0.549 (0.395–0.698) | 0.049 | 0.87 (0.65–1.09) | 1.09 (0.85–1.41) | 0.67 (0.52–0.82) | 15.0% |
| Age group: 50-64 | 871 | 121 | 13.9% | 0.856 (0.818–0.890) | 0.563 (0.477–0.650) | 0.086 | 1.14 (0.99–1.30) | 1.01 (0.86–1.20) | 0.75 (0.67–0.82) | 24.7% |
| Age group: 65-79 | 1,134 | 202 | 17.8% | 0.853 (0.822–0.884) | 0.646 (0.579–0.710) | 0.099 | 1.13 (1.01–1.23) | 1.03 (0.90–1.20) | 0.79 (0.73–0.85) | 33.2% |
| Age group: 80+ | 818 | 244 | 29.8% | 0.827 (0.797–0.855) | 0.709 (0.657–0.763) | 0.146 | 1.06 (0.97–1.15) | 1.02 (0.89–1.17) | 0.90 (0.86–0.93) | 59.0% |
| Sex: Female | 1,528 | 304 | 19.9% | 0.852 (0.828–0.878) | 0.664 (0.610–0.715) | 0.106 | 1.06 (0.97–1.14) | 1.02 (0.91–1.15) | 0.84 (0.80–0.88) | 39.1% |
| Sex: Male | 1,803 | 302 | 16.7% | 0.873 (0.851–0.892) | 0.637 (0.586–0.690) | 0.094 | 1.11 (1.01–1.20) | 1.05 (0.95–1.16) | 0.80 (0.75–0.84) | 30.7% |
| First ICU unit: MICU | 637 | 132 | 20.7% | 0.817 (0.774–0.855) | 0.611 (0.524–0.686) | 0.122 | 1.15 (1.00–1.30) | 1.02 (0.84–1.22) | 0.78 (0.71–0.85) | 41.4% |
| First ICU unit: MICU/SICU | 560 | 126 | 22.5% | 0.846 (0.811–0.881) | 0.650 (0.573–0.721) | 0.125 | 1.05 (0.92–1.19) | 1.10 (0.94–1.28) | 0.89 (0.83–0.94) | 47.0% |
| First ICU unit: SICU | 528 | 125 | 23.7% | 0.873 (0.833–0.909) | 0.755 (0.684–0.818) | 0.109 | 1.16 (1.02–1.30) | 1.06 (0.88–1.26) | 0.86 (0.80–0.92) | 38.4% |
| First ICU unit: TSICU | 424 | 77 | 18.2% | 0.810 (0.747–0.870) | 0.591 (0.481–0.697) | 0.108 | 1.01 (0.83–1.20) | 0.86 (0.66–1.11) | 0.78 (0.68–0.87) | 37.3% |
| First ICU unit: CVICU | 592 | 35 | 5.9% | 0.880 (0.821–0.937) | 0.445 (0.296–0.604) | 0.043 | 1.18 (0.84–1.53) | 0.99 (0.80–1.26) | 0.46 (0.30–0.62) | 7.4% |
| First ICU unit: CCU | 358 | 68 | 19.0% | 0.894 (0.857–0.928) | 0.680 (0.572–0.786) | 0.097 | 0.95 (0.78–1.12) | 1.27 (1.01–1.63) | withheld | — |
| First ICU unit: Neuro SICU | 107 | 37 | 34.6% | 0.835 (0.744–0.918) | 0.763 (0.624–0.881) | 0.150 | 1.12 (0.89–1.37) | 0.82 (0.53–1.34) | withheld | — |
| First ICU unit: Neuro intermediate/stepdown | 125 | <10 | — | not reported | | | | | | |

### Bedside ensemble (threshold 0.143)

| Group | Patients | Deaths | Mortality | AUROC (95% CI) | AP (95% CI) | Brier | Observed / predicted (95% CI) | Calibration slope (95% CI) | Sensitivity (95% CI) | Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All patients | 3,331 | 606 | 18.2% | 0.861 (0.846–0.877) | 0.644 (0.607–0.681) | 0.101 | 1.05 (0.99–1.11) | 1.10 (1.02–1.19) | 0.83 (0.80–0.85) | 36.7% |
| Age group: <50 | 508 | 39 | 7.7% | 0.859 (0.776–0.924) | 0.534 (0.369–0.685) | 0.051 | 0.84 (0.63–1.06) | 1.12 (0.86–1.48) | 0.69 (0.55–0.84) | 15.6% |
| Age group: 50-64 | 871 | 121 | 13.9% | 0.857 (0.818–0.892) | 0.578 (0.495–0.668) | 0.086 | 1.13 (0.98–1.28) | 1.09 (0.93–1.30) | 0.75 (0.67–0.83) | 25.3% |
| Age group: 65-79 | 1,134 | 202 | 17.8% | 0.851 (0.820–0.882) | 0.641 (0.572–0.708) | 0.100 | 1.08 (0.97–1.18) | 1.12 (0.97–1.31) | 0.79 (0.73–0.85) | 35.5% |
| Age group: 80+ | 818 | 244 | 29.8% | 0.823 (0.792–0.850) | 0.697 (0.644–0.753) | 0.149 | 1.04 (0.95–1.13) | 1.11 (0.97–1.28) | 0.91 (0.87–0.95) | 63.6% |
| Sex: Female | 1,528 | 304 | 19.9% | 0.850 (0.826–0.876) | 0.657 (0.604–0.710) | 0.108 | 1.04 (0.95–1.13) | 1.09 (0.97–1.23) | 0.83 (0.79–0.88) | 41.1% |
| Sex: Male | 1,803 | 302 | 16.7% | 0.871 (0.850–0.891) | 0.635 (0.586–0.685) | 0.094 | 1.07 (0.97–1.16) | 1.12 (1.02–1.25) | 0.82 (0.77–0.86) | 32.9% |
| First ICU unit: MICU | 637 | 132 | 20.7% | 0.812 (0.771–0.850) | 0.604 (0.516–0.678) | 0.123 | 1.12 (0.98–1.27) | 1.10 (0.91–1.32) | 0.80 (0.72–0.87) | 43.5% |
| First ICU unit: MICU/SICU | 560 | 126 | 22.5% | 0.839 (0.801–0.875) | 0.637 (0.560–0.714) | 0.127 | 1.02 (0.90–1.15) | 1.12 (0.96–1.34) | 0.87 (0.81–0.93) | 48.9% |
| First ICU unit: SICU | 528 | 125 | 23.7% | 0.875 (0.834–0.909) | 0.740 (0.665–0.807) | 0.111 | 1.15 (1.01–1.29) | 1.17 (0.97–1.41) | 0.86 (0.79–0.92) | 41.1% |
| First ICU unit: TSICU | 424 | 77 | 18.2% | 0.808 (0.747–0.869) | 0.586 (0.476–0.699) | 0.109 | 1.00 (0.82–1.19) | 0.93 (0.72–1.21) | 0.78 (0.68–0.87) | 39.2% |
| First ICU unit: CVICU | 592 | 35 | 5.9% | 0.891 (0.838–0.943) | 0.449 (0.300–0.611) | 0.043 | 1.12 (0.80–1.45) | 1.07 (0.87–1.37) | 0.51 (0.34–0.68) | 8.1% |
| First ICU unit: CCU | 358 | 68 | 19.0% | 0.887 (0.845–0.922) | 0.681 (0.573–0.784) | 0.099 | 0.89 (0.74–1.05) | 1.37 (1.11–1.74) | withheld | — |
| First ICU unit: Neuro SICU | 107 | 37 | 34.6% | 0.823 (0.728–0.912) | 0.758 (0.629–0.872) | 0.155 | 1.14 (0.90–1.40) | 0.87 (0.54–1.53) | withheld | — |
| First ICU unit: Neuro intermediate/stepdown | 125 | <10 | — | not reported | | | | | | |

### Trajectory hybrid minus bedside ensemble

| Group | AP difference (95% CI) | AUROC difference (95% CI) |
|---|---:|---:|
| All patients | 0.006 (−0.003 to 0.015) | 0.002 (−0.002 to 0.005) |
| Age group: <50 | 0.015 (−0.019 to 0.051) | 0.013 (0.000 to 0.029) |
| Age group: 50-64 | −0.015 (−0.038 to 0.009) | −0.001 (−0.009 to 0.007) |
| Age group: 65-79 | 0.005 (−0.011 to 0.021) | 0.002 (−0.005 to 0.010) |
| Age group: 80+ | 0.013 (−0.002 to 0.028) | 0.005 (−0.004 to 0.013) |
| Sex: Female | 0.007 (−0.005 to 0.020) | 0.002 (−0.004 to 0.008) |
| Sex: Male | 0.002 (−0.010 to 0.016) | 0.001 (−0.004 to 0.006) |
| First ICU unit: MICU | 0.007 (−0.014 to 0.028) | 0.005 (−0.007 to 0.017) |
| First ICU unit: MICU/SICU | 0.013 (−0.009 to 0.032) | 0.007 (−0.002 to 0.017) |
| First ICU unit: SICU | 0.015 (−0.008 to 0.038) | −0.002 (−0.011 to 0.006) |
| First ICU unit: TSICU | 0.005 (−0.016 to 0.028) | 0.003 (−0.011 to 0.017) |
| First ICU unit: CVICU | −0.004 (−0.045 to 0.040) | −0.010 (−0.023 to 0.000) |
| First ICU unit: CCU | −0.001 (−0.030 to 0.030) | 0.008 (−0.005 to 0.022) |
| First ICU unit: Neuro SICU | 0.006 (−0.035 to 0.045) | 0.012 (−0.013 to 0.038) |

## Reproducing

The subgroup step needs the bedside, trajectory and corrected-benchmark outputs
of the main pipeline. The `predict` stage writes row-level predictions to a
local, git-ignored directory. The `report` stage and the figure script read and
write aggregates only.

```bash
python src/experiments/run_subgroup_analysis.py predict \
    --bedside-dir results/bedside --trajectory-dir results/trajectory \
    --benchmark-dir results/repro_main/corrected_benchmark --output-dir results/subgroups
python src/experiments/run_subgroup_analysis.py report \
    --predictions-dir results/subgroups --output-dir report
python tools/make_subgroup_figures.py --results report/subgroup_results.json --output-dir figures
```
