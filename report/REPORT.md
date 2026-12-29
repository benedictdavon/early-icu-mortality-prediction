# Early prediction of in-hospital mortality from the first six hours of ICU data

Benedict Davon Martono · NYCU Artificial Intelligence Capstone 2025, extended
after the course

## Summary

**Objective.** Estimate a patient's risk of dying during the hospital stay using
only data available six hours after ICU admission.

**Data.** A MIMIC-IV extract provided by the course. After an audit of the
original pipeline, the cohort is 16,651 first ICU stays of patients who were alive
and still in the ICU at hour six, with 3,027 in-hospital deaths (18.2%).

**Methods.** Gradient-boosted trees, a residual MLP and MAFNet, a custom
missingness-aware temporal network, were trained on one patient-grouped split.
All model selection used validation data, each selected model was scored once on
the test split, and comparisons use paired bootstrap intervals over patients.

**Results.** The audit found eight defects that inflated the original score.
Fixing them lowered LightGBM's test average precision (AP) from 0.63 to 0.48. On the
corrected cohort, an ensemble with structured bedside assessments, admission context and extra
labs reached test AP 0.644 and AUROC 0.861 (gain over the baseline +0.146 AP, 95% CI 0.119 to 0.175). A
follow-up ensemble reached AP 0.650 and AUROC 0.863, but that further gain is
within the bootstrap noise. The ensembles are well calibrated (Brier 0.0995,
calibration slope 1.03), and discrimination holds across age groups, sexes and
first ICU units (AUROC 0.81 to 0.89). Rerunning the published code reproduced
the corrected, bedside, trajectory and medication results exactly.

**Conclusion.** Adding clinical inputs improved the models far more than changing
the model type. Neurologic assessments charted in the first hours contributed the
most. The results are exploratory, because every patient in the extract was in a
test split during earlier development, and they need to be confirmed on an
independent cohort.

## 1. Background

Patients admitted to the ICU have a high risk of dying in hospital. An early risk
estimate is useful for research on triage and monitoring if it only uses
information that is available when the prediction is made. ICU data
from the first hours are sparse and irregular, and the choice of which tests to
order is informative in itself. This project compares tabular models with a
temporal model built for this kind of data, using an evaluation protocol that
prevents leakage.

This is a retrospective academic study. It is not a clinical decision-support
system.
See the [model card](../MODEL_CARD.md) for intended use and limitations.

## 2. Data and cohort

The course extract covers about 30% of MIMIC-IV patients, with identifiers
recoded and dates shifted by the teaching assistants.

| Step | Stays |
|---|---:|
| ICU stays | 21,347 |
| Excluded: repeat ICU stays | 4,031 |
| First ICU stay per patient | 17,316 |
| Excluded: no charted records, or left the ICU before hour six | 517 |
| Excluded: died before hour six | 148 |
| **Final cohort** | **16,651** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/cohort_flow_dark.png">
  <img alt="Cohort selection: 21,347 ICU stays, 17,316 first stays, 16,651 eligible at hour six, split 9,990 / 3,330 / 3,331" src="../figures/cohort_flow_light.png">
</picture>

- Prediction time: ICU admission plus six hours.
- Eligibility: the first ICU stay per patient, chosen before any other
  filter, and the patient alive and still in the ICU at hour six.
- Outcome: death during the index hospital admission. The labels agree with
  the admission's in-hospital death flag for every patient.
- Split: one stratified, patient-grouped split of 9,990 training, 3,330
  validation and 3,331 test patients, shared by every model and checked by hash.

## 3. Features

Every input must be charted inside the six-hour window and stored before the
cutoff. Lab results count from the time they became available, not the time the
sample was drawn. Temperatures are converted to Celsius. Diagnosis history comes
only from completed earlier admissions. Identifiers and raw timestamps are never
inputs.

| Group | Content |
|---|---|
| Six-hour summaries (baseline, 468 columns) | Vital-sign and lab statistics, urine output, missingness indicators, prior-diagnosis counts, and derived scores such as shock index and SIRS criteria |
| Expanded summaries (1,774 columns) | Hourly bins, trajectories, instability measures, and measurement timing |
| Temporal tensor | 24 fifteen-minute bins of 43 channels: value, observed mask, time since last measurement, and count |
| Bedside assessments | GCS components, RASS, respiratory support, blood gases, extra labs, infusion starts, and structured exam flags |
| Admission context | First ICU unit, admission type and source, hours from hospital to ICU admission |
| Medication orders | Count of verified orders and nine drug-group indicators, entered after ICU admission and verified by hour six |

## 4. Models

- Tabular suite: logistic regression, random forest, ExtraTrees, XGBoost and
  LightGBM. Feature selection is fit on training rows only.
- MAFNet: a GRU-D-style recurrent encoder with learned decay, a one-layer
  transformer and attention pooling, fused with static and aggregate branches
  through a patient-specific gate. It is pretrained on masked-value
  reconstruction and next-bin measurement forecasting, then fine-tuned with
  weighted cross-entropy and Platt-calibrated on validation logits. Details:
  [MAFNet](../docs/methods/mafnet.md).
- Residual MLP: quantile-based numerical encoding, missingness indicators and
  two residual blocks.
- Bedside ensemble: 25% LightGBM, 25% XGBoost, 35% residual MLP and 15%
  MAFNet, with the trees and MLP averaged over seeds 1–3.
- Trajectory hybrid: equal weights for the bedside ensemble and three models
  retrained with additional assessment summaries and chart indicators.

## 5. Evaluation

Training rows fit models and preprocessing. Validation rows choose early
stopping, calibration, thresholds, models and blend weights, and each choice is
frozen in a hashed record before the test split is scored once. Average precision
is the primary metric, with AUROC, Brier score and calibration alongside.
Randomly initialized models are run with three seeds, and model comparisons use
1,000 paired patient bootstrap resamples. Details:
[evaluation protocol](../docs/methods/evaluation_protocol.md).

## 6. Results

### 6.1 Leakage audit

The original pipeline let outcome information into the six-hour window. Patients
who died before hour six stayed in the cohort, deaths in later admissions were
labelled as deaths in the index stay, and the feature selector saw the test
labels. The [leakage audit](../docs/reports/leakage_audit.md) describes these and five
other defects.

| | Before | After |
|---|---:|---:|
| Cohort | 16,922 | 16,651 |
| Mortality | 20.9% | 18.2% |
| LightGBM test AP | 0.629 | 0.483 |
| LightGBM test AUROC | 0.848 | 0.788 |

### 6.2 Corrected benchmark

With the original six-hour features, the neural and tabular models perform about
the same (test set, mean of three seeds):

| Model | AP | AUROC | Brier |
|---|---:|---:|---:|
| MAFNet-T+S (temporal + static) | 0.486 | 0.785 | 0.122 |
| LightGBM | 0.483 | 0.788 | 0.135 |
| MAFNet-Full (+ aggregate summaries) | 0.482 | 0.785 | 0.123 |
| MAFNet-S (static only) | 0.273 | 0.648 | 0.143 |

The six-hour time series adds 0.22 AP over static features (95% CI 0.18 to 0.26).
The aggregate summaries do not improve MAFNet, and the expanded feature set does
not improve XGBoost. The full tables are in
the [corrected benchmark](../docs/reports/corrected_benchmark.md).

### 6.3 Bedside and trajectory models

On validation, adding admission context, bedside measurements and structured exams raised
LightGBM's AP from 0.526 to 0.643, and shuffling the neurologic inputs alone
lowered it by 0.249. Results on the 3,331 test patients (606 deaths):

| Model | AP | AUROC |
|---|---:|---:|
| Trajectory hybrid | **0.650** | **0.863** |
| Bedside ensemble | 0.644 | 0.861 |
| LightGBM on the original six-hour channels | 0.498 | 0.802 |
| MAFNet-T+S checkpoint | 0.474 | 0.780 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/roc_pr_dark.png">
  <img alt="ROC and precision-recall curves on 3,331 test patients for the trajectory hybrid, bedside ensemble, LightGBM baseline and MAFNet-T+S" src="../figures/roc_pr_light.png">
</picture>

The curves are drawn from fewer points than were evaluated, so that no point
describes 1–9 patients. That is why the precision-recall lines start at a recall
of about 0.1 to 0.2. AUROC and AP are computed from all patients.

The bedside ensemble improves on the baseline by 0.146 AP (95% CI 0.119 to 0.175)
and 0.059 AUROC (0.048 to 0.072). The trajectory hybrid's further gain of 0.006
AP (−0.003 to 0.015) is not significant. Details are in
the [bedside and trajectory report](../docs/reports/bedside_benchmark.md).

### 6.4 Calibration

| Model | Brier | Calibration slope | Mean predicted risk | Observed mortality |
|---|---:|---:|---:|---:|
| Trajectory hybrid | 0.0995 | 1.03 | 16.8% | 18.2% |
| Bedside ensemble | 0.1007 | 1.10 | 17.3% | 18.2% |

Predicting the base rate for everyone gives a Brier score of 0.149. Both
ensembles have slopes near 1 and an expected calibration error of about 0.02.
They slightly under-predict overall, most in the 20–30% predicted-risk band.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/calibration_dark.png">
  <img alt="Calibration curves on the test set: observed mortality against mean predicted risk in risk-ordered bins that each hold at least 10 deaths and 10 survivors" src="../figures/calibration_light.png">
</picture>

### 6.5 Subgroups

The frozen models were scored within age groups, sexes and first ICU units on
the 3,331 test patients. The screening threshold was set on validation to flag
80% of deaths and then applied unchanged. Groups or counts below 10 patients are
not reported. Trajectory-hybrid results:

| Group | Patients | Mortality | AUROC (95% CI) | Observed / predicted | Sensitivity at threshold |
|---|---:|---:|---:|---:|---:|
| All patients | 3,331 | 18.2% | 0.863 (0.848–0.879) | 1.08 | 0.82 |
| Age under 50 | 508 | 7.7% | 0.872 (0.794–0.934) | 0.87 | 0.67 |
| Age 50–64 | 871 | 13.9% | 0.856 (0.818–0.890) | 1.14 | 0.75 |
| Age 65–79 | 1,134 | 17.8% | 0.853 (0.822–0.884) | 1.13 | 0.79 |
| Age 80+ | 818 | 29.8% | 0.827 (0.797–0.855) | 1.06 | 0.90 |
| Female | 1,528 | 19.9% | 0.852 (0.828–0.878) | 1.06 | 0.84 |
| Male | 1,803 | 16.7% | 0.873 (0.851–0.892) | 1.11 | 0.80 |
| MICU | 637 | 20.7% | 0.817 (0.774–0.855) | 1.15 | 0.78 |
| MICU/SICU | 560 | 22.5% | 0.846 (0.811–0.881) | 1.05 | 0.89 |
| SICU | 528 | 23.7% | 0.873 (0.833–0.909) | 1.16 | 0.86 |
| TSICU | 424 | 18.2% | 0.810 (0.747–0.870) | 1.01 | 0.78 |
| CVICU | 592 | 5.9% | 0.880 (0.821–0.937) | 1.18 | 0.46 |
| CCU | 358 | 19.0% | 0.894 (0.857–0.928) | 0.95 | withheld |

Discrimination is similar across groups. The lowest AUROC is in the TSICU (0.81),
with a wide interval. Patients 80 and over and the MICU are the two groups whose
intervals sit below the overall value, partly because age and unit already explain some of the risk
those groups share. Calibration is close to the overall mild under-prediction
in most groups, and the CCU predictions are too compressed (slope 1.27). The
clearest gap is at the threshold: one cut-off flags 90% of deaths in the oldest
group but 67% in patients under 50 and 46% in the CVICU, where mortality is
5.9%. The trajectory hybrid's difference from the bedside ensemble is small in every
group. The Neuro SICU (107 patients) and the
pooled Neuro intermediate and stepdown units (125 patients) are not reported, to
keep a small count from being recoverable. Details:
the [subgroup analysis](../docs/reports/subgroup_analysis.md).

### 6.6 Medication orders

Adding verified medication orders to the trajectory hybrid raised validation AP
from 0.657 to 0.664 (a gain of 0.007, 95% CI 0.002 to 0.012). Two other ideas
could not be tested: no source in the extract records an admission reason that
was available by hour six, and every eligible patient was already in the cohort.
Details are in the [medication report](../docs/reports/medication_experiment.md).

## 7. Discussion

The largest improvement came from adding clinical assessments rather than from
changing the model. Neurologic status was the most important input: shuffling it
lowered validation AP by 0.25, from 0.64 to about 0.39. MAFNet performed about as
well as LightGBM on the same inputs and added a small amount to the final
ensemble, and engineered summaries of the same measurements captured most of the
information in the time series.

### Limitations

- There is no independent holdout. Every patient was in a test split during
  earlier development, so all results are exploratory.
- The data come from a single center. Documentation habits and mortality rates
  differ between hospitals.
- The subgroup analysis covers age, sex and first ICU unit one at a time.
  Race and ethnicity, insurance, language and combinations of groups were not
  analyzed, and several units have fewer than 40 deaths.
- The model only sees the first six hours, so it cannot account for later
  deterioration.
- The medication result is on validation patients, who were also used for early
  stopping of the neural networks.

### Future work

The next steps are to score the saved models on a new MIMIC-IV extract or on
eICU, to check whether the subgroup gaps in sensitivity persist there, and to
test admission reason once a source with reliable timestamps is available.

Since this report was written, the eICU route has moved forward. Many of the
bedside inputs above cannot be rebuilt faithfully in eICU. A
[shared-input benchmark](../docs/reports/shared_input_benchmark.md) therefore compared
logistic regression, XGBoost and MAFNet on inputs available in both databases
and carried XGBoost forward. Both frozen XGBoost bundles completed an
outcome-free inference rehearsal on the eICU demo, but external performance
remains unmeasured pending credentialed eICU-CRD v2.0 access and verified
exclusion of demo patients ([eICU handoff](../docs/reports/external_validation_status.md)).

## 8. Reproducibility

The whole pipeline runs from one command, and a synthetic demo runs it on a CPU in
CI. The corrected, bedside, trajectory and medication results were regenerated
exactly from the published code
([reproducibility record](../docs/reports/reproducibility.md)). Setup and commands are in
the [README](../README.md).

## Acknowledgments

This project began as a group assignment for the Artificial Intelligence Capstone
(人工智慧總整與實作) 2025 at National Yang Ming Chiao Tung University, taught by
王才沛. My teammates on the original assignment were Tymofii Voitekh (提姆西)
and Jorge Tyrakowski (狄豪飛). The audit and everything after it are my own work,
done after the course with Claude Code as a coding assistant.

## References

Method references are in the [reference list](../docs/methods/references.md).
Related work consulted for the course project:

- Singh A, Nadkarni G, Gottesman O, Ellis SB, Bottinger EP, Guttag JV. Incorporating temporal EHR data in predictive models for risk stratification of renal function deterioration. *J Biomed Inform*. 2015;53:220–228. https://doi.org/10.1016/j.jbi.2014.11.005
- Meng Y, Speier W, Ong MK, Arnold CW. Bidirectional representation learning from transformers using multimodal electronic health record data to predict depression. *IEEE J Biomed Health Inform*. 2021;25(8):3121–3129. https://doi.org/10.1109/JBHI.2021.3063721
- Solís-García J, Vega-Márquez B, Nepomuceno JA, Riquelme-Santos JC, Nepomuceno-Chamorro IA. Comparing artificial intelligence strategies for early sepsis detection in the ICU: an experimental study. *Appl Intell*. 2023;53(24):30691–30705. https://doi.org/10.1007/s10489-023-05124-z
- Chen Z, Tan S, Chajewska U, Rudin C, Caruana R. Missing values and imputation in healthcare data: can interpretable machine learning help? *Proc Conf Health Inference Learn*. PMLR 209:86–99, 2023. https://proceedings.mlr.press/v209/chen23a.html
- Shashikumar SP, Josef CS, Sharma A, Nemati S. DeepAISE: an interpretable and recurrent neural survival model for early prediction of sepsis. *Artif Intell Med*. 2021;113:102036. https://doi.org/10.1016/j.artmed.2021.102036
- Shukla SN, Marlin B. Multi-time attention networks for irregularly sampled time series. *ICLR*, 2021. https://openreview.net/pdf?id=4c0J6lwQ4_
- Yang Z, Mitra A, Liu W, Berlowitz D, Yu H. TransformEHR: transformer-based encoder-decoder generative model to enhance prediction of disease outcomes using electronic health records. *Nat Commun*. 2023;14:7857. https://doi.org/10.1038/s41467-023-43715-z
- Gao J, Lu Y, Ashrafi N, Domingo I, Alaei K, Pishgar M. Prediction of sepsis mortality in ICU patients using machine learning methods. *BMC Med Inform Decis Mak*. 2024;24:228. https://doi.org/10.1186/s12911-024-02630-z
- Iwase S, Nakada T, Shimada T, et al. Prediction algorithm for ICU mortality and length of stay using machine learning. *Sci Rep*. 2022;12:12912. https://doi.org/10.1038/s41598-022-17091-5
- Hou N, Li M, He L, et al. Predicting 30-days mortality for MIMIC-III patients with sepsis-3: a machine learning approach using XGBoost. *J Transl Med*. 2020;18:462. https://doi.org/10.1186/s12967-020-02620-5
