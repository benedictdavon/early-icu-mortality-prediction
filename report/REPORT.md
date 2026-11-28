# ICU Mortality Prediction (AI Capstone 2025)

Predicting in-hospital mortality from ICU data available by 6 hours after ICU admission.
Final project for the **NYCU AI Capstone 2025** course, based on the **MIMIC-IV** dataset.

---

## 📌 Project Overview

Critically ill patients admitted to the ICU have a high risk of in-hospital mortality. This project builds and evaluates models that estimate a patient's risk of dying during the hospital stay using only the data available at a fixed prediction time: ICU admission plus 6 hours.

The project is a retrospective academic study, not a clinical decision-support system. All results below are **exploratory**: every patient in the cohort has already been seen in a test partition whose scores were inspected during development, and no independent holdout exists.

---

## 🧠 Task Description

- **Task:** Binary classification: predict whether a patient dies during the index hospital admission.
- **Prediction time:** ICU admission (`intime`) plus 6 hours.
- **Input data (available by the prediction time):**
  - Vital signs (heart rate, blood pressure, respiratory rate, temperature, SpO2, etc.)
  - Lab results (creatinine, glucose, platelets, lactate, etc.), counted only once the result is stored
  - Demographics (age, gender, BMI)
  - Diagnoses from earlier admissions only
- **Primary metric:** average precision (AP), with AUROC and Brier score as secondary metrics.

---

## 🏥 Dataset

- **Source:** [MIMIC-IV](https://mimic.mit.edu/)
- **Subset:** 30% of the original population, preprocessed by TAs
- **Final cohort:** 16,651 ICU stays, one per patient
- **Outcome:** 3,027 in-hospital deaths and 13,624 survivors (18.18% mortality)
- **Label:** the index admission's in-hospital death flag (0 disagreements with `hospital_expire_flag`)

---

## ⚙️ Pipeline

The whole study runs from one command, `python -m pipeline run --profile full`, which executes 11 stages in order: cohort, features, events, storetime report, split manifest, input validation, tabular model suite, XGBoost feature ablation, corrected benchmark, evaluation, and report. Each stage records the sha256 of its inputs and outputs, so a rerun repeats only the stages whose inputs changed.

1. **Cohort Selection** ✅

   The first ICU stay of each patient is chosen **before** any eligibility filter, so an excluded first stay is never replaced by a later stay of the same patient. A stay is then eligible only if the patient is alive and still in the ICU at the 6-hour prediction time.

   | Step | Stays |
   | --- | ---: |
   | ICU stays loaded | 21,347 |
   | Excluded: repeat ICU stays | 4,031 |
   | First ICU stays (one per patient) | 17,316 |
   | Excluded: no charted records | 5 |
   | Excluded: left the ICU before 6 h | 512 |
   | Excluded: died before 6 h | 148 |
   | **Final cohort** | **16,651** |

2. **Feature Extraction** ✅

   Every feature uses only data available by the prediction time. Events count if `intime <= charttime <= intime + 6h`; for labs and chartevents the `storetime` must also be present and no later than `intime + 6h`, so a result that was not yet available is not used. Temperatures are converted to Celsius before summarizing. Prior diagnoses come from earlier admissions only, never the index or later admissions.

   Two feature sets are built for the same 16,651 stays, both keeping `stay_id`, `subject_id` and `hadm_id` for joins:

   - **Baseline features** (468 columns): demographics and BMI; vital-sign and lab summaries over the first 6 hours (mean, min, max, median, std, delta, percent change); urine output; missingness indicators; prior-diagnosis counts by ICD chapter and `prior_metastatic_cancer`; and clinically derived features such as shock index, SIRS criteria count, organ dysfunction scores, age groups and focused interactions.
   - **Expanded features** (1,774 columns), configured in `configs/features_expanded.yaml`: everything above plus hourly bins (mean, min, max, last, observed flags, counts), trajectory summaries (first, last, slopes, early vs late means, deterioration and recovery flags), instability measures (range, std, coefficient of variation, abnormal counts and runs), and measurement-process features such as time to first measurement.

   A long-form event table (725,366 first-6-hour events) feeds the MAFNet temporal branch. A Table One of cohort characteristics and per-feature statistics are written locally. Feature provenance is documented in `docs/feature_dictionary.csv`.

3. **Data Preprocessing** ✅

   All learned preprocessing is fit on **training rows only** and then applied unchanged to validation and test rows (`src/preprocessing/train_only.py`):

   - **Split:** one shared split manifest, a stratified 60/20/20 split grouped by `subject_id` and keyed by `stay_id` (9,990 / 3,330 / 3,331 stays). Every model reads the same manifest, and its sha256 is checked at every stage.
   - **Leakage guards:** identifiers, outcome proxies (death time, discharge, length of stay) and timestamp columns are removed before fitting (`src/data/schema.py`).
   - **Imputation and encoding:** median imputation for numeric columns; most-frequent imputation plus one-hot encoding for categorical columns.
   - **Feature selection:** XGBoost gain importance fit on training labels only, with a budget of 150 numeric features. In the model suite this reduced 1,767 candidate inputs to 152 selected features (156 model columns after encoding).
   - **Scaling:** standardization inside the logistic regression pipeline; tree models use unscaled features.
   - **Class imbalance:** class weighting (balanced class weights for the tree and linear models, `scale_pos_weight` for XGBoost, a square-root positive weight for MAFNet). No resampling is used.

   For MAFNet, the static and aggregate branch inputs are resolved by `src/data/branch_features.py`: the static branch holds demographics and pre-ICU history, and the aggregate branch admits only numeric six-hour summaries allowed by the provenance registry, never timestamps (see `docs/mafnet_branch_features.md`).

4. **Model Development** ✅

   - **Tabular model suite** (`src/experiments/run_model_suite.py`): Logistic Regression, Random Forest, ExtraTrees, XGBoost and LightGBM on the expanded features, single seed (42). CatBoost and EBM are supported as optional backends; they were skipped in this run because their packages were not installed. XGBoost uses validation rows for early stopping.
   - **XGBoost feature ablation** (`tools/run_xgboost_ablation.py`): the same XGBoost setup on baseline vs expanded features, each with train-only selection of 150 features.
   - **Corrected benchmark** (`src/experiments/run_corrected_benchmark.py`): three MAFNet variants and a LightGBM comparator, each trained with seeds 1, 2 and 3:
     - **MAFNet-S:** static branch only.
     - **MAFNet-T+S:** temporal plus static branches.
     - **MAFNet-Full:** temporal, static and aggregate branches.
     - **LightGBM:** expanded features, validation as its only evaluation set.

   **ICU6H-MAFNet** is a custom missingness-aware temporal fusion network (`configs/mafnet.yaml`). It reads 15-minute first-6-hour tensors (24 time steps, 43 channels) of values, observation masks, time-since-last-measurement deltas and measurement counts. The temporal branch uses GRU-D-style value and hidden-state decay, a one-layer transformer and temporal attention. Static and aggregate features are encoded with MLPs and fused with patient-specific gates before a two-layer mortality classifier. Training starts with self-supervised pretraining (masked value reconstruction and next-bin measurement forecasting, 20 epochs), then fine-tunes with weighted BCE plus small auxiliary losses (AdamW, up to 150 epochs, early stopping on validation AP). Probabilities are calibrated with Platt scaling fit on validation logits.

5. **Evaluation** ✅

   - **Validation-only selection.** The benchmark runs in two phases. Phase 1 trains every model and scores validation rows only, ranks runs by validation AP (then validation AUROC), and freezes the ranking with artifact hashes in `selection.json`. Phase 2 verifies those hashes and scores the test split once. Test scores never feed back into selection.
   - **Thresholds.** For the model suite, `high_sensitivity`, `balanced_f1` and `high_precision` thresholds are chosen on validation probabilities and applied unchanged to the test split.
   - **Metrics.** AP (primary), AUROC and Brier score, plus accuracy, precision, recall, specificity, F1 and NPV at each threshold.
   - **Uncertainty.** Benchmark models are reported as the mean, minimum and maximum across seeds. Models are compared with a paired bootstrap (1,000 resamples) on AP, AUROC and Brier score. Resampling is by stay, because every subject has one stay. A difference smaller than either model's seed-to-seed range is flagged "within seed variance".
   - **Privacy.** Reports hold aggregate numbers only; per-stay probabilities stay in the local run directory.

## 📈 Results

Run `corrected_001`, test split of 3,331 stays (18.19% prevalence). **Evidence status: exploratory.**

### Corrected Benchmark

Mean [min, max] across seeds 1, 2 and 3:

| Model | AP | AUROC | Brier |
| --- | --- | --- | --- |
| MAFNet-T+S | 0.4857 [0.4738, 0.4951] | 0.7852 [0.7803, 0.7878] | 0.1218 [0.1209, 0.1233] |
| LightGBM | 0.4829 [0.4813, 0.4845] | 0.7875 [0.7869, 0.7886] | 0.1346 [0.1344, 0.1347] |
| MAFNet-Full | 0.4816 [0.4774, 0.4847] | 0.7846 [0.7817, 0.7889] | 0.1227 [0.1222, 0.1229] |
| MAFNet-S | 0.2733 [0.2732, 0.2735] | 0.6480 [0.6479, 0.6481] | 0.1429 [0.1428, 0.1430] |

Paired bootstrap differences (95% interval):

| Comparison | AP difference | AUROC difference | Brier difference | Flag |
| --- | --- | --- | --- | --- |
| MAFNet-T+S − MAFNet-S | 0.2221 [0.1839, 0.2623] | 0.1443 [0.1191, 0.1719] | −0.0225 [−0.0272, −0.0181] | beyond seed variance |
| MAFNet-Full − MAFNet-T+S | −0.0048 [−0.0253, 0.0140] | −0.0012 [−0.0137, 0.0093] | 0.0009 [−0.0013, 0.0032] | within seed variance |

### Tabular Model Suite

Single seed, validation-selected `balanced_f1` threshold applied unchanged to the test split:

| Model | AUROC | AP | Brier | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.7950 | 0.4857 | 0.1739 | 0.4256 | 0.5759 | 0.8272 | 0.4895 |
| Random forest | 0.7919 | 0.4740 | 0.1237 | 0.3970 | 0.6205 | 0.7905 | 0.4842 |
| ExtraTrees | 0.7875 | 0.4716 | 0.1270 | 0.3620 | 0.6799 | 0.7336 | 0.4725 |
| LightGBM | 0.7888 | 0.4714 | 0.1398 | 0.4176 | 0.5561 | 0.8275 | 0.4770 |
| Logistic regression | 0.7684 | 0.4355 | 0.1935 | 0.3403 | 0.6997 | 0.6983 | 0.4579 |

XGBoost was the validation-selected suite model. The tree models are within about 0.015 AP of each other, and no paired tests were run among them.

### XGBoost Feature Ablation

| Feature set | AUROC | AP | Brier | Precision | Recall | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline features | 0.7870 | 0.4673 | 0.1452 | 0.4018 | 0.5842 | 0.8066 | 0.4761 |
| Expanded features | 0.7874 | 0.4590 | 0.1445 | 0.3880 | 0.6172 | 0.7835 | 0.4764 |

### Key Findings

- **Temporal data carries the signal beyond static features.** Adding first-6-hour time series to static features (MAFNet-S to MAFNet-T+S) raises AP by 0.22, well beyond seed variance.
- **The aggregate branch adds nothing measurable.** MAFNet-Full and MAFNet-T+S are within seed variance on every metric.
- **Neural and tabular models tie.** MAFNet-T+S and LightGBM differ by 0.003 AP, less than the MAFNet-T+S seed range of 0.021; no paired test between them was run. MAFNet-T+S has the lower Brier score, but MAFNet is Platt-calibrated on validation data and this LightGBM is not.
- **The expanded feature set does not help XGBoost.** AUROC, Brier score and F1 are essentially unchanged and AP is 0.008 lower than with baseline features.
- **MAFNet-S is nearly deterministic across seeds**, so its seed range says little about uncertainty.

6. **Conclusion & Clinical Implications** ✅

   - **Performance:** discrimination is about AUROC 0.79 and AP 0.48 at 18% prevalence for both the best neural model (MAFNet-T+S) and the best tabular models (LightGBM, XGBoost). No model is a clear winner.
   - **What matters:** the first-6-hour time series are the main source of signal beyond demographics and prior history. The MAFNet aggregate branch and the expanded tabular features add little.
   - **Thresholds:** validation-selected policies let the same model favor sensitivity or precision; any operating point would need clinical review.
   - **Limitations:**
     - No independent holdout; all results are exploratory.
     - Single-center, retrospective data may limit generalizability.
     - Subgroup performance has not been evaluated for the current models.
     - The 6-hour window misses later deterioration.
     - CatBoost and EBM were not evaluated in this run.
   - **Future Work:**
     - Validation on an independent holdout and on multi-center data
     - Subgroup and calibration analysis across age, sex and diagnosis groups
     - Paired comparison of the best neural and tabular models

---

## 📂 Repository Structure

```text
├── pipeline/                      # Orchestrator: python -m pipeline run --profile {demo,full}
├── configs/
│   ├── pipeline/                  # demo.yaml and full.yaml run profiles
│   ├── mafnet.yaml                # MAFNet architecture and training config
│   └── features_expanded.yaml     # Expanded first-6-hour feature plan
├── src/
│   ├── cohort_selection.py        # Cohort at the 6-hour prediction time
│   ├── feature_extraction.py      # Baseline and expanded feature extraction
│   ├── data/                      # Schema, split manifest, temporal dataset, branch features
│   ├── evaluation/                # Metrics, bootstrap, selection, benchmark report
│   ├── experiments/               # Model suite, corrected benchmark, final summary
│   ├── feature_extraction/        # Modular feature extraction components
│   ├── features/                  # Six-hour event windows and temporal tensors
│   ├── preprocessing/             # Train-only preprocessing
│   ├── training/                  # MAFNet training
│   └── models/                    # Tabular models and MAFNet
├── tools/                         # Events, split manifest, input validation, ablation, synthetic data
├── tests/                         # pytest suite (synthetic data only)
├── docs/                          # Results summary, protocols, data contract, demo
├── report/REPORT.md               # This report
├── Dockerfile                     # CPU image that runs the synthetic demo
└── README.md
```

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3.10 or newer
- A CUDA-capable GPU for the full run (the synthetic demo runs on a CPU)

### Environment Setup

1. **Clone the repository:**

   ```bash
   git clone https://github.com/benedictdavon/early-icu-mortality-prediction
   cd early-icu-mortality-prediction
   ```

2. **Create an environment and install dependencies:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install torch --index-url https://download.pytorch.org/whl/cu118  # match your CUDA version
   pip install -r requirements.txt
   ```

   CatBoost (`catboost`) and EBM (`interpret`) are optional. For a CPU-only machine, follow `requirements-demo.txt`.

3. **Verify the GPU:**

   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

### Data Setup

The course-provided MIMIC-IV subset is restricted and is not in the repository. Place it in a local directory with `hosp/`, `icu/` and `label/` subfolders (see `docs/data_contract.md`). Processed files are written to `<data_dir>/processed/`.

---

## 🚀 Running the Pipeline

### Full Run

```bash
python -m pipeline run --profile full --run-dir results/<run> \
  --set data_dir=/path/to/icu-data
```

Useful options:

```bash
python -m pipeline run --profile full --run-dir results/<run> --dry-run          # show each stage's decision
python -m pipeline run --profile full --run-dir results/<run> --from-stage train_suite
python -m pipeline run --profile full --run-dir results/<run> --only train       # the three train stages
```

Outputs:

- `results/<run>/corrected_benchmark/benchmark_report.md`: benchmark tables and paired comparisons
- `results/<run>/model_suite/`: tabular suite tables
- `results/<run>/xgboost_expanded_ablation/`: feature ablation table
- `results/<run>/final_summary.md`: course summary

### Synthetic Demo

A seeded synthetic MIMIC-shaped dataset runs the whole pipeline on a CPU with no patient data. Its numbers are meaningless.

```bash
python tools/make_synthetic_mimic.py --out data/demo
python -m pipeline run --profile demo --run-dir results/demo_run
```

Every stage is also an ordinary script that can be run by hand; see the README for the individual commands. `src/main.py` remains as a single-model training entry point but is not part of the pipeline.

---

## 👨‍🏫 Team

This project was completed as part of the **AI in EHR – AI Capstone 2025** course at **National Yang Ming Chiao Tung University (NYCU)**.

- **Name:** [Benedict Davon Martono 周恭麟]
- **Instructor:** Prof. [王才沛]

---

## 👨‍👩‍👧 Team Acknowledgment

This project was originally conducted as a group assignment for the **NYCU AI Capstone 2025** course, in collaboration with:

- [Tymofii Voitekh 提姆西]
- [Jorge Tyrakowski 狄豪飛]

This GitHub repository reflects **my personal implementation and exploration** of the final project. All code and analysis here were done independently by me.

## 📚 References

- Singh, A., Nadkarni, G., Gottesman, O., Ellis, S. B., Bottinger, E. P., & Guttag, J. V. (2015). Incorporating temporal EHR data in predictive models for risk stratification of renal function deterioration. _Journal of Biomedical Informatics, 53_, 220–228. https://doi.org/10.1016/j.jbi.2014.11.005

- Meng, Y., Speier, W., Ong, M. K., & Arnold, C. W. (2021). Bidirectional representation learning from transformers using multimodal electronic health record data to predict depression. _IEEE Journal of Biomedical and Health Informatics, 25_(8), 3121–3129. https://doi.org/10.1109/JBHI.2021.3063721

- Solís-García, J., Vega-Márquez, B., Nepomuceno, J. A., Riquelme-Santos, J. C., & Nepomuceno-Chamorro, I. A. (2023). Comparing artificial intelligence strategies for early sepsis detection in the ICU: An experimental study. _Applied Intelligence, 53_(24), 30691–30705. https://doi.org/10.1007/s10489-023-05124-z

- Chen, Z., Tan, S., Chajewska, U., Rudin, C., & Caruna, R. (2023, June 22–24). Missing values and imputation in healthcare data: Can interpretable machine learning help? In B. J. Mortazavi, T. Sarker, A. Beam, & J. C. Ho (Eds.), _Proceedings of the Conference on Health, Inference, and Learning_ (Vol. 209, pp. 86–99). PMLR. https://proceedings.mlr.press/v209/chen23a.html

- Shashikumar, S. P., Josef, C. S., Sharma, A., & Nemati, S. (2021). DeepAISE—An interpretable and recurrent neural survival model for early prediction of sepsis. _Artificial Intelligence in Medicine, 113_, 102036. https://doi.org/10.1016/j.artmed.2021.102036

- Shukla, S. N., & Marlin, B. (2020, October 2). Multi-time attention networks for irregularly sampled time series. _International Conference on Learning Representations (ICLR)_. https://openreview.net/pdf?id=4c0J6lwQ4_

- Yang, Z., Mitra, A., Liu, W., Berlowitz, D., & Yu, H. (2023). TransformEHR: Transformer-based encoder-decoder generative model to enhance prediction of disease outcomes using electronic health records. _Nature Communications, 14_(1), 7857. https://doi.org/10.1038/s41467-023-43715-z

- Gao, J., Lu, Y., Ashrafi, N., Domingo, I., Alaei, K., & Pishgar, M. (2024). Prediction of sepsis mortality in ICU patients using machine learning methods. _BMC Medical Informatics and Decision Making, 24_(1), 228. https://doi.org/10.1186/s12911-024-02630-z

- Iwase, S., Nakada, T.-A., Shimada, T., Oami, T., Shimazui, T., Takahashi, N., Yamabe, J., Yamao, Y., & Kawakami, E. (2022). Prediction algorithm for ICU mortality and length of stay using machine learning. _Scientific Reports, 12_(1), 12912. https://doi.org/10.1038/s41598-022-17091-5

- Hou, N., Li, M., He, L., Xie, B., Wang, L., Zhang, R., Yu, Y., Sun, X., Pan, Z., & Wang, K. (2020). Predicting 30-days mortality for MIMIC-III patients with sepsis-3: A machine learning approach using XGBoost. _Journal of Translational Medicine, 18_(1), 462. https://doi.org/10.1186/s12967-020-02620-5

- MIMIC-IV Dataset: https://mimic.mit.edu/
- Course Materials: Provided by NYCU

---
