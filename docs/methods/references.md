# References

## Clinical time series with missing values

- Che Z, Purushotham S, Cho K, Sontag D, Liu Y. **Recurrent neural networks for
  multivariate time series with missing values.** *Scientific Reports*, 2018.
  [Link](https://www.nature.com/articles/s41598-018-24271-9)
  GRU-D. MAFNet's input and hidden-state decay, mask inputs and time-since-measured
  inputs follow this design.
- Tipirneni S, Reddy CK. **Self-supervised transformer for sparse and irregularly
  sampled multivariate clinical time-series.** 2021.
  [arXiv:2107.14293](https://arxiv.org/abs/2107.14293)
  Background for MAFNet's self-supervised pretraining.
- Cao W, Wang D, Li J, Zhou H, Li L, Li Y. **BRITS: Bidirectional recurrent
  imputation for time series.** *NeurIPS*, 2018.
  [arXiv:1805.10572](https://arxiv.org/abs/1805.10572)
  Background for the masked-value reconstruction task.

## Tabular models

- Chen T, Guestrin C. **XGBoost: A scalable tree boosting system.** *KDD*, 2016.
  [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
- Ke G, et al. **LightGBM: A highly efficient gradient boosting decision tree.**
  *NeurIPS*, 2017. [Documentation](https://lightgbm.readthedocs.io/)
- Prokhorenkova L, Gusev G, Vorobev A, Dorogush AV, Gulin A. **CatBoost: Unbiased
  boosting with categorical features.** *NeurIPS*, 2018.
  [arXiv:1706.09516](https://arxiv.org/abs/1706.09516)
- Gorishniy Y, Rubachev I, Khrulkov V, Babenko A. **Revisiting deep learning
  models for tabular data.** *NeurIPS*, 2021.
  [Link](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html)
  The residual MLP baseline.
- Gorishniy Y, Rubachev I, Babenko A. **On embeddings for numerical features in
  tabular deep learning.** *NeurIPS*, 2022.
  [Link](https://papers.nips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html)
  The quantile-based piecewise-linear encoding used by the residual MLP.

## Evaluation and calibration

- Platt J. **Probabilistic outputs for support vector machines and comparisons to
  regularized likelihood methods.** *Advances in Large Margin Classifiers*, 1999.
  Platt scaling, fit on validation logits for MAFNet.
- Brier GW. **Verification of forecasts expressed in terms of probability.**
  *Monthly Weather Review*, 1950.
- scikit-learn: [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html),
  [probability calibration](https://scikit-learn.org/stable/modules/calibration.html).

## Reporting standards

- **TRIPOD+AI:** reporting guideline for clinical prediction models that use
  regression or machine learning. [tripod-statement.org](https://www.tripod-statement.org/)
- **PROBAST+AI:** risk-of-bias and applicability assessment for prediction
  models. [Latitudes Network](https://www.latitudes-network.org/tool/probastai/)

## Data

- Johnson AEW, et al. **MIMIC-IV, a freely accessible electronic health record
  dataset.** *Scientific Data*, 2023.
  [PhysioNet](https://physionet.org/content/mimiciv/)
- Pollard TJ, et al. **The eICU Collaborative Research Database, a freely
  available multi-center database for critical care research.** *Scientific
  Data*, 2018. [PhysioNet](https://physionet.org/content/eicu-crd/2.0/)
  The planned external validation dataset.
- A benchmark of mortality prediction on MIMIC-IV, including boosted trees:
  [arXiv:2401.15290](https://arxiv.org/abs/2401.15290). Its numbers are not
  directly comparable, because the cohort, prediction time, inputs and split
  differ.
