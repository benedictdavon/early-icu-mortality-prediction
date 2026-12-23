# MAFNet

MAFNet (Missingness-Aware Fusion Network) is the custom neural model in this
project. It reads the first six hours of ICU measurements as an irregular time
series, and it also uses the timing and frequency of each measurement as input.

On the corrected cohort, the temporal branch adds 0.22 AP over static features
alone. Overall, MAFNet performs about the same as a LightGBM model trained on
engineered six-hour summaries, and it gets a 15% weight in the bedside ensemble.

## Motivation

ICU data from the first six hours are sparse and irregular. Some labs are drawn
once and others not at all, and vital signs are charted at uneven intervals. The
pattern of measurement is informative in itself: ordering a lactate suggests the
clinicians were already concerned. Gradient-boosted trees only see this through
hand-built summaries such as counts, time since the last value and missingness
flags. I built MAFNet to test whether a model that reads the raw sequence, gaps
included, can learn more than those summaries.

## Architecture

```mermaid
flowchart LR
    subgraph T["Temporal branch (24 × 15-min bins, 43 channels)"]
        IN["value · mask · Δt · count"] --> DEC["GRU-D-style decay<br/>(input and hidden state)"]
        DEC --> GRU["GRU cell"]
        GRU --> TR["1-layer transformer"]
        TR --> POOL["attention + last + max pooling"]
    end
    S["Static branch<br/>34 demographic and prior-history features"] --> SE["MLP"]
    A["Aggregate branch<br/>1,722 six-hour summaries"] --> AE["MLP"]
    POOL --> G["Gated fusion<br/>(patient-specific weights)"]
    SE --> G
    AE --> G
    G --> C["Classifier → mortality logit"]
    GRU -. causal states .-> AUX["Auxiliary heads:<br/>masked-value reconstruction,<br/>next-bin measurement forecast"]
```

| Component | Description | Reason |
|---|---|---|
| Inputs | Each 15-minute bin has the value, an observed mask, the hours since the channel was last measured (log-scaled) and a measurement count. | Gives the model the measurement pattern as well as the values. |
| Input decay | Between measurements, the last observed value decays toward the training mean at a learned rate per channel. | An old value should count for less than a recent one (GRU-D, Che et al. 2018). |
| Hidden-state decay | The recurrent state decays with the time since the last measurement. | Reduces the weight of information carried over long gaps. |
| Transformer and pooling | One self-attention layer over the 24 GRU states, followed by attention, last-state and max pooling. | Lets later bins refer back to earlier ones. |
| Gated fusion | A softmax gate weights the temporal, static and aggregate embeddings for each patient. | Patients with few measurements can rely more on static data. |
| Auxiliary heads | Reconstruct randomly hidden values and predict which channels are measured in the next bin. | Provide a self-supervised pretraining task. |

Training starts with 20 epochs of self-supervised pretraining on the auxiliary
tasks. Fine-tuning then uses class-weighted binary cross-entropy, with a positive
weight of √(negatives/positives), plus small auxiliary losses. It uses AdamW and
early stopping on validation average precision. Probabilities are calibrated with
Platt scaling fit on validation logits. The settings are in
[`configs/mafnet.yaml`](../../configs/mafnet.yaml).

## Bugs fixed during the audit

The first version had three bugs that the tests at the time did not catch. Each
now has a regression test.

1. The input decay never learned. Its rate went through a ReLU initialized at
   zero, so the gradient was zero and the rate never moved. It is now a positive
   rate parameterized with softplus and a nonzero starting value
   (`tests/test_mafnet_input_decay.py`).
2. The next-bin forecast could see the bin it was predicting. The forecast head
   read the transformer output, and bidirectional attention let bin *t* see bin
   *t+1*. The head now reads the causal GRU states
   (`tests/test_mafnet_causal_forecast.py`).
3. Hidden values were still detectable. Masking a value for reconstruction zeroed
   the value and the mask but kept its time-since-measured and count inputs, so
   the model could tell a measurement had been there. All four inputs are now
   masked together (`tests/test_mafnet_corruption_consistency.py`).

## Results

Corrected cohort: 16,651 stays, 18.18% mortality, test split of 3,331 stays.
Mean [min, max] across seeds 1, 2 and 3:

| Model | AP | AUROC | Brier |
|---|---|---|---|
| MAFNet-T+S (temporal + static) | 0.4857 [0.4738, 0.4951] | 0.7852 [0.7803, 0.7878] | 0.1218 [0.1209, 0.1233] |
| LightGBM | 0.4829 [0.4813, 0.4845] | 0.7875 [0.7869, 0.7886] | 0.1346 [0.1344, 0.1347] |
| MAFNet-Full (+ aggregate) | 0.4816 [0.4774, 0.4847] | 0.7846 [0.7817, 0.7889] | 0.1227 [0.1222, 0.1229] |
| MAFNet-S (static only) | 0.2733 [0.2732, 0.2735] | 0.6480 [0.6479, 0.6481] | 0.1429 [0.1428, 0.1430] |

Paired bootstrap differences, 95% intervals:

- Temporal branch (MAFNet-T+S − MAFNet-S): +0.222 AP [0.184, 0.262].
- Aggregate branch (MAFNet-Full − MAFNet-T+S): −0.005 AP [−0.025, 0.014], so no
  measurable gain.

In the [bedside ensemble](../reports/bedside_benchmark.md), adding MAFNet-T+S to the boosted
trees and the residual MLP raised validation AP from 0.6468 to 0.6479. That
ensemble gives it a 15% weight.

## Discussion

Static features alone reach an AP of 0.27, and adding the six-hour time series
brings it to 0.49. However, LightGBM on hand-built
six-hour summaries does as well as MAFNet, and giving MAFNet those same summaries
through the aggregate branch adds nothing. On this data, hand-built summaries
captured most of the information in the sequence.

The largest improvement in the project came later, from adding new clinical
inputs (neurologic exams, sedation scores, respiratory support) rather than from
the model. Those inputs raised LightGBM's validation AP from 0.53 to 0.64; see
the [bedside and trajectory report](../reports/bedside_benchmark.md).

## Code

- Model: [`src/models/mafnet/model.py`](../../src/models/mafnet/model.py)
- Training and losses: [`src/training/`](../../src/training/)
- Temporal tensors: [`src/features/temporal_tensor_builder.py`](../../src/features/temporal_tensor_builder.py)
- Branch feature rules: [`mafnet_branch_features.md`](mafnet_branch_features.md)
- Benchmark runner: [`src/experiments/run_corrected_benchmark.py`](../../src/experiments/run_corrected_benchmark.py)
