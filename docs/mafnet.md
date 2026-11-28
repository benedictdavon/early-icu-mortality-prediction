# MAFNet: a missingness-aware temporal model

MAFNet (Missingness-Aware Fusion Network) is the project's custom neural model.
It reads the first six hours of ICU measurements as an irregular time series,
not as summary statistics, and it treats *when* and *how often* something was
measured as signal.

**Result in one line:** the temporal branch carries real signal (+0.22 AP over
static features alone), but MAFNet only ties a LightGBM model built on
engineered summaries. In the final ensemble it earns a 15% weight.

## Why a custom model

The first six hours of ICU data are short, sparse and irregular. Labs may be
drawn once or not at all, and vitals are charted at uneven intervals. Missingness
is informative: a lactate that was ordered says something about the patient.
Gradient-boosted trees see this only through hand-built summaries (counts, time
since last value, missingness flags). MAFNet tests whether a model that reads
the raw sequence, with its gaps, can learn more.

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

| Part | What it does | Why |
|---|---|---|
| Inputs | Each bin carries the value, an observed mask, hours since the channel was last measured (log-scaled), and a measurement count. | Gives the model the measurement process, not just values. |
| Input decay | Between measurements, the last value decays toward the training mean at a learned per-channel rate. | A stale value should count for less than a fresh one (GRU-D, Che et al. 2018). |
| Hidden-state decay | The recurrent state decays with time since the last measurement. | Long gaps weaken the carried-over context. |
| Transformer + pooling | One self-attention layer over the 24 GRU states, then attention-weighted, last and max pooling. | Lets late events refer back to early ones. |
| Gated fusion | A softmax gate weighs the temporal, static and aggregate embeddings per patient. | Patients with sparse time series can lean on static data. |
| Auxiliary heads | Reconstruct randomly hidden values; predict which channels are measured in the next bin. | Self-supervised pretraining signal from unlabeled structure. |

**Training.** 20 epochs of self-supervised pretraining (auxiliary losses only),
then supervised fine-tuning with class-weighted BCE (positive weight
√(negatives/positives)) plus small auxiliary terms. AdamW, early stopping on
validation average precision, then Platt scaling fit on validation logits only.
Configuration: [`configs/mafnet.yaml`](../configs/mafnet.yaml).

## Bugs found and fixed in the leakage audit

The first version had three defects that tests did not catch. Each now has a
regression test.

1. **Input decay never learned.** The decay rate was a zero-initialized ReLU
   with zero gradient at the start, so it stayed at "no decay" forever. It is now
   a softplus-parameterized positive rate with a nonzero starting value
   (`tests/test_mafnet_input_decay.py`).
2. **The next-bin forecast could see the answer.** The forecast head read the
   transformer output, and bidirectional attention let bin *t* see bin *t+1*. The
   head now reads the causal GRU states (`tests/test_mafnet_causal_forecast.py`).
3. **Hidden values were still visible.** Masking a value for reconstruction
   zeroed the value and mask but left time-since-measured and counts unchanged,
   so the model could tell a measurement existed. All four inputs are now
   corrupted consistently (`tests/test_mafnet_corruption_consistency.py`).

## Results

Corrected cohort: 16,651 stays, 18.18% mortality, test split of 3,331 stays.
Mean [min, max] across seeds 1, 2 and 3:

| Model | AP | AUROC | Brier |
|---|---|---|---|
| MAFNet-T+S (temporal + static) | 0.4857 [0.4738, 0.4951] | 0.7852 [0.7803, 0.7878] | 0.1218 [0.1209, 0.1233] |
| LightGBM | 0.4829 [0.4813, 0.4845] | 0.7875 [0.7869, 0.7886] | 0.1346 [0.1344, 0.1347] |
| MAFNet-Full (+ aggregate) | 0.4816 [0.4774, 0.4847] | 0.7846 [0.7817, 0.7889] | 0.1227 [0.1222, 0.1229] |
| MAFNet-S (static only) | 0.2733 [0.2732, 0.2735] | 0.6480 [0.6479, 0.6481] | 0.1429 [0.1428, 0.1430] |

Paired bootstrap, 95% intervals:

- Temporal branch (MAFNet-T+S − MAFNet-S): **+0.222 AP** [0.184, 0.262].
- Aggregate branch (MAFNet-Full − MAFNet-T+S): −0.005 AP [−0.025, 0.014], so
  no measurable gain.

In the [bedside ensemble](bedside_benchmark.md), adding MAFNet-T+S to the
boosted trees and residual MLP moved validation AP from 0.6468 to 0.6479, and
the final blend gives it a 15% weight.

## What this shows

- **The time series matters.** Static features alone reach AP 0.27; the
  six-hour sequence lifts that to 0.49.
- **Engineered summaries capture most of it.** LightGBM on hand-built six-hour
  summaries matches MAFNet, and adding the same summaries to MAFNet (the
  aggregate branch) adds nothing.
- **Richer inputs beat a richer architecture.** The largest later gain came from
  new clinical inputs (neurologic exams, sedation scores, respiratory support):
  AP 0.50 → 0.64 with boosted trees. See
  [`bedside_benchmark.md`](bedside_benchmark.md).

## Code and further detail

- Model: [`src/models/mafnet/model.py`](../src/models/mafnet/model.py)
- Training and losses: [`src/training/`](../src/training/)
- Temporal tensors: [`src/features/temporal_tensor_builder.py`](../src/features/temporal_tensor_builder.py)
- Branch feature rules: [`mafnet_branch_features.md`](mafnet_branch_features.md)
- Benchmark runner: [`src/experiments/run_corrected_benchmark.py`](../src/experiments/run_corrected_benchmark.py)
- Original design specification and decision record:
  [`archive/`](archive/README.md)
