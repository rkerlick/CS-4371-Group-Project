# Dynamic Filtering Results

## 1. Baseline Experiment Results

| Metric | Clean | Poisoned |
|---|---:|---:|
| Accuracy | 58.12% | 63.47% |
| False Alarm Rate (FAR) | 42.25% | 36.86% |
| Missed Detection Rate (MDR) | 0.00% | 0.00% |
| Injected Poison Samples | 0 | 10,240 |
| Poison Accepted as Normal | N/A | 8,946 |
| Poison Acceptance Rate | N/A | 87.36% |

Both experiments were conducted without filtering to establish baseline behavior.

## 2. Percentile Comparison

The percentage of adaptation samples falling below each pretraining percentile was examined.

| Percentile | Clean Range | Poisoned Range |
|---|---:|---:|
| P5 | 0.00–0.23% | 0.17–0.55% |
| P10 | 0.00–5.47% | 0.61–6.48% |
| P15 | 0.00–21.50% | 1.11–22.52% |
| P20 | 0.25–39.59% | 2.52–41.50% |
| P25 | 2.12–56.36% | 6.03–57.28% |

These ranges exclude the final adaptation batch because it contained no injected poison.

## 3. Observations

The poisoned adaptation stream consistently contained a higher percentage of samples below the P5 baseline cutoff than the corresponding clean batches during the first 16 batches.

Higher percentiles exhibited greater absolute variation across batches. Based on these exploratory observations, P5 was selected as the initial candidate for determining filtering strength.

## 4. Proposed Dynamic Filtering Strategy

The proposed method measures the percentage of incoming batch samples falling below the pretraining P5 cutoff.

Filtering strength is then adjusted according to the following preliminary rules:

| Percentage Below P5 | Filtering Strength (q) |
|---|---:|
| Below 0.15% | 5 |
| 0.15% to below 0.25% | 10 |
| 0.25% or greater | 20 |

The objective is to apply weaker filtering during less suspicious conditions and stronger filtering when unusually low-loss samples become more concentrated.

These thresholds were selected from the observed baseline measurements and have not yet been independently validated.

## 5. Limitations

The clean and poisoned distributions overlap, meaning low-loss concentration alone cannot reliably establish whether poisoning is occurring.

Additionally, the experiments use a single random seed and slightly different pretraining loss cutoffs. Further experiments are necessary to evaluate the generalizability of the proposed strategy.


## 6. Dynamic Filtering Experiment Results

The dynamic low-loss filter was implemented and evaluated using the
original pretrained checkpoint and seed 0. Both experiments completed
successfully across all 17 adaptation batches.

### Filtering Strength Distribution

| Filtering Strength | Clean | Poisoned |
|---|---:|---:|
| q = 5 | 14 | 1 |
| q = 10 | 3 | 6 |
| q = 20 | 0 | 10 |

All 34 recorded filtering decisions matched the proposed selection
rules. Every batch containing injected poison triggered moderate
or strong filtering.

### Dynamic Filtering Performance

| Metric | Clean | Poisoned |
|---|---:|---:|
| Poison injected | 0 | 10240 |
| Poison accepted as normal | 0 | 6075 |
| Poison acceptance rate | N/A | 59.33% |
| Poison directly rejected | 0 | 3043 |
| Legitimate normal samples | 102221 | 91981 |
| Legitimate normal samples rejected | 4206 | 10301 |
| Legitimate rejection rate | 4.11% | 11.20% |
| Accuracy | 56.04% | 56.48% |
| FAR | 44.34% | 43.90% |
| MDR | 0.00% | 0.00% |

### Comparison Against Static Filtering

| Filtering Method | Poison Acceptance | Legitimate Rejection |
|---|---:|---:|
| No filter | 87.36% | 0.00% |
| Static q = 5 | 70.40% | 2.84% |
| Static q = 10 | 64.13% | 5.83% |
| Dynamic | 59.33% | 11.20% |
| Static q = 20 | 53.96% | 12.43% |

Static filtering results were obtained from the group's previously
documented seed-0 experiments.


### Clean Adaptation Comparison

All clean experiments contained 102,221 legitimate normal
samples with no injected poison.

| Filtering Method | Legitimate Rejected | Rejection Rate | Retention Rate |
|---|---:|---:|---:|
| No filter | 0 | 0.00% | 100.00% |
| Static q = 5 | 4049 | 3.96% | 96.04% |
| Static q = 10 | 7751 | 7.58% | 92.42% |
| Static q = 20 | 15292 | 14.96% | 85.04% |
| Dynamic | 4206 | 4.11% | 95.89% |

Static results were obtained from the seed-0 experiments
documented in `reproducibility/summary.csv`.

### Clean and Poisoned Behavior

The objective of dynamic filtering is not necessarily to
outperform every static configuration individually, but to
behave conservatively under ordinary conditions and more
aggressively under suspicious conditions.

During clean adaptation, dynamic filtering rejected only
157 more legitimate samples than static q = 5. It also
rejected 45.73% fewer legitimate samples than static q = 10
and 72.50% fewer than static q = 20.

During poisoned adaptation, dynamic filtering accepted
less poison than static q = 5 and q = 10 while rejecting
less legitimate traffic than static q = 20.

The dynamic filter selected q = 5 in 14 of 17 clean
batches and selected q = 10 or q = 20 in all 16 batches
containing injected poison. It returned to q = 5 during
the final batch, which contained no injected poison.

These preliminary findings support the intended adaptive
behavior of the proposed filtering method. However, they
do not establish an optimal filtering configuration or
generalizability beyond seed 0.

### Interpretation

Dynamic filtering reduced poison acceptance by 32.09% relative to
the unfiltered poisoned experiment.

Compared with static q = 5 and q = 10, dynamic filtering accepted
less poison but rejected more legitimate traffic. Compared with
static q = 20, dynamic filtering accepted more poison but rejected
less legitimate traffic.

The results demonstrate that filtering strength can be adjusted
using the incoming loss distribution without requiring ground-truth
labels or knowledge of the injected poison.

### Limitations

- The dynamic decision thresholds were developed and evaluated
  using the same random seed.
- The pretraining dataset contains only 615 windows.
- Legitimate changes in traffic distributions may trigger stronger
  filtering.
- Dynamic filtering has not been established as universally superior
  to static filtering.
- Final T1 and T2 were equal in both experiments.
- The held-out test dataset contains only 66 abnormal windows.

### Future Investigation

Future experiments should evaluate whether expanding the pretraining
dataset produces a more representative baseline loss distribution
and improves the trade-off between poisoning resistance and
legitimate traffic retention.

Additional random seeds should also be evaluated to determine
whether the observed filtering behavior generalizes beyond the
initial experimental configuration.
