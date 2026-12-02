# Dynamic Filtering Methodology

## 1. Objective

The purpose of this experiment is to determine whether the distribution of incoming sample losses can be used to dynamically adjust filtering strength during model adaptation.

## 2. Experimental Configuration

Both baseline experiments used the following configuration:

- Dataset: CIC-Darknet2020
- Pretraining samples: 615
- Window size: 30
- Step size: 1
- Batch size: 6400
- Adaptation batches: 17
- Random seed: 0
- Existing pretrained model checkpoint
- Filtering: Disabled

Two adaptation conditions were evaluated:

| Condition | Poisoning Rate | Alpha |
|---|---:|---:|
| Clean | 0% | N/A |
| Disguised poisoning | 10% | 0.5 |

## 3. Baseline Establishment

After loading the pretrained model, losses were calculated for all 615 pretraining samples. The 5th, 10th, 15th, 20th, and 25th percentiles of these losses were calculated to establish fixed baseline cutoffs for each run.

| Percentile | Clean Cutoff | Poisoned Cutoff |
|---|---:|---:|
| P5 | 51.9781 | 51.3249 |
| P10 | 59.4759 | 59.8376 |
| P15 | 65.8299 | 65.8251 |
| P20 | 70.7657 | 71.1874 |
| P25 | 75.7317 | 76.3062 |

## 4. Data Collection

For each adaptation batch, the percentage of samples with losses below each baseline cutoff was calculated.

Percentage below cutoff = (Number of samples below cutoff / Total batch samples) × 100

These measurements were collected before filtering and pseudo-label assignment.

The diagnostic code was organized into `baseline_diagnostics.py` to automate data collection and CSV generation.

## 5. Reproduction Instructions

From the project root, execute the following commands.

Clean experiment:

`.\run.bat --filter none --poison-rate 0 --reuse-pretrain --seed 0 --run-name dynamic_percentile_clean`

Poisoned experiment:

`.\run.bat --filter none --poison-rate 0.1 --alpha 0.5 --reuse-pretrain --seed 0 --run-name dynamic_percentile_poisoned`

The diagnostic code automatically exports the measurements to:

- `baseline_clean.csv`
- `baseline_poisoned.csv`

Each file contains 17 adaptation batch records.

## 6. Verification

Both experiments were repeated after moving the diagnostic calculations into a separate Python class. The baseline cutoffs, batch measurements, final evaluation metrics, and poison acceptance counts matched the previous runs.

Both generated CSV files were checked for the expected number of data rows.

## 7. Current Limitations

- The baseline experiments use a single random seed.
- The pretraining dataset contains only 615 sample windows.
- The baseline cutoffs differ slightly between the two experiments despite using the same pretrained checkpoint.
- Legitimate changes in network traffic may also produce changes in loss distributions.
- The collected measurements are exploratory and do not independently establish the effectiveness of dynamic filtering.


## Dynamic Filtering Implementation

The dynamic filtering method extends the existing LowLossFilter
class without replacing the original static filtering methods.

### Calibration

Following pretraining, the fifth percentile (P5) of the
pretraining loss distribution is calculated and stored as a
fixed baseline cutoff.

For each incoming adaptation batch, the percentage of samples
with losses below this baseline cutoff is calculated.

### Filtering Strength Selection

| P5 Concentration | Selected q | Filtering Strength |
|---|---:|---|
| Below 0.15% | 5 | Weak |
| 0.15% to below 0.25% | 10 | Moderate |
| 0.25% or above | 20 | Strong |

These decision thresholds were selected empirically using
the initial seed-0 baseline experiments.

The selected q determines the percentile used to calculate
the existing rolling low-loss filtering cutoff.

The fixed P5 baseline determines filtering strength, while
the rolling reference determines which samples are rejected.

### Implementation Files

- `Original Code/dynamic_filter.py`: Implements calibration
  and dynamic q selection.
- `Original Code/filter.py`: Registers the dynamic filtering mode.
- `Original Code/main.py`: Integrates dynamic filtering into
  the existing adaptation process and records experimental results.
- `research/dynamic_filtering/baseline_diagnostics.py`:
  Collects baseline loss distribution measurements.

### Experiment Commands

Run from the repository root.

Clean experiment:

    .\run.bat --filter dynamic --poison-rate 0 --reuse-pretrain --seed 0 --run-name dynamic_filter_clean

Poisoned experiment:

    .\run.bat --filter dynamic --poison-rate 0.1 --alpha 0.5 --reuse-pretrain --seed 0 --run-name dynamic_filter_poisoned

### Verification

Both experiments completed successfully across 17 adaptation
batches each.

The JSON results record the selected q, P5 concentration,
filtering cutoff, poison acceptance, and legitimate traffic
rejection for each batch.

All 34 recorded q selections were checked against the
proposed decision rules.

Ground-truth labels and poison masks are used for performance
measurement, not for selecting the dynamic filtering strength.

The existing static filtering modes remain available.
