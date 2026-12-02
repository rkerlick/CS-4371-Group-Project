# Research Extensions

**Student Researcher:** Jalen Stewart

## Overview

This research explores potential improvements to the filtering defense implemented in our Adaptive NAD project. The existing low-loss filtering method uses a fixed percentile (q) to determine filtering strength throughout the adaptation process.

Although increasing filtering strength can reduce the acceptance of poisoned samples, it can also cause legitimate network traffic to be rejected. This motivates an investigation into whether filtering strength can be adjusted dynamically based on the distribution of incoming sample losses.

## Research Question

Can dynamically adjusting filtering strength improve poisoning resistance while minimizing the rejection of legitimate network traffic?

## Hypothesis

A dynamic filtering method that increases filtering strength when suspicious concentrations of low-loss samples are detected and decreases filtering strength under less suspicious conditions may provide a better balance between poisoning resistance and legitimate traffic retention than a fixed filtering strength.

## Research Objectives

- Establish a baseline using losses collected from the pretrained model.
- Compare loss distributions between clean and poisoned adaptation streams.
- Develop a method for dynamically adjusting filtering strength.
- Evaluate dynamic filtering against existing static filtering methods.
- Investigate whether increasing the amount of pretraining data improves the effectiveness of dynamic filtering.

## Research Documentation

The `dynamic_filtering/` directory contains the experimental data, diagnostic code, methodology, and results associated with this investigation.

## Research Progress

### Phase 1: Dynamic Filtering

Status: Implemented and initially evaluated.

A dynamic low-loss filtering method was developed to adjust
filtering strength based on the concentration of unusually
low losses in incoming adaptation batches.

The initial experiments demonstrated:

- Weak filtering in 14 of 17 clean adaptation batches.
- Moderate or strong filtering in all 16 batches containing
  injected poison.
- A reduction in poison acceptance from 87.36% to 59.33%
  compared with unfiltered adaptation.
- Lower legitimate traffic rejection than static q = 20,
  while accepting less poison than static q = 5 and q = 10.

These results demonstrate an alternative trade-off between
poisoning resistance and legitimate traffic retention.
Further validation is necessary to establish generalizability.

### Phase 2: Expanded Pretraining

Status: Proposed investigation.

The next phase will investigate whether increasing the
pretraining dataset size improves baseline calibration
and dynamic filtering performance.

### Research Documentation

- [Methodology](dynamic_filtering/methodology.md)
- [Experimental Results](dynamic_filtering/results.md)
- [Clean Baseline Data](dynamic_filtering/baseline_clean.csv)
- [Poisoned Baseline Data](dynamic_filtering/baseline_poisoned.csv)
- [Baseline Diagnostics](dynamic_filtering/baseline_diagnostics.py)
