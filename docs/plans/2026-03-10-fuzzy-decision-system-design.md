# Fuzzy Decision System Design — Experiment 3

**Date:** 2026-03-10

## Architecture

Mamdani-type Fuzzy Inference System mapping VLM outputs to clinical assessment categories.

### Inputs
1. **Malignancy confidence** (0.0-1.0) — BiomedCLIP softmax probability for malignant class
2. **Benign confidence** (0.0-1.0) — softmax probability for benign class
3. **Prediction entropy** (0.0-1.0) — normalized Shannon entropy of probability distribution

### Output
- **Clinical suspicion score** (0.0-1.0) mapping to BI-RADS-like categories:
  - 0.0-0.2: Likely benign (BI-RADS 2)
  - 0.2-0.4: Probably benign (BI-RADS 3)
  - 0.4-0.6: Indeterminate (BI-RADS 4a)
  - 0.6-0.8: Suspicious (BI-RADS 4b/c)
  - 0.8-1.0: Highly suspicious (BI-RADS 5)

## Membership Functions

All inputs use Low/Medium/High (trapezoidal + triangular):
- Low: (0, 0, 0.2, 0.4)
- Medium: (0.2, 0.5, 0.8)
- High: (0.6, 0.8, 1.0, 1.0)

Output uses 5 categories (likely_benign, probably_benign, indeterminate, suspicious, highly_suspicious).

## Rule Base (9 core rules)

1. malignancy=High AND entropy=Low → highly_suspicious
2. malignancy=High AND entropy=Medium → suspicious
3. malignancy=High AND entropy=High → indeterminate
4. malignancy=Medium AND entropy=Low → suspicious
5. malignancy=Medium AND entropy=Medium → indeterminate
6. malignancy=Medium AND entropy=High → probably_benign
7. malignancy=Low AND benign=High AND entropy=Low → likely_benign
8. malignancy=Low AND entropy=Medium → probably_benign
9. malignancy=Low AND entropy=High → indeterminate

## Evaluation

1. **Clinical alignment**: % predictions in correct BI-RADS range per ground truth class
2. **Comparison with argmax**: how many misclassifications get flagged as "indeterminate"
3. **Ablation**: all 3 inputs vs malignancy+entropy vs malignancy only
