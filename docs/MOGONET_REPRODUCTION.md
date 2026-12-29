# Reproducing MOGONET on its shipped data

This is step 2 of the [study pipeline](DESIGN.md#2-study-pipeline): before changing anything, check that the published MOGONET results can be rebuilt.

Protocol: upstream MOGONET code (pinned version in [`third_party/mogonet/UPSTREAM.md`](../third_party/mogonet/UPSTREAM.md), with one NumPy-compatibility patch in `utils.py`), upstream hyper-parameters from
`main_mogonet.py`, the shipped single train/test split, seeds 0-4, metrics at the LAST epoch (2500). Upstream has
no validation split and no model selection, so the last epoch is what it evaluates.

| dataset | paper | author-shipped models on shipped split | this repro, last epoch, 5 seeds (mean ± SD) |
|---|---|---|---|
| ROSMAP ACC / F1 / AUC | 0.815 / 0.821 / 0.874 | 0.838 / 0.833 / 0.885 | 0.815 ± 0.036 / 0.812 ± 0.038 / 0.882 ± 0.019 |
| BRCA ACC / F1w / F1m | 0.829 / 0.825 / 0.774 | 0.823 / 0.815 / 0.778 | 0.795 ± 0.016 / 0.780 ± 0.021 / 0.713 ± 0.026 |

**ROSMAP reproduces. BRCA does not, at last epoch:** accuracy is about 0.03 and macro-F1 about 0.06 below the paper.
BRCA is kept in the study as a finding, not dropped.

## Diagnosis of the BRCA gap

- The shipped split is fine: the author-shipped models reach the paper's numbers on it (train accuracy about 0.86,
  so they are not overfit).
- Re-running with per-epoch logging gave identical last-epoch numbers (the runs are deterministic).
- Test metrics fluctuate by about ±0.01-0.02 accuracy from epoch to epoch (BRCA 0.011 acc / 0.021 macro-F1; ROSMAP 0.020 / 0.023).
- BRCA, TEST-selected best epoch (a diagnostic only, 3 seeds): acc 0.844 ± 0.017, macro-F1 0.793 ± 0.031. That reaches the
  paper's numbers, so most of the gap is checkpoint choice. It is **not verified** that the authors selected on the test set.
- Validation-based selection (80/20 split of the shipped train set, 5 seeds), BRCA: last epoch 0.764 ± 0.024 / macro-F1
  0.675 ± 0.033; validation-selected checkpoint 0.817 ± 0.022 / macro-F1 0.759 ± 0.027; test-oracle 0.831 / 0.789.
- Validation-based selection, ROSMAP: last epoch 0.738 ± 0.023; validation-selected 0.758 ± 0.037. The 20% of data lost
  outweighs the selection gain there (test-oracle 0.832).
- Continuing training from an author checkpoint dropped test accuracy 0.833 -> 0.768 after one step, then 0.787-0.814.
  A fresh Adam state is a possible confound, so this is weak evidence.

## Decision for the rest of the study

- Primary protocol: last epoch, full shipped train set.
- Secondary: validation-selected checkpoint (80/20 split).
- Test-oracle is a labelled diagnostic and never a headline number.
