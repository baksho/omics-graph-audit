# Results

All figures, tables and findings, experiment by experiment. The [README](../README.md#key-results) holds the short version, and the
[study design](DESIGN.md) explains the protocol.

## Contents

- [Findings](#findings)
- [Detailed results](#detailed-results)
  - [ROSMAP](#rosmap) · [BRCA](#brca) · [Tuning](#tuning) · [Calibration](#calibration)
  - [Feature-importance stability](#feature-importance-stability) · [Validation-selected checkpoint](#validation-selected-checkpoint)
  - [Paired tests: random graph vs no graph](#paired-tests-random-graph-vs-no-graph) · [MoGCN](#mogcn)

## Findings

All findings are for one fixed train/test split per dataset (5 initialisation seeds); read the [limitations](../README.md#limitations) before quoting them.

1. **ROSMAP reproduces, BRCA at last epoch does not.** Details in [MOGONET_REPRODUCTION.md](MOGONET_REPRODUCTION.md). The BRCA gap is mostly checkpoint
   choice: a test-selected checkpoint reaches the paper's numbers, a validation-selected one gets part of the way.
2. **On ROSMAP the graph adds nothing measurable.** Removing it (identity graph) changes F1 by +0.003 (95% CI -0.055 to +0.064).
   A degree-preserving random graph is worse (-0.064, CI -0.116 to -0.012). The direct paired test of random graph vs no graph agrees:
   F1 -0.067 [-0.108, -0.028], NLL +0.217 [+0.042, +0.382]. So on ROSMAP a wrong graph hurts and no graph is fine.
3. **On BRCA the real graph helps somewhat, and any graph helps calibration.** The real graph beats a random
   graph on macro-F1 (random minus original -0.063 [-0.118, -0.003]) and is ahead of no graph by +0.047 [-0.006, +0.097], which
   narrowly includes zero. With a validation-selected checkpoint the macro-F1 gap to no graph is clearer (no graph minus original
   -0.088 [-0.133, -0.046]). The random graph has *lower* NLL than no graph under both protocols (last epoch -0.527 [-0.927, -0.178];
   validation-selected -0.483 [-0.821, -0.152]), so part of the calibration benefit comes from having any graph at all; the real graph adds a
   further gain (random minus original NLL +0.451 [+0.249, +0.653]).
4. **A plain MLP on the concatenated BRCA features beats MOGONET's last epoch, but not if the MLP is CV-tuned.** The fixed-setting MLP reaches macro-F1
   0.801 vs 0.713 (paired difference +0.088 [+0.037, +0.141]); logistic regression on view 1 alone gives +0.090 [+0.037, +0.149]. The
   MLP whose settings were chosen by cross-validation inside the training set scores 0.749 (+0.037 [-0.026, +0.101]), i.e. lower on the test set than
   the fixed one and not distinguishable from MOGONET. Cross-validation on 612 patients picks settings noisily, so "the MLP beats MOGONET on BRCA" is
   true for one reasonable setting and not established in general. On ROSMAP the non-graph models, tuned or not, are within about 4 F1 points of MOGONET (differences all inside the CIs).
5. **Calibration.** MOGONET is worse calibrated than logistic regression or an MLP on both datasets. The real graph helps calibration
   on BRCA relative to MOGONET's own no-graph ablation (NLL 0.662 with graph vs 1.640 without), so under the primary
   protocol the graph's value on BRCA shows up mostly in calibration.
6. **MoGCN, a different patient-graph GNN: its default-settings result was misleading, and tuned it is level with MOGONET on BRCA.**
   At default settings it was far behind on BRCA (macro-F1 0.495 vs 0.713). After tuning on training data only (edge threshold, hidden size,
   weight decay, epoch cap) it reaches 0.734, a difference to MOGONET of +0.021 [-0.035, +0.083]. On ROSMAP tuning does not help: tuned
   F1 0.722 vs MOGONET 0.812 (-0.090 [-0.181, -0.008]); there the CV picks a threshold that leaves each patient with essentially only itself
   as a neighbour, so the tuned MoGCN is close to an ordinary network without a graph. Caution: MOGONET itself was **not** tuned (only its graph-density sweep),
   so this comparison favours the tuned models.
7. **Feature-importance stability.** On both datasets MOGONET's zero-out importance is much less stable under training resampling than
   logistic-regression coefficients or even a plain ANOVA ranking, though above chance. On BRCA it is far less stable than on ROSMAP (top-30
   Jaccard 0.07 for the F1-drop ranking vs 0.25 on ROSMAP); the stability replicate models there score only 0.61-0.71 test macro-F1, so those importances are noisy.

![Paired differences to MOGONET](../results/figures/fig_forest.png)

*Figure 2. Paired difference in the primary metric (ROSMAP F1, BRCA macro-F1) to MOGONET with its original graph, last-epoch
models, with 95% patient-bootstrap CIs. Left of the dashed line = worse than MOGONET. ROSMAP and BRCA 5 seeds throughout. "Tuned" rows use settings chosen by cross-validation inside the training set; MOGONET is untuned.*

![Reliability diagrams](../results/figures/fig_reliability.png)

*Figure 3. Reliability diagrams (test set, seeds pooled, bins with at least 15 predictions). Points on the dashed diagonal are
perfectly calibrated; legend gives mean NLL.*



## Detailed results

Every number below comes from a file in [`results/`](../results/); each section names its source file. Δ is the paired difference to MOGONET original, with a 95% patient-bootstrap CI. Step numbers are explained in the [study pipeline](DESIGN.md#2-study-pipeline).

### ROSMAP

Primary metric F1, 106 test patients, 5 seeds. Source: [`step3_main_results_rosmap.txt`](../results/step3_main_results_rosmap.txt).

| method | seeds | F1 [95% CI] | AUC | ΔF1 vs original [CI] |
|---|---|---|---|---|
| MOGONET original | 5 | 0.812 [0.733, 0.875] | 0.882 | - |
| MOGONET, no graph (identity) | 5 | 0.815 [0.737, 0.880] | 0.865 | +0.003 [-0.055, +0.064] |
| MOGONET, random graph | 5 | 0.748 [0.671, 0.814] | 0.834 | -0.064 [-0.116, -0.012] |
| MOGONET, cross-view graph | 5 | 0.775 [0.691, 0.847] | 0.866 | -0.037 [-0.112, +0.039] |
| MOGONET k=5 / 10 / 20 | 5 | 0.761 / 0.795 / 0.739 | 0.840 / 0.848 / 0.832 | -0.051 / -0.017 / -0.073 [k20: -0.149, -0.005] |
| LR, concatenated | 1 | 0.815 [0.725, 0.889] | 0.894 | +0.003 [-0.069, +0.071] |
| LR, late fusion | 1 | 0.833 [0.747, 0.901] | 0.915 | +0.022 [-0.035, +0.074] |
| Random forest | 5 | 0.825 [0.745, 0.891] | 0.889 | +0.014 [-0.062, +0.090] |
| XGBoost | 5 | 0.779 [0.686, 0.853] | 0.872 | -0.033 [-0.115, +0.043] |
| MLP | 5 | 0.772 [0.691, 0.836] | 0.873 | -0.039 [-0.112, +0.030] |
| Random forest, tuned | 5 | 0.825 [0.746, 0.888] | 0.894 | +0.013 [-0.066, +0.092] |
| XGBoost, tuned | 5 | 0.796 [0.717, 0.860] | 0.885 | -0.015 [-0.090, +0.052] |
| MLP, tuned | 5 | 0.792 [0.711, 0.857] | 0.880 | -0.020 [-0.089, +0.045] |
| MoGCN (default settings) | 5 | 0.730 [0.628, 0.812] | 0.813 | -0.082 [-0.182, +0.012] |
| MoGCN, tuned | 5 | 0.722 [0.631, 0.798] | 0.820 | -0.090 [-0.181, -0.008] |

With 106 test patients, differences below roughly 5-7 F1 points cannot be resolved.

### BRCA

Primary metric macro-F1, 263 test patients, 5 seeds. Source: [`step3_main_results_brca.txt`](../results/step3_main_results_brca.txt).

| method | seeds | accuracy | macro-F1 [95% CI] | Δ macro-F1 vs original [CI] |
|---|---|---|---|---|
| MOGONET original | 5 | 0.795 | 0.713 [0.646, 0.766] | - |
| MOGONET, no graph | 5 | 0.748 | 0.666 [0.596, 0.722] | -0.047 [-0.097, +0.006] |
| MOGONET, random graph | 5 | 0.754 | 0.650 [0.599, 0.690] | -0.063 [-0.118, -0.003] |
| MOGONET, cross-view graph | 5 | 0.783 | 0.682 [0.616, 0.736] | -0.030 [-0.082, +0.014] |
| MOGONET k=2 / 5 / 20 | 5 | 0.769 / 0.754 / 0.779 | 0.684 / 0.649 / 0.703 | -0.029 / -0.063 [-0.105, -0.026] / -0.009 |
| LR, concatenated | 1 | 0.814 | 0.767 [0.692, 0.825] | +0.055 [-0.009, +0.116] |
| LR, concatenated, balanced | 1 | 0.833 | 0.799 [0.735, 0.851] | +0.086 [+0.023, +0.155] |
| LR, view 1 only | 1 | 0.833 | 0.803 [0.739, 0.857] | +0.090 [+0.037, +0.149] |
| Random forest, balanced | 5 | 0.807 | 0.760 [0.694, 0.812] | +0.048 [-0.010, +0.108] |
| XGBoost | 5 | 0.791 | 0.720 [0.650, 0.776] | +0.008 [-0.052, +0.073] |
| MLP | 5 | 0.849 | 0.801 [0.742, 0.850] | +0.088 [+0.037, +0.141] |
| Random forest, tuned | 5 | 0.774 | 0.707 [0.635, 0.765] | -0.006 [-0.067, +0.056] |
| XGBoost, tuned | 5 | 0.789 | 0.720 [0.653, 0.776] | +0.008 [-0.050, +0.068] |
| MLP, tuned | 5 | 0.795 | 0.749 [0.687, 0.800] | +0.037 [-0.026, +0.101] |
| MoGCN (default settings) | 5 | 0.701 | 0.495 [0.445, 0.538] | -0.218 [-0.281, -0.150] |
| MoGCN, 1000-epoch cap (sensitivity) | 5 | 0.745 | 0.584 [0.519, 0.642] | -0.129 [-0.201, -0.055] |
| MoGCN, tuned | 5 | 0.773 | 0.734 [0.668, 0.789] | +0.021 [-0.035, +0.083] |

The 5-seed last-epoch MOGONET reproduction (see [MOGONET_REPRODUCTION.md](MOGONET_REPRODUCTION.md)) is 0.795 accuracy / 0.713 macro-F1, identical to the original row above. The "random forest"
row without "balanced" (macro-F1 0.645) is in [`step3_main_results_brca.txt`](../results/step3_main_results_brca.txt); the tuned random forest did not search over class weighting.

### Tuning

Sources: [`step6_tuning_*`](../results/) (grids searched, CV scores and chosen settings), tuned test results in the two tables above.

What was searched and what the 5-fold CV chose:

| model | grid | ROSMAP choice | BRCA choice |
|---|---|---|---|
| Random forest | depth {None, 8}, max features {sqrt, 0.1}, min leaf {1, 3} | depth 8, 0.1, leaf 1 | depth 8, 0.1, leaf 3 |
| XGBoost | depth {2, 3, 4}, learning rate {0.05, 0.1}, column sample {0.3, 1.0} | depth 4, 0.1, 0.3 | depth 4, 0.05, 0.3 |
| MLP | hidden {(100), (200,100), (512,128)}, alpha {1e-3, 1e-2, 1e-1}, early stopping {no, yes} | (100), 1e-2, no | (100), 1e-2, no |
| MoGCN | edge threshold {0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.01}, hidden {64, 128}, weight decay {0.01, 0.001}, epoch cap {150, 1000} (56 configurations; MoGCN's own defaults are one of them) | 0.01, 64, 0.01, 1000 | 0.003, 128, 0.001, 1000 |

- The untuned settings are inside every grid, but the grids are small. CV scores are noisy at 245 (ROSMAP) and 612 (BRCA) training patients: the
  CV-chosen BRCA MLP (CV macro-F1 0.724) scored 0.749 on the test set, below the fixed-setting MLP (0.801), so "tuned" does not guarantee a better test result.
- MoGCN's default settings had CV macro-F1 0.445 on BRCA against 0.704 for the chosen configuration, which explains the large change in
  its BRCA test result. On ROSMAP the chosen threshold (0.01) leaves about one non-zero entry per patient (1.0 on average) in the row-normalised
  adjacency, so the tuned model there is essentially an ordinary network without a graph; it was not separately inspected which entry that is.
- The MoGCN grid was first run with 5 thresholds on ROSMAP; after it turned out that 0.002 gave a fully connected graph and 0.005 a nearly empty one, 0.003 and 0.004 were added to the grid
  and ran both datasets with the 56-configuration grid reported here. The ROSMAP choice did not change; BRCA was only run with the final grid.
- The autoencoder and the SNF graph use all patients' features including test patients (no labels), as in MoGCN itself; in CV the GCN sees
  labels of the fold-training patients only.

### Calibration

Test set, last epoch; lower NLL is better. Sources: [`step4_calibration_rosmap.txt`](../results/step4_calibration_rosmap.txt), [`step4_calibration_brca.txt`](../results/step4_calibration_brca.txt).

| method | ROSMAP NLL | ROSMAP ECE | BRCA NLL | BRCA ECE |
|---|---|---|---|---|
| MOGONET original | 0.768 | 0.151 | 0.662 | 0.122 |
| MOGONET, no graph | 0.888 | 0.166 | 1.640 | 0.205 |
| MOGONET, random graph | 1.106 | 0.204 | 1.113 | 0.178 |
| LR, concatenated | 0.419 | 0.104 | 0.514 | 0.084 |
| MLP | 0.491 | 0.094 | 0.458 | 0.087 |
| MLP, tuned | 0.472 | 0.076 | 0.511 | 0.062 |
| MoGCN (default settings) | 0.565 | 0.128 | 0.678 | 0.122 |
| MoGCN, tuned | 0.585 | 0.110 | 0.563 | 0.064 |

Paired NLL differences to MOGONET original: ROSMAP random graph +0.337 [+0.113, +0.553]; LR -0.349 [-0.640, -0.074].
BRCA no graph +0.978 [+0.641, +1.364]; random graph +0.451 [+0.249, +0.653]; MLP -0.204 [-0.365, -0.055]; tuned MoGCN -0.099 [-0.265, +0.054].
ECE with 10 bins is noisy and biased upward at this size: a perfectly calibrated binary model at n=106 has ECE about 0.06 (simulation),
so NLL and Brier are the primary calibration metrics.

### Feature-importance stability

Five training subsamples of 80%; importance computed on the test set. Sources: [`step4_feature_stability_rosmap.txt`](../results/step4_feature_stability_rosmap.txt), [`step4_feature_stability_brca.txt`](../results/step4_feature_stability_brca.txt).

ROSMAP (600 features):

| ranking | top-30 Jaccard | Spearman (all 600) | features in top 30 in >=3 of 5 runs |
|---|---|---|---|
| MOGONET original, drop in test F1 (upstream method) | 0.252 | 0.389 | 20 |
| MOGONET original, drop in test NLL | 0.200 | 0.396 | 17 |
| MOGONET no graph, drop in test F1 | 0.210 | 0.358 | 19 |
| Logistic regression, abs. coefficients | 0.477 | 0.655 | 28 |
| Random forest, Gini | 0.231 | 0.461 | 20 |
| Univariate ANOVA F | 0.417 | 0.868 | 24 |

BRCA (2503 features: 1000 + 1000 + 503):

| ranking | top-30 Jaccard | Spearman (all 2503) | features in top 30 in >=3 of 5 runs |
|---|---|---|---|
| MOGONET original, drop in test F1 (upstream method) | 0.072 | 0.115 | 5 |
| MOGONET original, drop in test NLL | 0.127 | 0.416 | 13 |
| MOGONET no graph, drop in test F1 | 0.034 | 0.025 | 0 |
| MOGONET no graph, drop in test NLL | 0.088 | 0.084 | 8 |
| Logistic regression, abs. coefficients | 0.393 | 0.822 | 24 |
| Random forest, Gini | 0.435 | 0.571 | 26 |
| Univariate ANOVA F | 0.577 | 0.964 | 28 |

Chance level for top-30 Jaccard is 0.026 on ROSMAP and 0.006 on BRCA. The importance code reproduces upstream's F1-drop values exactly on the authors' model.
On BRCA the reference rankings are again far more stable than MOGONET's. MOGONET's F1-drop ranking agrees with itself about 12 times more than
chance (0.072 vs 0.006), which is still low in absolute terms: only 5 features recur in the top 30 in 3 of 5 runs, and none for the no-graph model. The BRCA replicate models have test macro-F1 between 0.61 and 0.71
(original graph 0.63-0.71, no graph 0.61-0.68), so part of the instability is that the replicates are different, mediocre models. The top-30 of MOGONET pools the three views with
the upstream dimension scaling, which the reference rankings do not use.

### Validation-selected checkpoint

Here the shipped training set is split 80/20 (stratified); the model trains on the 80% and the checkpoint (checked every 10 epochs) is
the one with the best validation F1 (ROSMAP) or macro-F1 (BRCA), earliest on ties. Test labels are never used for selection. "Last"
is the last epoch of the same 80% runs, so the checkpoint effect is separated from the effect of training on less data. ROSMAP and BRCA 5
seeds. Full tables with CIs: [ROSMAP](../results/step5_validation_selected_checkpoint_rosmap.txt), [BRCA](../results/step5_validation_selected_checkpoint_brca.txt).

| | ROSMAP F1 (sel) | ROSMAP F1 (last) | BRCA macro-F1 (sel) | BRCA macro-F1 (last) |
|---|---|---|---|---|
| MOGONET original | 0.767 | 0.729 | 0.759 | 0.675 |
| no graph (identity) | 0.804 | 0.786 | 0.671 | 0.645 |
| random graph | 0.746 | 0.721 | 0.684 | 0.645 |
| cross-view graph | 0.768 | 0.730 | 0.743 | 0.694 |
| k = 2 (BRCA only) | - | - | 0.694 | 0.643 |
| k = 5 | 0.742 | 0.750 | 0.740 | 0.664 |
| k = 10 (ROSMAP only) | 0.734 | 0.739 | - | - |
| k = 20 | 0.721 | 0.704 | 0.694 | 0.662 |

Paired differences with the validation-selected checkpoint (95% CI):

| comparison | ROSMAP F1 | ROSMAP NLL | BRCA macro-F1 | BRCA NLL |
|---|---|---|---|---|
| no graph - original | +0.037 [-0.005, +0.083] | +0.010 [-0.153, +0.181] | -0.088 [-0.133, -0.046] | +0.889 [+0.611, +1.212] |
| random - original | -0.021 [-0.063, +0.020] | +0.107 [-0.039, +0.266] | -0.074 [-0.114, -0.035] | +0.406 [+0.237, +0.614] |
| random - no graph | -0.058 [-0.106, -0.015] | +0.098 [-0.063, +0.266] | +0.014 [-0.031, +0.060] | -0.483 [-0.821, -0.152] |

What changes with a validation-selected checkpoint:

- **ROSMAP**: still no sign that the graph helps. The no-graph model is nominally the best (F1 0.804), and a random graph is worse than no graph.
- **BRCA**: the real graph helps. With validation selection, MOGONET with its graph beats the no-graph ablation on macro-F1
  (+0.088 [+0.046, +0.133]) and on NLL, and beats the random graph (+0.074 [+0.035, +0.114]). At the last epoch the macro-F1
  difference to no graph is smaller and its CI includes zero (+0.047 [-0.006, +0.097] in the primary protocol, +0.030 [-0.009, +0.070] on the 80% runs). A random graph
  is no better than no graph on macro-F1 (+0.014 [-0.031, +0.060]), so the accuracy gain is an effect of the informative graph. The random graph does have much lower NLL than no
  graph (-0.483 [-0.821, -0.152]), so calibration partly benefits from having any graph.
- Training on 80% of the training patients costs accuracy compared with the primary protocol, so these numbers are not directly comparable to the
  non-graph baselines, which were fitted on the full training set.
- The selected epochs vary widely between seeds (for example 120 to 2280 on ROSMAP original), which shows how flat and noisy the validation
  curves are with 49 (ROSMAP) validation patients.

The other baselines (logistic regression, random forest, XGBoost, sklearn MLP) have no checkpoint choice: each is fitted once with fixed
hyper-parameters (or, for logistic regression, a regularisation strength picked by cross-validation inside the training set), so there is
no epoch to select and this secondary protocol does not apply to them. They are therefore reported only under the primary protocol.

### Paired tests: random graph vs no graph

| dataset | comparison | primary metric | NLL |
|---|---|---|---|
| ROSMAP | random - no graph | F1 -0.067 [-0.108, -0.028] | +0.217 [+0.042, +0.382] |
| ROSMAP | original - no graph | F1 -0.003 [-0.064, +0.055] | -0.120 [-0.349, +0.101] |
| ROSMAP | random - original | F1 -0.064 [-0.116, -0.012] | +0.337 [+0.113, +0.553] |
| BRCA | random - no graph | macro-F1 -0.016 [-0.064, +0.035] | -0.527 [-0.927, -0.178] |
| BRCA | original - no graph | macro-F1 +0.047 [-0.006, +0.097] | -0.978 [-1.364, -0.641] |
| BRCA | random - original | macro-F1 -0.063 [-0.118, -0.003] | +0.451 [+0.249, +0.653] |

Source: [`step5_random_vs_no_graph_paired_tests.txt`](../results/step5_random_vs_no_graph_paired_tests.txt). Same patient resamples for both methods; seeds present for both.

### MoGCN

Sources: [`mogcn_*.json`](../results/) (default settings and 1000-epoch sensitivity run), [`mogcn_tuned_*.json`](../results/) and [`step6_tuning_*_mogcn.txt`](../results/) (tuned).

[MoGCN](https://doi.org/10.3389/fgene.2022.806842) (Li et al., Front. Genet. 2022; code at github.com/Lifoof/MoGCN, commit b44c268, MIT) is a
different patient-graph design: an autoencoder compresses the three views to 100 dimensions, a similarity-network-fusion (SNF) graph
connects patients, and a 2-layer GCN classifies. `src/mogcn_compare.py` imports MoGCN's own autoencoder and GCN classes and uses its
default settings (test labels never used). Differences from running its command-line scripts: the glue code is
re-implemented (those scripts write files with Windows-style paths), and `snfpy` (LGPL-3.0, fetched, not vendored) is imported from source with a one-line scikit-learn
compatibility shim. The autoencoder and SNF graph use the features of all patients including test patients (no labels), as MoGCN itself does.
At default settings its edge threshold leaves very sparse graphs here: about 1.3 neighbours per patient on ROSMAP and 7 on BRCA, and BRCA training stopped at or just
before the 150-epoch cap (best epochs 142-149 over 5 seeds). The "tuned" row is the configuration chosen by CV inside the training set (see Tuning above):
it uses 31 neighbours per patient on BRCA (threshold 0.003), a larger hidden layer, weaker weight decay and up to 1000 epochs (best epochs 137-247). So the
large default-settings gap on BRCA (-0.218) was mostly an artefact of default settings that do not suit this data, not a property of the SNF graph idea. MOGONET itself was not tuned in
this study, so the tuned-MoGCN result is, if anything, a comparison against a handicapped MOGONET.
