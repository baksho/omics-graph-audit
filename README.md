# A Controlled Audit of patient-similarity-graph GNNs for Multi-Omics Classification

Doctors can measure thousands of things about a patient's cells (which genes are switched on, which chemical tags sit on the DNA,
how much of each protein there is). Each kind of measurement is called an "omics" view. A computer can learn to tell sick patients
from healthy ones, or one cancer type from another, using these numbers.

A popular recent idea says: *don't look at each patient alone. Draw a map where patients who look alike are connected by lines, and
let the computer learn along those lines, because a patient's neighbours should tell you something about them.* Such a map is a
graph, and a computer model that learns on it is a graph neural network (GNN). A well-known model that does this is called MOGONET.

This project asks a simple, fair question: **is the map actually doing the work?** To find out we take MOGONET and:

1. rebuild its published results (to make sure we are testing the real thing),
2. keep everything the same but erase the map, scramble it, or redraw it differently, and see what happens,
3. compare it with ordinary models that never use a map,
4. check whether it is honest about how sure it is (calibration), and whether the genes it calls important stay the same when it is
   trained again on slightly different patients,
5. try a second map-based model (MoGCN) as a cross-check, and give MoGCN and the ordinary models a fair chance by tuning them.

Short answer on these two datasets: on the Alzheimer's data the map does not help. On the cancer-subtype data a real map helps a
little (it clearly beats a scrambled map, and it makes the model's confidence much more trustworthy), but a plain neural network with
no map is as good or better, and a tuned second map-based model ends up level with MOGONET. The details and all caveats are below.

## Technical summary

A controlled audit of patient-similarity-graph GNNs for multi-omics classification, built around
[MOGONET](https://doi.org/10.1038/s41467-021-23774-w) (Wang et al., Nat Commun 2021) and run on the two datasets that its
repository ships (ROSMAP: Alzheimer's vs control; BRCA: 5 PAM50 subtypes). Each dataset has three omics views.

**Question.** If you keep MOGONET's architecture and training loop but remove the graph, scramble it or change it,
how much of the performance is the graph? Do simple non-graph models on the same features match it? Is it better
calibrated, and are its important features stable?

![Study design](docs/figures/fig_architecture.png)

*Figure 1. MOGONET builds one patient-similarity graph per omics view and runs a graph network on each. The audit changes only the
graph (top row), compares against non-graph models on the same features (green), and checks calibration and feature stability.*

## Findings (single shipped split; read the caveats)

1. **ROSMAP reproduces, BRCA at last epoch does not.** Details in `docs/REPRO_NOTES.md`. The BRCA gap is mostly checkpoint
   choice: a test-selected checkpoint reaches the paper's numbers, a validation-selected one gets part of the way.
2. **On ROSMAP the graph adds nothing measurable.** Removing it (identity graph) changes F1 by +0.003 (95% CI -0.055 to +0.064).
   A degree-preserving random graph is worse (-0.064, CI -0.116 to -0.012). The direct paired test of random graph vs no graph agrees:
   F1 -0.067 [-0.108, -0.028], NLL +0.217 [+0.042, +0.382]. So on ROSMAP a wrong graph hurts and no graph is fine.
3. **On BRCA the real graph helps somewhat, and any graph helps calibration.** With 5 seeds (this was 3 seeds before), the real graph beats a random
   graph on macro-F1 (random minus original -0.063 [-0.118, -0.003]) and is ahead of no graph by +0.047 [-0.006, +0.097], which
   narrowly includes zero. With a validation-selected checkpoint the macro-F1 gap to no graph is clearer (no graph minus original
   -0.088 [-0.133, -0.046]). The random graph has *lower* NLL than no graph under both protocols (last epoch -0.527 [-0.927, -0.178];
   validation-selected -0.483 [-0.821, -0.152]), so part of the calibration benefit comes from having any graph at all; the real graph adds a
   further gain (random minus original NLL +0.451 [+0.249, +0.653]). **Correction to the earlier 3-seed version of this README:** it said the
   random-graph calibration advantage did not hold under validation-selected checkpoints (-0.029 [-0.336, +0.270]); with 5 seeds it does.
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

![Paired differences to MOGONET](docs/figures/fig_forest.png)

*Figure 2. Paired difference in the primary metric (ROSMAP F1, BRCA macro-F1) to MOGONET with its original graph, last-epoch
models, with 95% patient-bootstrap CIs. Left of the dashed line = worse than MOGONET. ROSMAP and BRCA 5 seeds throughout. "Tuned" rows use settings chosen by cross-validation inside the training set; MOGONET is untuned.*

![Reliability diagrams](docs/figures/fig_reliability.png)

*Figure 3. Reliability diagrams (test set, seeds pooled, bins with at least 15 predictions). Points on the dashed diagonal are
perfectly calibrated; legend gives mean NLL.*

## Protocol

- Data: the shipped single split, with features already selected (ANOVA on train). Re-splitting would leak labels through that
  selection, so the split is kept. Test sets: ROSMAP 106 patients, BRCA 263.
- Primary result = last-epoch model on the full shipped training set, test metrics, averaged over seeds (5 on both datasets; logistic regression is deterministic, 1 seed). Secondary = validation-selected checkpoint on an 80/20 split of the training set, run for the graph variants
  only (the other baselines have no checkpoint choice). Test-oracle numbers are diagnostics only.
- CIs: 95% percentile interval over 2000 bootstrap resamples of test patients. Paired differences use the same resamples for both
  methods. Seed SD is reported separately in the tables. The CIs reflect test-set sampling only, not variation in the training set.
- Graph variants: `original`; `identity` (no edges, i.e. MLP encoders + VCDN); `random` (degree- and weight-preserving relabelling
  of training nodes, independent per view); `crossview` (view v uses the graph of view v+1); `kK` (k edges per node, ROSMAP k in {5,10,20}
  vs default 2; BRCA k in {2,5,20} vs default 10).
- Baselines on the same features: logistic regression (concatenated, per view, late fusion; its regularisation strength is chosen by CV
  inside train), random forest, XGBoost, sklearn MLP, each with fixed settings ("untuned") and, as a separate row, with settings chosen by CV
  inside the training set ("tuned"; see Tuning).
- Tuning (`src/tune_baselines.py`, `src/tune_mogcn.py`, results in `results/step6_tuning_*.txt`): 5-fold stratified CV inside the shipped
  training set; the test set is not used for selection and is evaluated once per chosen configuration (5 seeds). Selection score: F1 (ROSMAP) or
  macro-F1 (BRCA); among configurations within 0.005 of the best score, the lowest NLL wins (the 0.005 is my own choice, fixed before running).
  **MOGONET was not tuned** beyond the graph-density (k) sweep, so tuned rows are compared against an untuned MOGONET: this favours the tuned models.

## Results

Full tables: `results/step3_rosmap_table.txt`, `results/step3_brca_table.txt`, `results/step4_calibration_*.txt`,
`results/step4_stability_rosmap.txt`, `results/step4_stability_brca.txt`, `results/step5_*.txt`, `results/step6_tuning_*.txt`. Abridged below; ΔF1 is the paired difference to MOGONET original, with CI.

### ROSMAP (F1, 106 test patients)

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

### BRCA (macro-F1, 263 test patients, 5 seeds)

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

The 5-seed last-epoch MOGONET reproduction (step 2) is 0.795 accuracy / 0.713 macro-F1, identical to the original row above. The "random forest"
row without "balanced" (macro-F1 0.645) is in `results/step3_brca_table.txt`; the tuned random forest did not search over class weighting.

### Tuning (training data only; `results/step6_tuning_*.txt`)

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
  adjacency, so the tuned model there is essentially an ordinary network without a graph; I did not separately inspect which entry that is.
- The MoGCN grid was first run with 5 thresholds on ROSMAP; after seeing that 0.002 gave a fully connected graph and 0.005 a nearly empty one, I added 0.003 and 0.004
  and ran both datasets with the 56-configuration grid reported here. The ROSMAP choice did not change; BRCA was only run with the final grid.
- The autoencoder and the SNF graph use all patients' features including test patients (no labels), as in MoGCN itself; in CV the GCN sees
  labels of the fold-training patients only.

### Calibration (test set, last epoch; NLL lower is better)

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

### Feature-importance stability (5 training subsamples of 80%, importance computed on the test set)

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

### Secondary protocol: validation-selected checkpoint (graph variants)

Here the shipped training set is split 80/20 (stratified); the model trains on the 80% and the checkpoint (checked every 10 epochs) is
the one with the best validation F1 (ROSMAP) or macro-F1 (BRCA), earliest on ties. Test labels are never used for selection. "Last"
is the last epoch of the same 80% runs, so the checkpoint effect is separated from the effect of training on less data. ROSMAP and BRCA 5
seeds. Full tables with CIs: `results/step5_valsplit_rosmap.txt`, `results/step5_valsplit_brca.txt`.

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
  graph (-0.483 [-0.821, -0.152]), so calibration partly benefits from having any graph. With 3 seeds the validation-selected macro-F1 gap to no graph was +0.054; with 5 seeds it is +0.088.
- Training on 80% of the training patients costs accuracy compared with the primary protocol, so these numbers are not directly comparable to the
  non-graph baselines, which were fitted on the full training set.
- The selected epochs vary widely between seeds (for example 120 to 2280 on ROSMAP original), which shows how flat and noisy the validation
  curves are with 49 (ROSMAP) validation patients.

The other baselines (logistic regression, random forest, XGBoost, sklearn MLP) have no checkpoint choice: each is fitted once with fixed
hyper-parameters (or, for logistic regression, a regularisation strength picked by cross-validation inside the training set), so there is
no epoch to select and this secondary protocol does not apply to them. They are therefore reported only under the primary protocol.

### Paired test: random graph vs no graph (direct)

| dataset | comparison | primary metric | NLL |
|---|---|---|---|
| ROSMAP | random - no graph | F1 -0.067 [-0.108, -0.028] | +0.217 [+0.042, +0.382] |
| ROSMAP | original - no graph | F1 -0.003 [-0.064, +0.055] | -0.120 [-0.349, +0.101] |
| ROSMAP | random - original | F1 -0.064 [-0.116, -0.012] | +0.337 [+0.113, +0.553] |
| BRCA | random - no graph | macro-F1 -0.016 [-0.064, +0.035] | -0.527 [-0.927, -0.178] |
| BRCA | original - no graph | macro-F1 +0.047 [-0.006, +0.097] | -0.978 [-1.364, -0.641] |
| BRCA | random - original | macro-F1 -0.063 [-0.118, -0.003] | +0.451 [+0.249, +0.653] |

Source: `results/step5_paired_random_vs_identity.txt`. Same patient resamples for both methods; seeds present for both.

### MoGCN comparison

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

## Limitations

- One shipped split per dataset; CIs do not capture train-set variability.
- **Distribution shift was not tested.** No second cohort with matching features and identical preprocessing was reachable: the
  shipped data are pre-selected features of one cohort per disease, and the original source data were not obtained. A noise-robustness
  check (perturbing the test features) is *not* a real distribution shift, because a real shift changes cohort, platform or population;
  this repo therefore makes no shift claim. Without a second cohort of similar features the shift test is not reproducible here.
- The MOGONET replicate models in the stability study have test F1 between 0.68 and 0.84 on ROSMAP and macro-F1 between 0.61 and 0.71 on BRCA, which makes their importances noisy;
  each stability study uses 5 subsample replicates. MOGONET's top-30 ranking pools views with an upstream dimension scaling that the reference rankings do not use.
- Seeds: 5 on both datasets for every MOGONET variant, MoGCN and the tree/MLP baselines; logistic-regression rows are deterministic (1 seed). Seeds vary
  initialisation and (for MoGCN) the autoencoder; they do not vary the train/test split.
- Tuning is asymmetric and shallow: RF, XGBoost, MLP and MoGCN were tuned by 5-fold CV over small grids, MOGONET was not (only its k sweep). The near-tie width (0.005) is my own choice. CV choices
  were noisy: the CV-tuned BRCA MLP scores lower on the test set than the fixed-setting MLP. The tuned random forest did not search class weighting, which helps the untuned BRCA forest.
  Each tuned model's test result is a single evaluation of the CV-chosen configuration; the MoGCN grid was refined once after the ROSMAP run (see Tuning).
- Whether the authors selected checkpoints on the test set is not known; that part of the gap diagnosis is a hypothesis.
- Results are for MOGONET-style patient graphs on two cohorts. They say nothing about gene-graph GNNs or other graph constructions.

## Next steps

- [x] Extend this experiment in a follow-up: more seeds, more cohorts and further graph methods. Covered by the three items below for seeds
  (BRCA now 5 seeds) and tuning; **more cohorts and further graph methods remain out of scope for this repository** (no second cohort with matching features is available; the gene-graph work lives in a separate project).
- [x] Feature-importance stability for BRCA.
- [x] Two more BRCA seeds (3 and 4) for the graph variants, to match the 5 seeds used on ROSMAP.
- [x] Tune MoGCN (edge threshold, epochs, hidden size, weight decay) and the untuned baselines (RF, XGBoost, MLP; logistic regression already CV-tunes its strength). MOGONET itself was not tuned.
- [x] Direct paired test of random graph vs no graph.
- [x] Validation-selected checkpoint for the graph variants.
- [x] MoGCN comparison.
- [x] Figures: study design, paired differences, reliability diagrams.

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/fetch_data.sh --mogcn        # clones MOGONET (data) and snfpy at pinned commits into data/ (not committed); MoGCN's files are vendored
U=data/mogonet_upstream
python src/repro_mogonet.py $U ROSMAP 0,1,2,3,4 results/repro_rosmap.json                                   # step 2: reproduction
python src/diag_mogonet.py $U ROSMAP full 0,1,2,3,4 results/var_rosmap_original_full.json original          # graph variants (last epoch)
#   other variants: identity random crossview k5 k10 k20 (BRCA: seeds 0,1,2 as above, then k2 k5 k20 instead of k10)
python scripts/run_brca_extra_seeds.py $U all && python scripts/merge_extra_seeds.py                       # BRCA seeds 3,4 for all variants, merged into the per-variant files
python src/diag_mogonet.py $U ROSMAP valsplit 0,1,2,3,4 results/vs_rosmap_original.json original            # validation-selected protocol
python src/baselines.py $U ROSMAP results/baselines_rosmap.json                                             # non-graph baselines
python scripts/run_stability.py $U ROSMAP                                                                   # feature stability (also: BRCA, ~17 min per original replicate)
python scripts/analyze_stability.py ROSMAP                                                                  # stability table (also: BRCA)
python src/mogcn_compare.py $U ROSMAP 0,1,2,3,4 results/mogcn_rosmap.json                                   # MoGCN (default settings)
python src/tune_baselines.py $U ROSMAP                                                                      # CV tuning of RF/XGB/MLP (also BRCA)
python src/tune_mogcn.py $U ROSMAP                                                                          # CV tuning of MoGCN (also BRCA)
python scripts/run_analysis.py $U                                                                           # step3 / calibration / paired tables
python scripts/run_valsplit_analysis.py $U                                                                  # validation-selected tables
python scripts/make_figures.py $U                                                                           # figures
```

`src/analyze_step3.py` (tables with patient-bootstrap CIs), `src/paired.py` (paired tests), `src/calibration.py`, `src/stability.py`
and `src/analyze_valsplit.py` produce the tables in `results/`. Run times on 2 CPU cores: about 1-2 minutes per ROSMAP seed and 6-13
minutes per BRCA seed for MOGONET; MoGCN takes seconds per seed; tuning MoGCN took minutes and BRCA stability hours. `third_party/mogonet/` is the MIT-licensed upstream code with one
NumPy-compatibility patch (see `UPSTREAM.md` there).

## Layout

```
omics-graph-audit/
  README.md  LICENSE  requirements.txt
  src/        model runners, graph variants, baselines, analysis (bootstrap, paired tests, calibration, stability)
  scripts/    fetch_data.sh, run_stability.py, analyze_stability.py, run_analysis.py, run_valsplit_analysis.py, run_brca_extra_seeds.py,
              merge_extra_seeds.py, make_figures.py
  results/    per-seed outputs (JSON) and the text tables quoted in this README (the large per-epoch validation-run files
              vs_*.json, ~190 MB, are not in the repo: regenerate with src/diag_mogonet.py ... valsplit, or get the raw archive)
  docs/       DESIGN.md (question and protocol), REPRO_NOTES.md (step-2 diagnosis), ABOUT.md, figures/
  third_party/mogonet/   vendored upstream MOGONET code (MIT; one NumPy-compatibility change, see UPSTREAM.md)
  third_party/mogcn/     vendored upstream MoGCN files (MIT; autoencoder_model.py, gcn_model.py, layer.py, unmodified)
```

## Licence and credits

MIT for this repository's code (`LICENSE`). MOGONET (Wang et al. 2021) and MoGCN (Li et al. 2022) are the work of their authors;
this repo is an independent audit and is not affiliated with them.
