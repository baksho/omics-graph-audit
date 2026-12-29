# Study Design

This document describes what the study asks, what is held fixed, how every result is measured and which methods are compared.
Results are in [RESULTS.md](RESULTS.md); how the published MOGONET numbers were rebuilt is in
[MOGONET_REPRODUCTION.md](MOGONET_REPRODUCTION.md); the short version is in the [README](../README.md).

## Contents

1. [Objective](#1-objective)
2. [Study pipeline](#2-study-pipeline)
3. [Data and fixed facts](#3-data-and-fixed-facts)
4. [Evaluation protocol](#4-evaluation-protocol)
5. [Methods compared](#5-methods-compared)
6. [Measurements beyond accuracy](#6-measurements-beyond-accuracy)
7. [Tuning](#7-tuning)
8. [Known limits of the design](#8-known-limits-of-the-design)

## 1. Objective

Patient-similarity-graph GNNs for multi-omics classification (the MOGONET family) connect patients who look alike and learn along
those connections. The objective is to find out **how much of the performance comes from the graph, and how trustworthy the
resulting predictions and biomarkers are.** Concretely:

1. Can the published MOGONET results be rebuilt on the data its repository ships?
2. If the architecture and training loop are kept but the graph is removed, scrambled or changed, how much performance is lost?
3. Do ordinary models without any graph, on the same features, match it?
4. Are its predicted probabilities calibrated, and are the features it calls important stable when it is trained again on slightly
   different patients?
5. Does a second patient-graph model (MoGCN) agree with the picture, once it and the ordinary models are given a fair tuning chance?

## 2. Study pipeline

![Study design](../results/figures/fig_architecture.png)

*MOGONET builds one patient-similarity graph per omics view and runs a graph network on each. The audit changes only the graph (top
row), compares against non-graph models on the same features (green), and checks calibration and feature stability.*

The work was done in numbered steps. The step numbers also prefix the result files in [`results/`](../results/), so each
file can be traced to the part of the design that produced it.

| step | what it does | main result files |
|---|---|---|
| 1. Literature and novelty check | Confirm that this audit does not already exist in full | (none) |
| 2. Reproduction | Rebuild the published MOGONET numbers on the shipped data | `repro_*.json`, [MOGONET_REPRODUCTION.md](MOGONET_REPRODUCTION.md) |
| 3. Main comparison | Graph variants, non-graph baselines and MoGCN under one protocol | `step3_main_results_<dataset>.txt` |
| 4. Calibration and feature stability | How honest the probabilities are; how repeatable the important features are | `step4_calibration_<dataset>.txt`, `step4_feature_stability_<dataset>.txt` |
| 5. Controls | Direct paired test of random graph vs no graph; secondary protocol with a validation-selected checkpoint | `step5_random_vs_no_graph_paired_tests.txt`, `step5_validation_selected_checkpoint_<dataset>.txt` |
| 6. Tuning | Cross-validated tuning of MoGCN and the non-graph baselines | `step6_tuning_*` |

## 3. Data and fixed facts

These were checked against the upstream MOGONET code.

- **Datasets.** The two datasets that the MOGONET repository ships, each with three omics views: ROSMAP (Alzheimer's disease vs
  normal control; 245 train / 106 test patients; 3 x 200 features) and BRCA (breast cancer, five PAM50 subtypes; 612 train / 263 test;
  1000 / 1000 / 503 features). The paper also uses two further datasets (LGG, KIPAN), which are not in the repository and are not used here.
- **Graph construction.** One cosine-similarity graph per omics view. The edge threshold is chosen so that the average number of edges
  per node is k (ROSMAP k = 2, BRCA k = 10), computed from training samples only.
- **Test graph.** It contains only train-to-test edges (plus self loops), no test-to-test and no train-to-train edges.
- **Training.** No validation split; the upstream code reports test metrics of the last epoch, and the primary protocol here does the same.
- **Split and features.** Each dataset ships as one fixed train/test split with features already selected (ANOVA on the training set).
- **Class weights.** Upstream sample weights equal class frequency (the majority class is weighted more). This is kept for
  the reproduction; it affects macro-F1 and calibration.

## 4. Evaluation protocol

- **Primary result.** The last-epoch model trained on the full shipped training set, evaluated on the shipped test set, over 5 seeds
  on both datasets. Seeds change model initialisation (and the autoencoder for MoGCN), not the train/test split.
  Logistic regression is deterministic and uses one seed.
- **Secondary result.** A validation-selected checkpoint: the training set is split 80/20 (stratified), validation runs every 10
  epochs, and the best validation epoch is evaluated on the test set. It is run for the graph variants only, because the other
  baselines have no checkpoint choice. The test-selected ("oracle") epoch is a labelled diagnostic and never a headline number.
- **Uncertainty.** 95% percentile intervals over 2000 bootstrap resamples of test patients. Paired differences use the same
  resamples for both methods, so every comparison is paired. Seed standard deviation is reported separately. The intervals reflect
  test-set sampling only, not variation of the training set.
- **No re-splitting.** The pooled data are not re-split: features were selected using the shipped training labels, so a new split would
  leak those labels into new test patients.
- **Test-set discipline.** Nothing is tuned on the test set. All tuning uses cross-validation inside the shipped training set.
- **Why paired comparisons.** A 106-patient test set cannot resolve differences below roughly 5 to 7 accuracy points, so a bare ranking
  is never reported.

## 5. Methods compared

**Graph variants (MOGONET code, graph replaced).**

| variant | what changes |
|---|---|
| original | MOGONET as published |
| identity ("no graph") | no edges: MLP encoders with the same fusion network |
| random | degree- and weight-preserving random relabelling of training nodes, independent per view (same sparsity, similarity structure destroyed) |
| crossview | view v uses the graph of view v+1 |
| k sweep | k edges per node (ROSMAP k in {5, 10, 20} vs default 2; BRCA k in {2, 5, 20} vs default 10) |

**Non-graph baselines (same features).** Logistic regression (concatenated views, each view alone, late fusion of per-view models),
random forest, XGBoost and an sklearn MLP on concatenated views.

**MoGCN (second patient-graph method).** An autoencoder compresses the three views to 100 dimensions, a similarity-network-fusion (SNF)
graph connects patients, and a 2-layer GCN classifies. It is run with its default settings, with a 1000-epoch-cap sensitivity run, and
after cross-validated tuning. The autoencoder and SNF graph use all patients' features (no labels), as in MoGCN itself.

## 6. Measurements beyond accuracy

- **Calibration.** Negative log-likelihood (NLL) and Brier score as primary metrics, expected calibration error (ECE, 10 bins) as a
  secondary one, plus reliability diagrams. NLL is primary because ECE is noisy and biased at these test-set sizes.
- **Feature-importance stability.** Five stratified 80% subsamples of the training set; MOGONET (original and no-graph) trained on each;
  importance measured by zeroing a feature on the test set and recording the drop in F1 or increase in NLL (scaled by view
  dimension, as upstream does). Compared with logistic-regression coefficients, random-forest Gini importance and ANOVA F.
  Reported as top-k Jaccard overlap, Spearman rank correlation and the size of the core set (features in the top 30 in at least 3
  of 5 runs), against the chance level of overlap.
- **Distribution shift** was planned but not run: no second cohort with matching features and preprocessing was reachable. See
  [Limitations in the README](../README.md#limitations).

## 7. Tuning

MoGCN and the random forest, XGBoost and MLP baselines are tuned by 5-fold stratified cross-validation inside the shipped training
set; MOGONET is not tuned beyond its k sweep, so tuned models are compared against an untuned MOGONET. The selection score is F1
(ROSMAP) or macro-F1 (BRCA), with the lowest NLL breaking ties among configurations within 0.005 of the best. The test set is
evaluated once per chosen configuration. Grids and chosen settings are in [RESULTS.md](RESULTS.md#tuning).

## 8. Known limits of the design

Test sets are small, features are pre-selected, there is one split per dataset, and only ROSMAP and BRCA are used. The full list is in
the [README](../README.md#limitations).
