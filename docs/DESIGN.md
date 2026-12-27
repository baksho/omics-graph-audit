# Design: does the graph earn its keep? (WIP)

## Question
In patient-similarity-graph GNNs for multi-omics classification (MOGONET family), how much of the
performance comes from the graph, and how trustworthy are the resulting predictions and
biomarkers (calibration, stability, shift)?

## Fixed facts (verified from upstream code, commit 32d9066)
- One similarity graph per omics view; cosine similarity; edge threshold chosen so that the average
  number of edges per node is k (ROSMAP k=2, BRCA k=10), computed from TRAINING samples only.
- Test graph contains only train<->test edges (+ self loops). No test<->test, no train<->train edges.
- No validation split; upstream reports the test metrics of the last epoch. We do the same.
- Shipped data are ONE fixed train/test split with features already selected (ANOVA on training data).
  ROSMAP: 245 train / 106 test, 3 x 200 features. BRCA: 612 / 263, 3 x (1000, 1000, 503).
- Upstream sample weights equal class FREQUENCY (majority class weighted more). Kept as is for the
  reproduction; flagged here because it affects macro-F1 and calibration.

## Shared protocol (step 3)
- Primary evaluation: the shipped test set, final-epoch model, >= 5 seeds, bootstrap 95% CIs over test
  patients. A 106-patient test set cannot resolve differences below roughly 5-7 accuracy points; every
  comparison is therefore paired (same test patients) and reported with a CI, never as a bare ranking.
- Hyper-parameters are not tuned on the test set. Any tuning uses repeated stratified CV inside the
  shipped training set only.
- We do NOT re-split the pooled data: features were selected with shipped-train labels, so a new
  split would leak those labels into new test patients.

## Methods
Graph methods: MOGONET (reproduced), same code with graph replaced:
  1. identity graph (no edges)            -> MLP encoders + same VCDN (cleanest "no graph" control)
  2. degree-preserving random graph       -> same sparsity, similarity-label alignment destroyed
  3. graph built from another omics view  -> tests whether the view-specific graph matters
  4. kNN k sweep (k in {2,5,10,20})       -> sensitivity to the one graph hyper-parameter
Non-graph baselines: logistic regression, random forest, XGBoost on concatenated views; MLP on
concatenated views; late fusion of per-view logistic regressions.
Further graph methods: MoGCN was added (code obtained and run, see README); SUPREME-style methods were not attempted.

## Later measurements (step 4)
Calibration (ECE, NLL, reliability), biomarker stability across seeds and bootstrap resamples
(top-k feature overlap), cohort shift only if a second cohort with matching features is reachable.

## Known limits
Test sets are small. Features are pre-selected. Only ROSMAP and BRCA ship with the upstream repo
(the paper also uses LGG and KIPAN, which are not in the repo and are not used here).

## Final status

Done: reproduction, graph variants (last-epoch and validation-selected protocols, 5 seeds on both datasets), non-graph baselines
(untuned and CV-tuned), paired tests, calibration, feature stability on ROSMAP and BRCA, MoGCN comparison (default settings, epoch-cap
sensitivity run, CV-tuned). Not done: distribution shift (no second cohort with matching features and reproducible preprocessing was
reachable), tuning MOGONET itself, further cohorts and graph methods, gene-graph GNNs (separate project).
See the README, section "Next steps".
