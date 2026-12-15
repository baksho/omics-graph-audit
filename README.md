# A Controlled Audit of patient-similarity-graph GNNs for Multi-Omics Classification

## The project in plain words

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
5. try a second map-based model (MoGCN) as a cross-check.

Short answer on these two datasets: the map does not clearly help accuracy, and on one dataset ordinary models are better. The details
and all caveats are below.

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
   On BRCA the same test shows no F1 difference (-0.003 [-0.057, +0.054]) but the random graph has *lower* NLL than no graph
   (-0.563 [-0.979, -0.191]) at the last epoch: there part of the graph's calibration benefit comes from having any graph at all, and the real
   graph adds a further, smaller gain (random vs original NLL +0.393 [+0.166, +0.630]). This does not hold with a validation-selected
   checkpoint (random vs no graph NLL -0.029 [-0.336, +0.270]), so it should not be over-read.
3. **On BRCA the answer depends on the checkpoint.** With last-epoch models the real graph is not distinguishable from no graph in
   macro-F1; with a validation-selected checkpoint it helps (+0.054 [+0.008, +0.100] over no graph) and a random graph does not
   (see the secondary-protocol table).
   Separately, **a plain MLP on the concatenated BRCA features beats MOGONET's last epoch** (macro-F1 0.801 vs 0.698, paired difference
   +0.102, CI +0.050 to +0.158), and logistic regression on view 1 alone does the same (+0.104). That comparison is under the primary
   protocol only.
4. **Calibration.** MOGONET is worse calibrated than logistic regression or an MLP on both datasets. The graph does help calibration
   on BRCA relative to MOGONET's own no-graph ablation (NLL 0.657 with graph vs 1.612 without), so under the primary protocol the graph's
   value on BRCA shows up in calibration, not accuracy.
5. **MoGCN, a different patient-graph GNN, does not do better.** Run with its own code and default settings on the same splits and
   seeds, it gets ROSMAP F1 0.730 (MOGONET 0.812) and BRCA macro-F1 0.504 (MOGONET 0.698; paired difference -0.195 [-0.260, -0.126]).
   BRCA improves to 0.574 with a 1000-epoch cap (default training stops at the 150-epoch limit on BRCA) but stays below MOGONET and below
   the non-graph models. MoGCN's NLL is lower than MOGONET's on ROSMAP (0.565 vs 0.768, difference CI includes 0).
6. **Feature-importance stability (ROSMAP).** MOGONET's zero-out importance is much less stable under training resampling than
   logistic-regression coefficients or even a plain ANOVA ranking, though far above chance.

![Paired differences to MOGONET](docs/figures/fig_forest.png)

*Figure 2. Paired difference in the primary metric (ROSMAP F1, BRCA macro-F1) to MOGONET with its original graph, last-epoch
models, with 95% patient-bootstrap CIs. Left of the dashed line = worse than MOGONET. ROSMAP 5 seeds, BRCA 3 seeds for MOGONET variants and MoGCN.*

![Reliability diagrams](docs/figures/fig_reliability.png)

*Figure 3. Reliability diagrams (test set, seeds pooled, bins with at least 15 predictions). Points on the dashed diagonal are
perfectly calibrated; legend gives mean NLL.*

## Protocol

- Data: the shipped single split, with features already selected (ANOVA on train). Re-splitting would leak labels through that
  selection, so the split is kept. Test sets: ROSMAP 106 patients, BRCA 263.
- Primary result = last-epoch model on the full shipped training set, test metrics, averaged over seeds (ROSMAP 5, BRCA graph variants 3,
  baselines 5 or deterministic). Secondary = validation-selected checkpoint on an 80/20 split of the training set, run for the graph variants
  only (the other baselines have no checkpoint choice). Test-oracle numbers are diagnostics only.
- CIs: 95% percentile interval over 2000 bootstrap resamples of test patients. Paired differences use the same resamples for both
  methods. Seed SD is reported separately in the tables. The CIs reflect test-set sampling only, not variation in the training set.
- Graph variants: `original`; `identity` (no edges, i.e. MLP encoders + VCDN); `random` (degree- and weight-preserving relabelling
  of training nodes, independent per view); `crossview` (view v uses the graph of view v+1); `kK` (k edges per node, ROSMAP k in {5,10,20}
  vs default 2; BRCA k in {2,5,20} vs default 10).
- Baselines on the same features: logistic regression (concatenated, per view, late fusion), random forest, XGBoost, sklearn MLP.
  Hyper-parameters fixed or chosen by CV inside train; XGBoost, RF and MLP are untuned.

## Results

Full tables: `results/step3_rosmap_table.txt`, `results/step3_brca_table.txt`, `results/step4_calibration_*.txt`,
`results/step4_stability_rosmap.txt`. Abridged below; ΔF1 is the paired difference to MOGONET original, with CI.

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
| MoGCN (default settings) | 5 | 0.730 [0.628, 0.812] | 0.813 | -0.082 [-0.182, +0.012] |

With 106 test patients, differences below roughly 5-7 F1 points cannot be resolved.

### BRCA (macro-F1, 263 test patients, graph variants 3 seeds)

| method | seeds | accuracy | macro-F1 [95% CI] | Δ macro-F1 vs original [CI] |
|---|---|---|---|---|
| MOGONET original | 3 | 0.785 | 0.698 [0.631, 0.753] | - |
| MOGONET, no graph | 3 | 0.748 | 0.665 [0.595, 0.722] | -0.033 [-0.087, +0.023] |
| MOGONET, random graph | 3 | 0.760 | 0.662 [0.612, 0.705] | -0.036 [-0.095, +0.028] |
| MOGONET, cross-view graph | 3 | 0.782 | 0.681 [0.612, 0.739] | -0.017 [-0.078, +0.039] |
| MOGONET k=2 / 5 / 20 | 3 | 0.772 / 0.750 / 0.776 | 0.696 / 0.647 / 0.692 | -0.002 / -0.052 [-0.094, -0.012] / -0.007 |
| LR, concatenated | 1 | 0.814 | 0.767 [0.692, 0.825] | +0.069 [+0.004, +0.133] |
| LR, concatenated, balanced | 1 | 0.833 | 0.799 [0.735, 0.851] | +0.101 [+0.037, +0.172] |
| LR, view 1 only | 1 | 0.833 | 0.803 [0.739, 0.857] | +0.104 [+0.049, +0.167] |
| Random forest, balanced | 5 | 0.807 | 0.760 [0.694, 0.812] | +0.062 [+0.006, +0.122] |
| XGBoost | 5 | 0.791 | 0.720 [0.650, 0.776] | +0.022 [-0.039, +0.090] |
| MLP | 5 | 0.849 | 0.801 [0.742, 0.850] | +0.102 [+0.050, +0.158] |
| MoGCN (default settings) | 3 | 0.702 | 0.504 [0.448, 0.552] | -0.195 [-0.260, -0.126] |
| MoGCN, 1000-epoch cap (sensitivity) | 3 | 0.745 | 0.574 [0.514, 0.630] | -0.124 [-0.196, -0.047] |

The 5-seed last-epoch MOGONET reproduction (step 2) is 0.795 accuracy / 0.713 macro-F1; the 3-seed row above uses seeds 0-2 only.

### Calibration (test set, last epoch; NLL lower is better)

| method | ROSMAP NLL | ROSMAP ECE | BRCA NLL | BRCA ECE |
|---|---|---|---|---|
| MOGONET original | 0.768 | 0.151 | 0.657 | 0.124 |
| MOGONET, no graph | 0.888 | 0.166 | 1.612 | 0.204 |
| MOGONET, random graph | 1.106 | 0.204 | 1.049 | 0.166 |
| LR, concatenated | 0.419 | 0.104 | 0.514 | 0.084 |
| MLP | 0.491 | 0.094 | 0.458 | 0.087 |
| MoGCN (default settings) | 0.565 | 0.128 | 0.682 | 0.129 |

Paired NLL differences to MOGONET original: ROSMAP random graph +0.337 [+0.113, +0.553]; LR -0.349 [-0.640, -0.074].
BRCA no graph +0.956 [+0.612, +1.337]; random graph +0.393 [+0.166, +0.630]; MLP -0.199 [-0.360, -0.051].
ECE with 10 bins is noisy and biased upward at this size: a perfectly calibrated binary model at n=106 has ECE about 0.06 (simulation),
so NLL and Brier are the primary calibration metrics.

### Feature-importance stability (ROSMAP; 5 training subsamples of 80%, importance computed on the test set)

| ranking | top-30 Jaccard | Spearman (all 600) | features in top 30 in >=3 of 5 runs |
|---|---|---|---|
| MOGONET original, drop in test F1 (upstream method) | 0.252 | 0.389 | 20 |
| MOGONET original, drop in test NLL | 0.200 | 0.396 | 17 |
| MOGONET no graph, drop in test F1 | 0.210 | 0.358 | 19 |
| Logistic regression, abs. coefficients | 0.477 | 0.655 | 28 |
| Random forest, Gini | 0.231 | 0.461 | 20 |
| Univariate ANOVA F | 0.417 | 0.868 | 24 |

Chance level for top-30 Jaccard is 0.026. The importance code reproduces upstream's F1-drop values exactly on the authors' model.

### Secondary protocol: validation-selected checkpoint (graph variants)

Here the shipped training set is split 80/20 (stratified); the model trains on the 80% and the checkpoint (checked every 10 epochs) is
the one with the best validation F1 (ROSMAP) or macro-F1 (BRCA), earliest on ties. Test labels are never used for selection. "Last"
is the last epoch of the same 80% runs, so the checkpoint effect is separated from the effect of training on less data. ROSMAP 5
seeds, BRCA 3 seeds. Full tables with CIs: `results/step5_valsplit_rosmap.txt`, `results/step5_valsplit_brca.txt`.

| | ROSMAP F1 (sel) | ROSMAP F1 (last) | BRCA macro-F1 (sel) | BRCA macro-F1 (last) |
|---|---|---|---|---|
| MOGONET original | 0.767 | 0.729 | 0.751 | 0.689 |
| no graph (identity) | 0.804 | 0.786 | 0.697 | 0.663 |
| random graph | 0.746 | 0.721 | 0.690 | 0.630 |
| cross-view graph | 0.768 | 0.730 | 0.741 | 0.702 |
| k = 2 (BRCA only) | - | - | 0.709 | 0.650 |
| k = 5 | 0.742 | 0.750 | 0.753 | 0.668 |
| k = 10 (ROSMAP only) | 0.734 | 0.739 | - | - |
| k = 20 | 0.721 | 0.704 | 0.721 | 0.670 |

Paired differences with the validation-selected checkpoint (95% CI):

| comparison | ROSMAP F1 | ROSMAP NLL | BRCA macro-F1 | BRCA NLL |
|---|---|---|---|---|
| no graph - original | +0.037 [-0.005, +0.083] | +0.010 [-0.153, +0.181] | -0.054 [-0.100, -0.008] | +0.484 [+0.285, +0.729] |
| random - original | -0.021 [-0.063, +0.020] | +0.107 [-0.039, +0.266] | -0.061 [-0.114, -0.010] | +0.454 [+0.251, +0.690] |
| random - no graph | -0.058 [-0.106, -0.015] | +0.098 [-0.063, +0.266] | -0.007 [-0.059, +0.050] | -0.029 [-0.336, +0.270] |

What changes with a validation-selected checkpoint:

- **ROSMAP**: still no sign that the graph helps. The no-graph model is nominally the best (F1 0.804), and a random graph is worse than no graph.
- **BRCA**: the real graph now helps. With validation selection, MOGONET with its graph beats the no-graph ablation on macro-F1
  (+0.054 [+0.008, +0.100]) and on NLL, and beats the random graph (+0.061 [+0.010, +0.114]). At the last epoch the macro-F1
  difference was not distinguishable from zero. A random graph is no better than no graph (-0.007 [-0.059, +0.050]), so this is an effect of
  the informative graph, not of having edges. So the BRCA answer to "does the graph help?" depends on the checkpoint protocol.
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
| BRCA | random - no graph | macro-F1 -0.003 [-0.057, +0.054] | -0.563 [-0.979, -0.191] |
| BRCA | original - no graph | macro-F1 +0.033 [-0.023, +0.087] | -0.956 [-1.337, -0.612] |

Source: `results/step5_paired_random_vs_identity.txt`. Same patient resamples for both methods; seeds present for both.

### MoGCN comparison

[MoGCN](https://doi.org/10.3389/fgene.2022.806842) (Li et al., Front. Genet. 2022; code at github.com/Lifoof/MoGCN, commit b44c268, MIT) is a
different patient-graph design: an autoencoder compresses the three views to 100 dimensions, a similarity-network-fusion (SNF) graph
connects patients, and a 2-layer GCN classifies. `src/mogcn_compare.py` imports MoGCN's own autoencoder and GCN classes and uses its
default settings (nothing tuned, test labels never used). Differences from running its command-line scripts: the glue code is
re-implemented (those scripts write files with Windows-style paths), and `snfpy` (LGPL-3.0, fetched, not vendored) is imported from source with a one-line scikit-learn
compatibility shim. The autoencoder and SNF graph use the features of all patients including test patients (no labels), as MoGCN itself does.
Its default edge threshold leaves very sparse graphs here: about 1.3 neighbours per patient on ROSMAP and 7 on BRCA. With MoGCN's
default 150-epoch cap, BRCA training had not converged (best epoch 142-149); the 1000-epoch row is a labelled deviation to test that.
This is one implementation at default settings, so it is not evidence about what a tuned MoGCN could do.

## Limitations

- One shipped split per dataset; CIs do not capture train-set variability.
- **Distribution shift was not tested.** No second cohort with matching features and identical preprocessing was reachable: the
  shipped data are pre-selected features of one cohort per disease, and the original source data were not obtained. A noise-robustness
  check (perturbing the test features) is *not* a real distribution shift, because a real shift changes cohort, platform or population;
  this repo therefore makes no shift claim. Without a second cohort of similar features the shift test is not reproducible here.
- The MOGONET replicate models in the stability study have test F1 between 0.68 and 0.84, which makes their importances noisy;
  stability was run on ROSMAP only. MOGONET's top-30 ranking pools views with an upstream dimension scaling that the reference rankings do not use.
- BRCA graph variants and MoGCN use 3 seeds. Logistic-regression rows are deterministic (1 seed). XGBoost, RF and MLP were not tuned.
- Whether the authors selected checkpoints on the test set is not known; that part of the gap diagnosis is a hypothesis.
- Results are for MOGONET-style patient graphs on two cohorts. They say nothing about gene-graph GNNs or other graph constructions.

## Next steps

- [ ] Feature-importance stability for BRCA (so far ROSMAP only).
- [ ] Two more BRCA seeds (3 and 4) for the graph variants, to match the 5 seeds used on ROSMAP.
- [ ] A second cohort for a real distribution-shift test, if one with comparable features and a reproducible preprocessing pipeline is found.
- [ ] The gene-graph GNN family (per-patient gene graphs on a PPI or pathway graph), which this repo does not cover.
- [ ] Tune MoGCN (edge threshold, epochs) and the untuned baselines, so that the comparison is between tuned models.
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
#   other variants: identity random crossview k5 k10 k20 (BRCA: k2 k5 k20, seeds 0,1,2)
python src/diag_mogonet.py $U ROSMAP valsplit 0,1,2,3,4 results/vs_rosmap_original.json original            # validation-selected protocol
python src/baselines.py $U ROSMAP results/baselines_rosmap.json                                             # non-graph baselines
python scripts/run_stability.py $U                                                                          # feature stability (ROSMAP)
python src/mogcn_compare.py $U ROSMAP 0,1,2,3,4 results/mogcn_rosmap.json                                   # MoGCN (default settings)
python scripts/run_valsplit_analysis.py $U                                                                  # validation-selected tables
python scripts/make_figures.py $U                                                                           # figures
```

`src/analyze_step3.py` (tables with patient-bootstrap CIs), `src/paired.py` (paired tests), `src/calibration.py`, `src/stability.py`
and `src/analyze_valsplit.py` produce the tables in `results/`. Run times on 2 CPU cores: about 1-2 minutes per ROSMAP seed and 6-13
minutes per BRCA seed for MOGONET; MoGCN takes seconds. `third_party/mogonet/` is the MIT-licensed upstream code with one
NumPy-compatibility patch (see `UPSTREAM.md` there).

## Layout

```
omics-graph-audit/
  README.md  LICENSE  requirements.txt
  src/        model runners, graph variants, baselines, analysis (bootstrap, paired tests, calibration, stability)
  scripts/    fetch_data.sh, run_stability.py, run_valsplit_analysis.py, make_figures.py
  results/    per-seed outputs (JSON) and the text tables quoted in this README (the large per-epoch validation-run files
              vs_*.json, ~190 MB, are not in the repo: regenerate with src/diag_mogonet.py ... valsplit, or get the raw archive)
  docs/       DESIGN.md (question and protocol), REPRO_NOTES.md (step-2 diagnosis), ABOUT.md, figures/
  third_party/mogonet/   vendored upstream MOGONET code (MIT; one NumPy-compatibility change, see UPSTREAM.md)
  third_party/mogcn/     vendored upstream MoGCN files (MIT; autoencoder_model.py, gcn_model.py, layer.py, unmodified)
```

## Licence and credits

MIT for this repository's code (`LICENSE`). MOGONET (Wang et al. 2021) and MoGCN (Li et al. 2022) are the work of their authors;
this repo is an independent audit and is not affiliated with them.
