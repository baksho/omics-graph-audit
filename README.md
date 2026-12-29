# A Controlled Audit of Patient-Similarity-Graph GNNs for Multi-Omics Classification

![PYTHON](https://img.shields.io/badge/PYTHON-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![PYTORCH](https://img.shields.io/badge/PYTORCH-CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![LICENSE](https://img.shields.io/badge/LICENSE-MIT-green?style=flat-square)
![DATASETS](https://img.shields.io/badge/DATASETS-ROSMAP%20%7C%20BRCA-blue?style=flat-square)
![METHODS](https://img.shields.io/badge/METHODS-MOGONET%20%7C%20MOGCN-orange?style=flat-square)
![STATUS](https://img.shields.io/badge/STATUS-AUDIT%20COMPLETE-brightgreen?style=flat-square)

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

## Table of Contents

- [About](#about)
- [Architecture and Pipeline](#architecture-and-pipeline)
- [Tech Stack](#tech-stack)
- [Project Setup](#project-setup)
- [Repository Layout](#repository-layout)
- [Reproduction Notes](#reproduction-notes)
- [Key Results](#key-results)
- [Limitations](#limitations)
- [Next Steps](#next-steps)
- [References](#references)
- [License](#license)

## About

This repository is an independent audit of [MOGONET](https://doi.org/10.1038/s41467-021-23774-w) (Wang et al., 2021), a graph neural
network that classifies patients from several omics measurements by connecting patients with similar profiles. It keeps MOGONET's
architecture and training loop and changes only the graph, then compares against models that use no graph and against a second
patient-graph model, MoGCN. It measures accuracy, calibration (how honest the predicted probabilities are) and the stability of the
features the model calls important, on the two datasets that MOGONET's repository ships. It makes no claim about other cohorts,
gene-graph GNNs or other graph constructions.

Full study design: [docs/DESIGN.md](docs/DESIGN.md). Full results: [docs/RESULTS.md](docs/RESULTS.md).

## Architecture and Pipeline

![Study design](results/figures/fig_architecture.png)

*Figure 1. MOGONET builds one patient-similarity graph per omics view and runs a graph network on each. The audit changes only the
graph (top row), compares against non-graph models on the same features (green), and checks calibration and feature stability.*

The work follows six numbered steps; the same numbers prefix the files in [`results/`](results/). Details are in
[docs/DESIGN.md](docs/DESIGN.md#2-study-pipeline).

| step | what it does | result files |
|---|---|---|
| 1 | Literature and novelty check | none |
| 2 | Rebuild the published MOGONET numbers | [`repro_*.json`](results/), [notes](docs/MOGONET_REPRODUCTION.md) |
| 3 | Main comparison: graph variants, non-graph baselines, MoGCN | `step3_main_results_*.txt` |
| 4 | Calibration and feature-importance stability | `step4_calibration_*.txt`, `step4_feature_stability_*.txt` |
| 5 | Controls: random graph vs no graph; validation-selected checkpoint | `step5_*.txt` |
| 6 | Cross-validated tuning of MoGCN and the non-graph baselines | `step6_tuning_*` |

## Tech Stack

**Datasets** (as shipped in the [MOGONET repository](https://github.com/txWang/MOGONET); three omics views each; see [References](#references)):

| dataset | task | train / test patients | features per view |
|---|---|---|---|
| ROSMAP | Alzheimer's disease vs normal control | 245 / 106 | 200 / 200 / 200 |
| BRCA | breast cancer, five PAM50 subtypes | 612 / 263 | 1000 / 1000 / 503 |

**Models**

- Patient-graph GNNs: MOGONET and its graph variants (original, no graph, random, cross-view, k sweep); MoGCN (autoencoder, similarity
  network fusion graph, 2-layer GCN), run at default settings and tuned.
- Non-graph baselines: logistic regression (concatenated, per view, late fusion), random forest, XGBoost, MLP; the last three also tuned.

**Software.** Python, PyTorch (CPU only), NumPy, SciPy, pandas, scikit-learn, XGBoost, matplotlib
([`requirements.txt`](requirements.txt)); [snfpy](https://github.com/rmarkello/snfpy) for the MoGCN graph. The final runs used Python 3.13,
PyTorch 2.15, scikit-learn 1.9.1 and XGBoost 3.4.1 on 2 CPU cores.

## Project Setup

```bash
pip install -r requirements.txt
bash scripts/fetch_data.sh --mogcn    # clones MOGONET (data) and snfpy at pinned commits into data/ (not committed)
```

MoGCN's three source files are vendored in [`third_party/mogcn/`](third_party/mogcn/) and MOGONET's in
[`third_party/mogonet/`](third_party/mogonet/), each with its licence and upstream address.

**Evaluation protocol** (full version in [docs/DESIGN.md](docs/DESIGN.md#4-evaluation-protocol)):

- **Fixed split.** Each dataset ships with one train/test split and pre-selected features. The data are not re-split, because that would
  leak the training labels used for feature selection into new test patients.
- **Primary result.** Last-epoch model trained on the full training set, evaluated on the shipped test set, 5 seeds on both datasets
  (seeds vary initialisation only). Logistic regression is deterministic (1 seed).
- **Secondary result.** Validation-selected checkpoint (80/20 split of the training set), for the graph variants only. The other models
  have no epoch to select. The test-selected epoch is a diagnostic, never a headline number.
- **Uncertainty.** 95% intervals from 2000 bootstrap resamples of test patients; paired differences use the same resamples for both methods.
- **Tuning.** 5-fold cross-validation inside the training set; near-ties (within 0.005) are broken by NLL; the test set is evaluated once per
  chosen configuration. MOGONET itself is not tuned beyond its k sweep, so tuned models are compared against an untuned MOGONET.

## Repository Layout

```
omics-graph-audit/
  README.md  LICENSE  requirements.txt
  src/        model runners, graph variants, baselines, tuning, analysis (bootstrap, paired tests, calibration, stability)
  scripts/    fetch_data.sh, run_analysis.py, run_valsplit_analysis.py, run_stability.py, analyze_stability.py,
              run_brca_extra_seeds.py, merge_extra_seeds.py, make_figures.py
  results/    per-seed outputs (JSON), the text tables quoted in the docs, and figures/
              (the large per-epoch validation-run files vs_*.json, about 280 MB, are not in the repo: regenerate with
              src/diag_mogonet.py ... valsplit)
  docs/       DESIGN.md (objective and protocol), RESULTS.md (all results), MOGONET_REPRODUCTION.md
  third_party/mogonet/   vendored upstream MOGONET code (MIT; one NumPy-compatibility change, see UPSTREAM.md)
  third_party/mogcn/     vendored upstream MoGCN files (MIT; autoencoder_model.py, gcn_model.py, layer.py, unmodified)
```

## Reproduction Notes

Rebuilding the published MOGONET numbers (last epoch, shipped split, 5 seeds; mean over seeds):

| dataset | metric | paper | this repository |
|---|---|---|---|
| ROSMAP | F1 | 0.821 | 0.812 |
| BRCA | macro-F1 | 0.774 | 0.713 |

ROSMAP reproduces. BRCA does not at the last epoch (accuracy about 0.03 and macro-F1 about 0.06 below the paper); most of the gap is
consistent with checkpoint choice (not verified for the original authors). BRCA was kept in the study as a finding. Diagnosis: [docs/MOGONET_REPRODUCTION.md](docs/MOGONET_REPRODUCTION.md).

To rerun the study:

```bash
U=data/mogonet_upstream
python src/repro_mogonet.py $U ROSMAP 0,1,2,3,4 results/repro_rosmap.json                                   # step 2: reproduction
python src/diag_mogonet.py $U ROSMAP full 0,1,2,3,4 results/var_rosmap_original_full.json original          # step 3: graph variants (last epoch)
#   other variants: identity random crossview k5 k10 k20 (BRCA: seeds 0,1,2 as above, then k2 k5 k20 instead of k10)
python scripts/run_brca_extra_seeds.py $U all && python scripts/merge_extra_seeds.py                       # BRCA seeds 3,4 for all variants, merged into the per-variant files
python src/diag_mogonet.py $U ROSMAP valsplit 0,1,2,3,4 results/vs_rosmap_original.json original            # step 5: validation-selected protocol
python src/baselines.py $U ROSMAP results/baselines_rosmap.json                                             # step 3: non-graph baselines
python src/mogcn_compare.py $U ROSMAP 0,1,2,3,4 results/mogcn_rosmap.json                                   # step 3: MoGCN (default settings)
python scripts/run_stability.py $U ROSMAP                                                                   # step 4: feature stability (also BRCA, ~17 min per original replicate)
python src/tune_baselines.py $U ROSMAP                                                                      # step 6: CV tuning of RF/XGB/MLP (also BRCA)
python src/tune_mogcn.py $U ROSMAP                                                                          # step 6: CV tuning of MoGCN (also BRCA)
python scripts/run_analysis.py $U                                                                           # tables: step 3, calibration, paired tests
python scripts/run_valsplit_analysis.py $U                                                                  # tables: validation-selected checkpoint
python scripts/analyze_stability.py ROSMAP                                                                  # table: stability (also BRCA)
python scripts/make_figures.py $U                                                                           # figures
```

`src/analyze_step3.py` (tables with patient-bootstrap CIs), `src/paired.py` (paired tests), `src/calibration.py`, `src/stability.py`
and `src/analyze_valsplit.py` produce the tables in `results/`. Run times on 2 CPU cores: about 1-2 minutes per ROSMAP seed and 6-13
minutes per BRCA seed for MOGONET; MoGCN takes seconds per seed; tuning MoGCN took minutes and BRCA stability hours.

## Key Results

All numbers are test-set results of the last-epoch protocol, 5 seeds, on one fixed split per dataset. Everything, with confidence
intervals, is in [docs/RESULTS.md](docs/RESULTS.md).

- **ROSMAP: the graph adds nothing.** Removing it changes F1 by +0.003 (95% CI -0.055 to +0.064); a random graph is worse (-0.064
  [-0.116, -0.012]).
- **BRCA: a real graph helps somewhat and improves calibration.** It beats a random graph (macro-F1 +0.063 [+0.003, +0.118]) and its NLL
  is far better than no graph (0.662 vs 1.640). Its macro-F1 lead over no graph, +0.047 [-0.006, +0.097], includes zero at the last
  epoch and is clear with a validation-selected checkpoint (+0.088 [+0.046, +0.133]).
- **Ordinary models match or beat MOGONET.** On BRCA an MLP reaches macro-F1 0.801 vs 0.713 (+0.088 [+0.037, +0.141]), though a
  cross-validation-tuned MLP (0.749) does not. On ROSMAP all non-graph models are within the confidence intervals of MOGONET.
- **MoGCN depends on tuning.** At default settings it trails MOGONET on BRCA (0.495); tuned it is level with MOGONET (0.734, +0.021
  [-0.035, +0.083]). On ROSMAP tuning does not help, and the chosen settings leave the graph almost empty.
- **MOGONET's feature rankings are unstable.** Top-30 overlap between repeated trainings is clearly below logistic regression and ANOVA on
  both datasets (and below random forest on BRCA, but not on ROSMAP), and especially low on BRCA (0.07 to 0.13 vs 0.39 to 0.58).

| method | ROSMAP F1 | ROSMAP NLL | BRCA macro-F1 | BRCA NLL |
|---|---|---|---|---|
| MOGONET original | 0.812 | 0.768 | 0.713 | 0.662 |
| MOGONET, no graph | 0.815 | 0.888 | 0.666 | 1.640 |
| MOGONET, random graph | 0.748 | 1.106 | 0.650 | 1.113 |
| Logistic regression (concatenated) | 0.815 | 0.419 | 0.767 | 0.514 |
| MLP | 0.772 | 0.491 | 0.801 | 0.458 |
| MoGCN, default settings | 0.730 | 0.565 | 0.495 | 0.678 |
| MoGCN, tuned | 0.722 | 0.585 | 0.734 | 0.563 |

*Lower NLL is better. Logistic regression uses 1 seed; the others 5.*

![Paired differences to MOGONET](results/figures/fig_forest.png)

*Figure 2. Paired difference in the primary metric (ROSMAP F1, BRCA macro-F1) to MOGONET with its original graph, last epoch, with 95%
patient-bootstrap CIs. Left of the dashed line means worse than MOGONET.*

![Reliability diagrams](results/figures/fig_reliability.png)

*Figure 3. Reliability diagrams (test set, seeds pooled, bins with at least 15 predictions). Points on the dashed diagonal are perfectly
calibrated; the legend gives mean NLL.*

## Limitations

- **One fixed train/test split per dataset** (the one MOGONET ships). The 5 seeds vary model initialisation, not the split, and the confidence intervals reflect test-set sampling only, so neither captures how results would change with a different split or training set.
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

## Next Steps

Open items, in the order I consider most important:

- [ ] **Split-variation analysis.** Every result here uses the one train/test split that ships with MOGONET's repository (seeds vary only the
  initialisation), so the reported differences carry no split-to-split variance. Repeat the main comparison over many stratified splits,
  with preprocessing and feature selection done inside each training fold. This needs the raw cohort data, because the shipped matrices
  are already preprocessed; whether that preprocessing used the shipped training labels is not documented here and has to be checked
  before new splits are drawn from them.
- [ ] **Other cancer cohorts with matching omics (TCGA).** Run the same graph-swap audit (real graph vs random graph vs no graph, with
  calibration and feature stability) on further TCGA cohorts, to test whether the BRCA pattern (real graph helps calibration and beats a
  random graph) and the ROSMAP pattern (graph adds nothing) hold beyond two datasets. Cohorts should have a classification task hard enough
  that models do not all tie.
- [ ] **Other patient-graph multi-omics GNNs (SUPREME, MOGLAM and similar).** Compare them under the same protocol. Methods that learn their
  graph (as MOGLAM does) need the graph-swap ablation adapted per method, so this comes after the data pipeline above exists.

Done:

- [x] Feature-importance stability for BRCA.
- [x] Two more BRCA seeds (3 and 4) for the graph variants, to match the 5 seeds used on ROSMAP.
- [x] Tune MoGCN (edge threshold, epochs, hidden size, weight decay) and the untuned baselines (RF, XGBoost, MLP; logistic regression already CV-tunes its strength). MOGONET itself was not tuned.
- [x] Direct paired test of random graph vs no graph.
- [x] Validation-selected checkpoint for the graph variants.
- [x] MoGCN comparison.
- [x] Figures: study design, paired differences, reliability diagrams.

## References

1. Wang T, Shao W, Huang Z, et al. MOGONET integrates multi-omics data using graph convolutional networks allowing patient classification
   and biomarker identification. *Nat Commun* 2021. [doi:10.1038/s41467-021-23774-w](https://doi.org/10.1038/s41467-021-23774-w);
   code: [txWang/MOGONET](https://github.com/txWang/MOGONET).
2. Li X, et al. MoGCN: a multi-omics integration method based on graph convolutional network for cancer subtype analysis. *Front Genet*
   2022. [doi:10.3389/fgene.2022.806842](https://doi.org/10.3389/fgene.2022.806842); code: [Lifoof/MoGCN](https://github.com/Lifoof/MoGCN).
3. Wang B, et al. Similarity network fusion for aggregating data types on a genomic scale. *Nat Methods* 2014.
   [doi:10.1038/nmeth.2810](https://doi.org/10.1038/nmeth.2810); implementation: [rmarkello/snfpy](https://github.com/rmarkello/snfpy).
4. The Cancer Genome Atlas Network. Comprehensive molecular portraits of human breast tumours. *Nature* 2012.
   [doi:10.1038/nature11412](https://doi.org/10.1038/nature11412) (BRCA data source).
5. Parker JS, et al. Supervised risk predictor of breast cancer based on intrinsic subtypes. *J Clin Oncol* 2009.
   [doi:10.1200/JCO.2008.18.1370](https://doi.org/10.1200/JCO.2008.18.1370) (PAM50 subtypes).
6. Bennett DA, et al. Overview and findings from the Religious Orders Study. *Curr Alzheimer Res* 2012.
   [doi:10.2174/156720512801322573](https://doi.org/10.2174/156720512801322573) (ROSMAP data source).
7. Bennett DA, et al. Overview and findings from the Rush Memory and Aging Project. *Curr Alzheimer Res* 2012.
   [doi:10.2174/156720512801322663](https://doi.org/10.2174/156720512801322663) (ROSMAP data source).

## License

MIT for this repository's code ([`LICENSE`](LICENSE)). MOGONET and MoGCN are the work of their authors and are vendored under their own MIT
licences ([`third_party/`](third_party/)); snfpy (LGPL-3.0) is fetched, not vendored. This repository is an independent audit and is not
affiliated with the original authors.
