"""Step 4b driver (ROSMAP): train 5 subsample replicates of MOGONET (original and no-graph), compute zero-out
importances, compute LR / RF / ANOVA reference importances, write results/step4_stability_rosmap_*.npz.
Usage: python scripts/run_stability.py <upstream_dir>   (about 10 minutes on 2 CPU cores)
The summary table (top-k Jaccard, Spearman, core sets) is computed from these files with src/stability.py helpers."""
import os
import sys

import numpy as np
import torch
from sklearn.model_selection import train_test_split

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import baselines as bl  # noqa: E402
import diag_mogonet as dg  # noqa: E402
import repro_mogonet as rm  # noqa: E402
import stability as st  # noqa: E402

upstream = sys.argv[1]
name = "ROSMAP"
torch.set_num_threads(2)
D = rm.load(os.path.join(upstream, name))
cfg, K = D["cfg"], D["cfg"]["num_class"]
out = {}
for variant in ["original", "identity"]:
    for r in range(5):
        res, md, V = dg.run(D, r, "valsplit", variant=variant, keep_model=True)
        dims = [x.shape[1] for x in V["tr"]]
        imp = st.importance_zero_out(md, V, K, cfg["adj_parameter"], rebuild=(variant == "original"))
        out[f"{variant}_f1_{r}"] = st.scaled(imp["f1"], dims)
        out[f"{variant}_nll_{r}"] = st.scaled(imp["nll"], dims)
        out[f"{variant}_base_{r}"] = np.array([imp["base_f1"], imp["base_nll"]])
        print(variant, "rep", r, "base test F1 %.3f NLL %.3f" % (imp["base_f1"], imp["base_nll"]), flush=True)
np.savez(os.path.join(ROOT, "results", "step4_stability_rosmap_mogonet.npz"), dims=np.array(dims), **out)

Xtr, ytr, Xte, yte = bl.load(upstream, name)
cat, ship, refs = np.hstack(Xtr), np.arange(len(ytr)), {}
for r in range(5):
    tr_rows, _ = train_test_split(ship, test_size=0.2, stratify=ytr, random_state=r)
    for k, v in st.reference_scores(cat, ytr, np.sort(tr_rows), r).items():
        refs[f"{k}_{r}"] = v
np.savez(os.path.join(ROOT, "results", "step4_stability_rosmap_refs.npz"), **refs)
