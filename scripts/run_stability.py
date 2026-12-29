"""Step 4b driver: train 5 subsample replicates of MOGONET (original and no-graph), compute zero-out
importances, compute LR / RF / ANOVA reference importances, write results/step4_feature_stability_<ds>_*.npz.
Usage: python scripts/run_stability.py <upstream_dir> [ROSMAP|BRCA]   (ROSMAP: about 10 minutes on 2 CPU cores)
Environment: STAB_REPS (default 5) limits the number of replicates (used to time one replicate before a full run;
a limited run writes to results/new/ so that it cannot overwrite a full one). The MOGONET part is saved after every
replicate and is resumed if the output file already exists.
The summary table (top-k Jaccard, Spearman, core sets) is computed from these files with src/stability.py helpers."""
import os
import sys
import time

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
name = sys.argv[2] if len(sys.argv) > 2 else "ROSMAP"
REPS = int(os.environ.get("STAB_REPS", "5"))
OUT = os.path.join(ROOT, "results" if REPS == 5 else os.path.join("results", "new"), f"step4_feature_stability_{name.lower()}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
torch.set_num_threads(2)
D = rm.load(os.path.join(upstream, name))
cfg, K = D["cfg"], D["cfg"]["num_class"]
out = {}
if os.path.exists(OUT + "_mogonet.npz"):   # resume a stopped run
    _prev = np.load(OUT + "_mogonet.npz")
    out = {k: _prev[k] for k in _prev.files if k != "dims"}
    dims = list(_prev["dims"])
    print("resuming with", len(out), "stored arrays", flush=True)
for variant in ["original", "identity"]:
    for r in range(REPS):
        if f"{variant}_base_{r}" in out:
            continue
        t0 = time.time()
        res, md, V = dg.run(D, r, "valsplit", variant=variant, keep_model=True)
        dims = [x.shape[1] for x in V["tr"]]
        imp = st.importance_zero_out(md, V, K, cfg["adj_parameter"], rebuild=(variant == "original"))
        out[f"{variant}_f1_{r}"] = st.scaled(imp["f1"], dims)
        out[f"{variant}_nll_{r}"] = st.scaled(imp["nll"], dims)
        out[f"{variant}_base_{r}"] = np.array([imp["base_f1"], imp["base_nll"]])
        print(variant, "rep", r, "base test F1 %.3f NLL %.3f" % (imp["base_f1"], imp["base_nll"]), f"{time.time() - t0:.0f}s", flush=True)
        np.savez(OUT + "_mogonet.npz", dims=np.array(dims), **out)

Xtr, ytr, Xte, yte = bl.load(upstream, name)
cat, ship, refs = np.hstack(Xtr), np.arange(len(ytr)), {}
for r in range(REPS):
    tr_rows, _ = train_test_split(ship, test_size=0.2, stratify=ytr, random_state=r)
    for k, v in st.reference_scores(cat, ytr, np.sort(tr_rows), r).items():
        refs[f"{k}_{r}"] = v
np.savez(OUT + "_refs.npz", **refs)
