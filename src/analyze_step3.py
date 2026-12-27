"""Step 3 analysis: one table for graph variants and non-graph baselines, with patient-bootstrap CIs and
paired differences against MOGONET (original graph).

Definitions (fixed before looking at the variant results):
  * Result of a method = metrics of the LAST-epoch model (graph methods) / the fitted model (baselines)
    on the shipped test set, averaged over seeds.
  * CI = 95% percentile interval of the seed-averaged metric over 2000 bootstrap resamples of test PATIENTS.
    Seed variation is reported separately (SD over seeds).
  * Paired difference vs MOGONET = same resampled patients for both methods, so patient sampling noise
    cancels; the CI of the difference is what tells whether two methods can be told apart.
"""
import glob
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

B = 2000
PRIMARY = {"ROSMAP": "f1", "BRCA": "f1m"}


def metric_fns(K):
    labels = list(range(K))
    fns = {"acc": lambda y, p: accuracy_score(y, p.argmax(1))}
    if K == 2:
        fns["f1"] = lambda y, p: f1_score(y, p.argmax(1), zero_division=0)
        fns["auc"] = lambda y, p: roc_auc_score(y, p[:, 1]) if len(np.unique(y)) == 2 else np.nan
    else:
        fns["f1w"] = lambda y, p: f1_score(y, p.argmax(1), average="weighted", labels=labels, zero_division=0)
        fns["f1m"] = lambda y, p: f1_score(y, p.argmax(1), average="macro", labels=labels, zero_division=0)
    return fns


def load_probs(results_dir, ds):
    """method -> {seed: prob array (n_test, K)}"""
    ds_l = ds.lower()
    out = {}
    for f in sorted(glob.glob(os.path.join(results_dir, f"var_{ds_l}_*_full.json"))):
        variant = os.path.basename(f)[len(f"var_{ds_l}_"):-len("_full.json")]
        d = json.load(open(f))
        out[f"mogonet_{variant}"] = {int(s): np.array(o["test_prob_last"]) for s, o in d.items() if "test_prob_last" in o}
    bl = os.path.join(results_dir, f"baselines_{ds_l}.json")
    if os.path.exists(bl):
        for m, per in json.load(open(bl)).items():
            out[m] = {int(s): np.array(o["prob"]) for s, o in per.items()}
    # baselines tuned by CV on the training set (src/tune_baselines.py): rf_tuned, xgb_tuned, mlp_tuned
    blt = os.path.join(results_dir, f"baselines_tuned_{ds_l}.json")
    if os.path.exists(blt):
        for m, per in json.load(open(blt)).items():
            out[m] = {int(s): np.array(o["prob"]) for s, o in per.items()}
    # MoGCN (src/mogcn_compare.py): files mogcn_<ds>.json (default settings) and mogcn1000_<ds>.json (sensitivity)
    for f in sorted(glob.glob(os.path.join(results_dir, f"mogcn*_{ds_l}.json"))):
        for m, per in json.load(open(f)).items():
            out[m] = {int(s): np.array(o["prob"]) for s, o in per.items()}
    return {m: v for m, v in out.items() if v}


def table(results_dir, ds, y_te, ref="mogonet_original", seed_b=0):
    K = 2 if ds == "ROSMAP" else 5
    fns = metric_fns(K)
    probs = load_probs(results_dir, ds)
    n = len(y_te)
    rng = np.random.RandomState(seed_b)
    boots = [rng.randint(0, n, n) for _ in range(B)]
    def seedmean(m, idx):
        return {k: np.nanmean([fn(y_te[idx], p[idx]) for p in probs[m].values()]) for k, fn in fns.items()}
    point, ci, sd, diff = {}, {}, {}, {}
    boot_vals = {m: {k: np.empty(B) for k in fns} for m in probs}
    for b, idx in enumerate(boots):
        for m in probs:
            r = seedmean(m, idx)
            for k in fns:
                boot_vals[m][k][b] = r[k]
    allidx = np.arange(n)
    rows = []
    for m in probs:
        pt = seedmean(m, allidx)
        per_seed = {k: [fn(y_te, p) for p in probs[m].values()] for k, fn in fns.items()}
        row = dict(method=m, n_seeds=len(probs[m]))
        for k in fns:
            lo, hi = np.percentile(boot_vals[m][k], [2.5, 97.5])
            row[k] = pt[k]; row[k + "_ci"] = (lo, hi); row[k + "_seedsd"] = float(np.std(per_seed[k], ddof=1)) if len(per_seed[k]) > 1 else np.nan
            if ref in probs and m != ref:
                d = boot_vals[m][k] - boot_vals[ref][k]
                row[k + "_diff_vs_ref"] = (pt[k] - seedmean(ref, allidx)[k], *np.percentile(d, [2.5, 97.5]))
        rows.append(row)
    return rows


def fmt(rows, ds):
    p = PRIMARY[ds]
    ks = ["acc", p] + (["auc"] if ds == "ROSMAP" else ["f1w"])
    lines = []
    for r in rows:
        cells = [f"{r['method']:<24}", f"n={r['n_seeds']}"]
        for k in ks:
            lo, hi = r[k + "_ci"]
            cells.append(f"{k}={r[k]:.3f} [{lo:.3f},{hi:.3f}] sd{r[k + '_seedsd']:.3f}")
        if p + "_diff_vs_ref" in r:
            d, lo, hi = r[p + "_diff_vs_ref"]
            cells.append(f"d{p}={d:+.3f} [{lo:+.3f},{hi:+.3f}]")
        lines.append("  ".join(cells))
    return "\n".join(lines)
