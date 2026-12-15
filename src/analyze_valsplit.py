"""Secondary protocol for the graph variants: validation-selected checkpoint.

Protocol (fixed before looking at results; identical to the one used for MOGONET original in step 2):
  * the shipped TRAIN set is split 80/20 (stratified, split seed fixed inside diag_mogonet.py); the model trains on the
    80 % only;
  * every 10 epochs the model is scored on the 20 % validation part and on the test set (test never used for selection);
  * checkpoint = epoch with the best validation F1 (ROSMAP) / validation macro-F1 (BRCA), earliest epoch on ties;
  * "last epoch (same 80 % data)" is reported alongside, so the checkpoint effect is separated from the effect of
    training on less data;
  * test metrics of the selected checkpoint come from the stored test probabilities at that epoch, which lets us use
    the same patient bootstrap (2000 resamples) as the primary protocol.
Non-graph baselines have no checkpoint to choose (sklearn estimators are fitted once with fixed hyper-parameters), so
this protocol does not apply to them.
"""
import glob
import json
import os

import numpy as np

import calibration as cal
from analyze_step3 import metric_fns, PRIMARY

B = 2000


def load_vs(results_dir, ds):
    """variant -> {seed: dict(sel=prob at val-selected epoch, last=prob at last epoch, sel_epoch=int)}"""
    ds_l = ds.lower()
    key = "f1" if ds == "ROSMAP" else "f1m"
    out = {}
    for f in sorted(glob.glob(os.path.join(results_dir, f"vs_{ds_l}_*.json"))):
        variant = os.path.basename(f)[len(f"vs_{ds_l}_"):-len(".json")]
        d = json.load(open(f))
        per = {}
        for s, o in d.items():
            if "test_prob_all" not in o:
                continue
            val = np.array([v[key] for v in o["val"]])
            i = int(np.argmax(val))                 # np.argmax returns the first (earliest) maximum
            P = np.array(o["test_prob_all"])
            assert np.allclose(P[-1], np.array(o["test_prob_last"]), atol=1e-5), "last-epoch probs disagree"
            per[int(s)] = dict(sel=P[i], last=P[-1], sel_epoch=o["epochs"][i], val_best=float(val[i]))
        if per:
            out[variant] = per
    return out


def analyse(results_dir, ds, y_te, seed_b=0):
    K = 2 if ds == "ROSMAP" else 5
    fns = dict(metric_fns(K)); fns["nll"] = cal.nll
    P = load_vs(results_dir, ds)
    prim = PRIMARY[ds]
    n = len(y_te)
    rng = np.random.RandomState(seed_b)
    boots = [rng.randint(0, n, n) for _ in range(B)]
    seeds_common = sorted(set.intersection(*[set(v) for v in P.values()]))
    rows, boot = [], {}
    for v, per in P.items():
        for kind in ("sel", "last"):
            probs = [per[s][kind] for s in seeds_common]
            boot[(v, kind)] = {k: np.array([np.mean([fn(y_te[i], p[i]) for p in probs]) for i in boots]) for k, fn in fns.items()
                               if k in (prim, "nll", "acc")}
            pt = {k: np.mean([fn(y_te, p) for p in probs]) for k, fn in fns.items()}
            per_seed = [fns[prim](y_te, p) for p in probs]
            rows.append(dict(variant=v, kind=kind, n_seeds=len(seeds_common), **pt,
                             prim_ci=tuple(np.percentile(boot[(v, kind)][prim], [2.5, 97.5])),
                             prim_seedsd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan"),
                             sel_epochs=[per[s]["sel_epoch"] for s in seeds_common] if kind == "sel" else None))
    return rows, boot, prim, seeds_common


def diff(boot, prim, a, b, kind="sel", metric=None):
    """paired bootstrap difference a - b (same resamples), returns (point-free: mean of boots is not the point) -> CI"""
    metric = metric or prim
    d = boot[(a, kind)][metric] - boot[(b, kind)][metric]
    return np.percentile(d, [2.5, 97.5])
