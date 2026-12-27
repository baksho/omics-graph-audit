"""Step 6a: tune the non-graph baselines on TRAINING data only, then refit and evaluate once on the shipped test set.

Selection (stated before any result was seen):
  * 5-fold stratified CV inside the shipped training set (random_state=0), the test set is never used for selection.
  * primary score = mean CV F1 (ROSMAP, positive class 1) or macro-F1 (BRCA); NLL (mean CV log-loss) breaks near-ties:
    among configurations within 0.005 of the best primary score the one with the lowest NLL is chosen.
  * the chosen configuration is refitted on the full training set with seeds 0..4 (as the untuned baselines were) and
    the test probabilities are stored in results/baselines_tuned_<ds>.json under the names rf_tuned, xgb_tuned, mlp_tuned.
Logistic regression already chooses its strength C by 5-fold CV on the training set, so it is not repeated here.
Usage: python src/tune_baselines.py <upstream_dir> ROSMAP|BRCA   (writes results/step6_tuning_<ds>_baselines.txt)
"""
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines as bl  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TIE = 0.005

GRIDS = {
    "rf_tuned": dict(max_depth=[None, 8], max_features=["sqrt", 0.1], min_samples_leaf=[1, 3]),
    "xgb_tuned": dict(max_depth=[2, 3, 4], learning_rate=[0.05, 0.1], colsample_bytree=[0.3, 1.0]),
    "mlp_tuned": dict(hidden=[(100,), (200, 100), (512, 128)], alpha=[1e-3, 1e-2, 1e-1], early_stopping=[False, True]),
}


def make(name, cfg, seed, nthreads):
    if name == "rf_tuned":
        return RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=nthreads, **cfg)
    if name == "xgb_tuned":
        return XGBClassifier(n_estimators=300, n_jobs=nthreads, random_state=seed, eval_metric="mlogloss", verbosity=0, **cfg)
    if name == "mlp_tuned":
        return MLPClassifier(hidden_layer_sizes=cfg["hidden"], alpha=cfg["alpha"], early_stopping=cfg["early_stopping"],
                             max_iter=500, random_state=seed)
    raise ValueError(name)


def primary(y, prob, K):
    pred = prob.argmax(1)
    return f1_score(y, pred) if K == 2 else f1_score(y, pred, average="macro")


def cv_score(name, cfg, X, y, K, nthreads):
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    sc, nll = [], []
    for tr, va in skf.split(X, y):
        m = make(name, cfg, 0, nthreads).fit(X[tr], y[tr])
        p = m.predict_proba(X[va])
        sc.append(primary(y[va], p, K))
        nll.append(log_loss(y[va], np.clip(p, 1e-12, 1), labels=list(range(K))))
    return float(np.mean(sc)), float(np.mean(nll))


def choose(rows):
    """rows: list of (cfg, score, nll). Highest score; among those within TIE of it, lowest NLL."""
    best = max(r[1] for r in rows)
    near = [r for r in rows if best - r[1] <= TIE]
    return min(near, key=lambda r: r[2])


def main(upstream, ds):
    nthreads = int(os.environ.get("NTHREADS", "2"))
    Xtr, ytr, Xte, yte = bl.load(upstream, ds)
    K = bl.NUM_CLASS[ds]
    cat_tr, cat_te = np.hstack(Xtr), np.hstack(Xte)
    lines, chosen, out = [f"{ds}: 5-fold CV inside the training set ({len(ytr)} patients); primary = "
                          f"{'F1' if K == 2 else 'macro-F1'}, NLL breaks near-ties (within {TIE})"], {}, {}
    for name, grid in GRIDS.items():
        keys = list(grid)
        rows, t0 = [], time.time()
        for vals in itertools.product(*[grid[k] for k in keys]):
            cfg = dict(zip(keys, vals))
            sc, nll = cv_score(name, cfg, cat_tr, ytr, K, nthreads)
            rows.append((cfg, sc, nll))
            print(ds, name, cfg, "cv %.3f nll %.3f" % (sc, nll), flush=True)
        cfg, sc, nll = choose(rows)
        chosen[name] = cfg
        lines.append(f"\n{name}  ({len(rows)} configurations, {time.time() - t0:.0f}s)")
        for c, s, n in sorted(rows, key=lambda r: -r[1]):
            lines.append(f"  {'*' if c == cfg else ' '} {json.dumps(c)}  cv {s:.3f}  nll {n:.3f}")
        lines.append(f"  chosen: {json.dumps(cfg)}  (cv {sc:.3f}, nll {nll:.3f})")
        for seed in range(5):
            m = make(name, cfg, seed, nthreads).fit(cat_tr, ytr)
            p = m.predict_proba(cat_te)
            out.setdefault(name, {})[seed] = dict(metrics=bl.metrics(yte, p, K), prob=p.tolist())
            print(ds, name, "test seed", seed, {k: round(v, 3) for k, v in out[name][seed]["metrics"].items()}, flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", f"baselines_tuned_{ds.lower()}.json"), "w"))
    json.dump(chosen, open(os.path.join(ROOT, "results", f"step6_tuning_{ds.lower()}_baselines_chosen.json"), "w"), default=list)
    open(os.path.join(ROOT, "results", f"step6_tuning_{ds.lower()}_baselines.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
