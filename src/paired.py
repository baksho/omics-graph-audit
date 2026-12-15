"""Direct paired comparisons between two methods (patient bootstrap, same resamples for both).

Used for the graph controls that are not "vs original": random graph vs no graph (identity), original vs no graph,
random vs original. Metrics per seed are averaged over seeds first (as in analyze_step3), then differenced.
Reports the primary classification metric (ROSMAP: F1, BRCA: macro-F1), AUC for ROSMAP, and NLL.
Only seeds present for BOTH methods are used, so a pair never compares different seed sets.
"""
import numpy as np

import calibration as cal
from analyze_step3 import load_probs, metric_fns, PRIMARY

B = 2000


def paired(results_dir, ds, y_te, pairs, seed_b=0):
    K = 2 if ds == "ROSMAP" else 5
    fns = dict(metric_fns(K))
    fns["nll"] = cal.nll
    keep = [PRIMARY[ds], "nll"] + (["auc"] if ds == "ROSMAP" else ["acc"])
    probs = load_probs(results_dir, ds)
    n = len(y_te)
    rng = np.random.RandomState(seed_b)
    boots = [rng.randint(0, n, n) for _ in range(B)]
    rows = []
    for a, b in pairs:
        seeds = sorted(set(probs[a]) & set(probs[b]))
        assert seeds, (a, b)

        def sm(m, idx, k):
            return np.mean([fns[k](y_te[idx], probs[m][s][idx]) for s in seeds])

        allidx = np.arange(n)
        row = dict(a=a, b=b, seeds=seeds)
        for k in keep:
            d = np.array([sm(a, idx, k) - sm(b, idx, k) for idx in boots])
            pt = sm(a, allidx, k) - sm(b, allidx, k)
            row[k] = (pt, *np.percentile(d, [2.5, 97.5]))
        rows.append(row)
    return rows


def fmt(rows):
    out = []
    for r in rows:
        cells = [f"{r['a']} - {r['b']} (seeds {r['seeds']})"]
        for k, v in r.items():
            if k in ("a", "b", "seeds"):
                continue
            cells.append(f"{k}: {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]")
        out.append("  ".join(cells))
    return "\n".join(out)
