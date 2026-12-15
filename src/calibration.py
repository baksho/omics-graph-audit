"""Step 4a: calibration of the last-epoch probabilities saved in step 3.

Metrics (all on the shipped test set, per seed, then averaged over seeds):
  * NLL    : mean -log p(true class), probabilities clipped at 1e-12.
  * Brier  : mean over patients of sum_k (p_k - 1[y=k])^2.
  * ECE    : top-label expected calibration error, 10 equal-width confidence bins, sum_b (n_b/n)|acc_b - conf_b|.
ECE is biased upward for small n and noisy with few patients per bin (ROSMAP n_test=106), so NLL and Brier
are the primary calibration metrics and ECE is reported as a secondary one.
CIs: 95% percentile interval over 2000 bootstrap resamples of test patients (same resamples for all methods);
paired differences to `mogonet_original` use the same resamples.
"""
import numpy as np

from analyze_step3 import load_probs

B = 2000
EPS = 1e-12


def nll(y, p):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))))


def brier(y, p):
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def ece(y, p, n_bins=10):
    conf = p.max(1)
    hit = (p.argmax(1) == y).astype(float)
    # bins (lo, hi]; confidence exactly 0 cannot occur for K>=2 softmax outputs (max >= 1/K)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(tot)


FNS = {"nll": nll, "brier": brier, "ece": ece}


def reliability(y, p, n_bins=10):
    """Per-bin (count, mean confidence, accuracy) for a reliability diagram."""
    conf = p.max(1)
    hit = (p.argmax(1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    return [(int((idx == b).sum()), float(conf[idx == b].mean()) if (idx == b).any() else np.nan,
             float(hit[idx == b].mean()) if (idx == b).any() else np.nan) for b in range(n_bins)]


def table(results_dir, ds, y_te, ref="mogonet_original", seed_b=0):
    probs = load_probs(results_dir, ds)
    for m, per in probs.items():  # every method must supply valid probability rows
        for s, p in per.items():
            assert p.shape == (len(y_te), 2 if ds == "ROSMAP" else 5), (m, s, p.shape)
            assert np.allclose(p.sum(1), 1.0, atol=1e-4), (m, s, "rows do not sum to 1", p.sum(1).min(), p.sum(1).max())
    n = len(y_te)
    rng = np.random.RandomState(seed_b)
    boots = [rng.randint(0, n, n) for _ in range(B)]
    allidx = np.arange(n)

    def seedmean(m, idx):
        return {k: np.mean([fn(y_te[idx], p[idx]) for p in probs[m].values()]) for k, fn in FNS.items()}

    bv = {m: {k: np.empty(B) for k in FNS} for m in probs}
    for b, idx in enumerate(boots):
        for m in probs:
            r = seedmean(m, idx)
            for k in FNS:
                bv[m][k][b] = r[k]
    rows = []
    refpt = seedmean(ref, allidx)
    for m in probs:
        pt = seedmean(m, allidx)
        row = dict(method=m, n_seeds=len(probs[m]))
        for k in FNS:
            row[k] = pt[k]
            row[k + "_ci"] = tuple(np.percentile(bv[m][k], [2.5, 97.5]))
            if m != ref:
                row[k + "_diff"] = (pt[k] - refpt[k], *np.percentile(bv[m][k] - bv[ref][k], [2.5, 97.5]))
        rows.append(row)
    return rows


def fmt(rows):
    lines = []
    for r in rows:
        cells = [f"{r['method']:<22}", f"n={r['n_seeds']}"]
        for k in FNS:
            lo, hi = r[k + "_ci"]
            c = f"{k}={r[k]:.3f} [{lo:.3f},{hi:.3f}]"
            if k + "_diff" in r:
                d, dlo, dhi = r[k + "_diff"]
                c += f" d={d:+.3f} [{dlo:+.3f},{dhi:+.3f}]"
            cells.append(c)
        lines.append("  ".join(cells))
    return "\n".join(lines)
