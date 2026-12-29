"""Summarise feature-importance stability from results/step4_feature_stability_<ds>_{mogonet,refs}.npz (written by
scripts/run_stability.py): top-k Jaccard, Spearman, core sets, and the chance level for the Jaccard.
Usage: python scripts/analyze_stability.py ROSMAP|BRCA     -> results/step4_feature_stability_<ds>.txt
(For ROSMAP this reproduces the table that was originally computed ad hoc: the numbers are unchanged.)"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import stability as st  # noqa: E402

ds = sys.argv[1]
R, KS, MIN_REPS = 5, (10, 30, 60), 3
mo = np.load(os.path.join(ROOT, "results", f"step4_feature_stability_{ds.lower()}_mogonet.npz"))
rf = np.load(os.path.join(ROOT, "results", f"step4_feature_stability_{ds.lower()}_refs.npz"))
P = int(mo["dims"].sum())
rows = {}
for variant in ("original", "identity"):
    rows[f"mogonet_{variant} (dF1)"] = [mo[f"{variant}_f1_{r}"] for r in range(R)]
    rows[f"mogonet_{variant} (dNLL)"] = [mo[f"{variant}_nll_{r}"] for r in range(R)]
for k in ("lr_abs_coef", "rf_gini", "anova_f"):
    rows[k] = [rf[f"{k}_{r}"] for r in range(R)]

lines = [f"top-{k}: chance Jaccard = {st.jaccard_chance(P, k):.3f}" for k in KS]
lines += ["", f"{'method':<28} " + " ".join(f"J@{k:<4}" for k in KS) + f" spearman  core30(>={MIN_REPS}/{R}) #union30"]
cores = {}
for name, sc in rows.items():
    js = [st.mean_pairwise_jaccard(sc, k)[0] for k in KS]
    sp = st.mean_pairwise_spearman(sc)[0]
    frac, cnt = st.core_fraction(sc, 30, MIN_REPS)
    cores[name] = {j for j, c in cnt.items() if c >= MIN_REPS}
    lines.append(f"{name:<28} " + " ".join(f"{j:.3f} " for j in js) + f" {sp:.3f}     {frac:.3f}          {len(cnt)}")
lines += ["", "core-set sizes: " + ", ".join(f"{n}={len(c)}" for n, c in cores.items()),
          "Jaccard between core sets (rows/cols in order above):"]
names = list(rows)
for a in names:
    lines.append("  " + " ".join(f"{len(cores[a] & cores[b]) / max(1, len(cores[a] | cores[b])):.2f}" for b in names))
out = "\n".join(lines) + "\n"
dest = os.environ.get("STAB_OUT", os.path.join(ROOT, "results", f"step4_feature_stability_{ds.lower()}.txt"))
open(dest, "w").write(out)
print(out)
