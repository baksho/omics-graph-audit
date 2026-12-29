"""Tables for the secondary protocol (validation-selected checkpoint) of the graph variants.

Usage: python scripts/run_valsplit_analysis.py [path/to/mogonet_upstream]
Reads results/vs_<ds>_<variant>.json (written by src/diag_mogonet.py in 'valsplit' mode), writes
results/step5_validation_selected_checkpoint_<ds>.txt. Checks that the metrics recomputed from the stored test probabilities equal the
per-epoch metrics logged during training (accuracy at the selected and at the last epoch).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import analyze_valsplit as av  # noqa: E402
from analyze_step3 import PRIMARY, metric_fns  # noqa: E402

up = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "mogonet_upstream")
RES = os.path.join(ROOT, "results")
ORDER = ["original", "identity", "random", "crossview", "k2", "k5", "k10", "k20"]

for ds in ["ROSMAP", "BRCA"]:
    y = np.loadtxt(f"{up}/{ds}/labels_te.csv", delimiter=",").astype(int)
    K = 2 if ds == "ROSMAP" else 5
    prim = PRIMARY[ds]
    # consistency check against the metrics logged during training
    key = "f1" if ds == "ROSMAP" else "f1m"
    n_checked = 0
    for variant in av.load_vs(RES, ds):
        d = json.load(open(f"{RES}/vs_{ds.lower()}_{variant}.json"))
        P = av.load_vs(RES, ds)[variant]
        for s, o in d.items():
            if "test_prob_all" not in o:
                continue
            i = o["epochs"].index(P[int(s)]["sel_epoch"])
            acc = float(np.mean(P[int(s)]["sel"].argmax(1) == y))
            assert abs(acc - o["test"][i]["acc"]) < 1e-6, (ds, variant, s)
            assert abs(float(np.mean(P[int(s)]["last"].argmax(1) == y)) - o["test"][-1]["acc"]) < 1e-6
            n_checked += 1
    rows, boot, prim, seeds = av.analyse(RES, ds, y)
    rows = sorted(rows, key=lambda r: (ORDER.index(r["variant"]) if r["variant"] in ORDER else 99, r["kind"]))
    pt = {(r["variant"], r["kind"]): r for r in rows}
    lines = [f"{ds}: seeds {seeds}; metric recomputation matched the training log for {n_checked} runs",
             f"primary metric = {prim}; 'sel' = validation-selected checkpoint, 'last' = last epoch on the same 80% of train", ""]
    for r in rows:
        lo, hi = r["prim_ci"]
        extra = f"  epochs {r['sel_epochs']}" if r["sel_epochs"] else ""
        lines.append(f"{r['variant']:<10} {r['kind']:<4} acc={r['acc']:.3f}  {prim}={r[prim]:.3f} [{lo:.3f},{hi:.3f}] sd{r['prim_seedsd']:.3f}"
                     f"  nll={r['nll']:.3f}{extra}")
    lines.append("")
    for kind in ("sel", "last"):
        lines.append(f"paired differences ({kind}), {prim} and NLL, 95% patient-bootstrap CI:")
        pairs = [(v, "original") for v in ORDER[1:] if (v, kind) in pt] + [("random", "identity"), ("original", "identity")]
        for a, b in pairs:
            if (a, kind) not in pt or (b, kind) not in pt:
                continue
            out = []
            for m in (prim, "nll"):
                dpt = pt[(a, kind)][m] - pt[(b, kind)][m]
                lo, hi = av.diff(boot, prim, a, b, kind, m)
                out.append(f"{m} {dpt:+.3f} [{lo:+.3f},{hi:+.3f}]")
            lines.append(f"  {a} - {b}: " + "  ".join(out))
        lines.append("")
    txt = "\n".join(lines)
    open(f"{RES}/step5_validation_selected_checkpoint_{ds.lower()}.txt", "w").write(txt + "\n")
    print(txt)
