"""Regenerate the main result tables from the stored test probabilities.

Usage: python scripts/run_analysis.py [path/to/mogonet_upstream]
Environment: RESULTS_DIR (inputs, default results/), ANALYSIS_OUT (outputs, default RESULTS_DIR).
Writes:
  step3_main_results_<ds>.txt          accuracy / primary metric / AUC or weighted F1 with patient-bootstrap CIs, paired difference vs MOGONET
  step4_calibration_<ds>.txt      NLL, Brier, ECE with CIs
  step5_random_vs_no_graph_paired_tests.txt   direct paired tests between the graph controls
Everything uses the same bootstrap seed (0) and B=2000 as the library functions in src/.
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import analyze_step3 as a3  # noqa: E402
import calibration as cal  # noqa: E402
import paired as pr  # noqa: E402

up = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "mogonet_upstream")
RES = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
OUT = os.environ.get("ANALYSIS_OUT", RES)
os.makedirs(OUT, exist_ok=True)
paired_txt = []
for ds in ["ROSMAP", "BRCA"]:
    y = np.loadtxt(f"{up}/{ds}/labels_te.csv", delimiter=",").astype(int)
    open(f"{OUT}/step3_main_results_{ds.lower()}.txt", "w").write(a3.fmt(a3.table(RES, ds, y), ds) + "\n")
    open(f"{OUT}/step4_calibration_{ds.lower()}.txt", "w").write(cal.fmt(cal.table(RES, ds, y)) + "\n")
    pairs = [("mogonet_random", "mogonet_identity"), ("mogonet_original", "mogonet_identity"), ("mogonet_random", "mogonet_original")]
    paired_txt.append(ds + "\n" + pr.fmt(pr.paired(RES, ds, y, pairs)))
    print(ds, "done", flush=True)
open(f"{OUT}/step5_random_vs_no_graph_paired_tests.txt", "w").write("\n\n".join(paired_txt))
