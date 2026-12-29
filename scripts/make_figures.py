"""Draw the three README figures (serif fonts, centred titles) from the saved results.

Usage:  python scripts/make_figures.py [path/to/mogonet_upstream]     (default data/mogonet_upstream)
Reads results/step3_main_results_*.txt and the saved test probabilities; writes results/figures/fig_*.png (400 dpi).
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
BLUE, LBLUE, GREEN = "#0072B2", "#56B4E9", "#009E73"      # colour-blind-safe (Okabe-Ito)


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titleweight": "normal", "axes.titlelocation": "center",
        "savefig.dpi": 400, "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out",
    })


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


NICE = {"mogonet_identity": "MOGONET, no graph", "mogonet_random": "MOGONET, random graph",
        "mogonet_crossview": "MOGONET, cross-view graph", "mogonet_k2": "MOGONET, k = 2", "mogonet_k5": "MOGONET, k = 5",
        "mogonet_k10": "MOGONET, k = 10", "mogonet_k20": "MOGONET, k = 20",
        "mogcn": "MoGCN, default", "mogcn_1000ep": "MoGCN, 1000-epoch cap", "mogcn_tuned": "MoGCN, tuned",
        "lr_concat": "LR, all views", "lr_concat_bal": "LR, all views, balanced",
        "lr_view1": "LR, view 1 only", "lr_view2": "LR, view 2 only", "lr_view3": "LR, view 3 only",
        "lr_latefusion": "LR, late fusion", "rf_concat": "Random forest", "rf_concat_bal": "Random forest, balanced",
        "xgb_concat": "XGBoost", "mlp_concat": "MLP",
        "rf_tuned": "Random forest, tuned", "xgb_tuned": "XGBoost, tuned", "mlp_tuned": "MLP, tuned"}


def _parse(path, key):
    out = {}
    for line in open(path):
        m = re.search(r"d%s=([+-]\d\.\d+) \[([+-]\d\.\d+),([+-]\d\.\d+)\]" % key, line)
        if m:
            out[line.split()[0]] = tuple(float(x) for x in m.groups())
    return out


def fig_forest():
    style()
    data = {"ROSMAP": _parse(f"{ROOT}/results/step3_main_results_rosmap.txt", "f1"),
            "BRCA": _parse(f"{ROOT}/results/step3_main_results_brca.txt", "f1m")}
    sty = lambda k: (BLUE, "o") if k.startswith("mogonet") else (BLUE, "D") if k.startswith("mogcn") else (GREEN, "s")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 6.2))
    xl = {"ROSMAP": "Difference in F1 vs MOGONET", "BRCA": "Difference in macro-F1 vs MOGONET"}
    tt = {"ROSMAP": "ROSMAP: no clear winner", "BRCA": "BRCA: some non-graph models win"}
    for ax, ds, L in zip(axes, ["ROSMAP", "BRCA"], "ab"):
        rows = [k for k in NICE if k in data[ds]]
        n = len(rows)
        for i, k in enumerate(rows):
            d, lo, hi = data[ds][k]
            y = n - 1 - i
            c, mk = sty(k)
            ax.plot([lo, hi], [y, y], color=c, lw=1.3, solid_capstyle="butt")
            ax.plot([d], [y], marker=mk, ms=4.5, color=c, mec="white", mew=0.5)
        ax.axvline(0, color="#6B6B6B", lw=0.8, ls="--", zorder=0)
        ax.set_yticks(range(n))
        ax.set_yticklabels([NICE[k] for k in rows][::-1])
        ax.set_xlabel(xl[ds])
        ax.set_title(tt[ds])
        ax.margins(x=0.06, y=0.03)
        panel_letter(ax, L, dx=-0.62)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4.5, lw=1.3, label="MOGONET, graph changed"),
                        Line2D([], [], color=BLUE, marker="D", ms=4.5, lw=1.3, label="MoGCN (another graph model)"),
                        Line2D([], [], color=GREEN, marker="s", ms=4.5, lw=1.3, label="Non-graph model")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2.0)
    return fig


def fig_reliability(upstream):
    style()
    import analyze_step3 as an
    import calibration as cal
    sel = {"ROSMAP": [("mogonet_original", "MOGONET", BLUE, "o", "-"), ("mogonet_identity", "MOGONET, no graph", LBLUE, "^", "--"),
                      ("lr_concat", "Logistic reg.", GREEN, "s", ":")],
           "BRCA": [("mogonet_original", "MOGONET", BLUE, "o", "-"), ("mogonet_identity", "MOGONET, no graph", LBLUE, "^", "--"),
                    ("mlp_concat", "MLP", GREEN, "s", ":")]}
    titles = {"ROSMAP": "ROSMAP: MOGONET is poorly calibrated", "BRCA": "BRCA: dropping the graph makes it worse"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, ds, L in zip(axes, ["ROSMAP", "BRCA"], "ab"):
        y = np.loadtxt(f"{upstream}/{ds}/labels_te.csv", delimiter=",").astype(int)
        P = an.load_probs(f"{ROOT}/results", ds)
        ax.plot([0, 1], [0, 1], color="#6B6B6B", lw=0.8, ls="--", zorder=0)
        for key, lab, col, mk, ls in sel[ds]:
            conf = np.concatenate([p.max(1) for p in P[key].values()])
            hit = np.concatenate([(p.argmax(1) == y).astype(float) for p in P[key].values()])
            idx = np.clip(np.digitize(conf, np.linspace(0, 1, 11)[1:-1], right=True), 0, 9)
            xs, ys = [], []
            for b in range(10):
                m = idx == b
                if m.sum() >= 15:
                    xs.append(conf[m].mean())
                    ys.append(hit[m].mean())
            nllv = np.mean([cal.nll(y, p) for p in P[key].values()])
            ax.plot(xs, ys, color=col, marker=mk, ms=4.5, ls=ls, lw=1.3, label=f"{lab} (NLL {nllv:.2f})")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Predicted confidence")
        ax.set_ylabel("Observed accuracy")
        ax.set_title(titles[ds])
        ax.legend(loc="upper left", fontsize=8)
        panel_letter(ax, L)
    fig.tight_layout()
    return fig


def fig_architecture():
    style()
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, fontweight="bold" if bold else "normal",
                linespacing=1.15)

    def arrow(x0, y0, x1, y1, col="#444444"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, shrinkA=0, shrinkB=0))

    def head(y, text):
        ax.text(50, y, text, fontsize=9, fontweight="bold", va="top", ha="center")

    head(59, "MOGONET pipeline (Wang et al. 2021), trained on the shipped train split")
    Y, H = 38, 13
    box(1, Y, 14, H, "Omics views 1-3\n(patients x\nfeatures)", "#FFFFFF", BLUE)
    box(21, Y, 21, H, "One patient-similarity\ngraph per view\n(cosine, k edges\nper patient)", "#DCEBF7", BLUE, True)
    box(48, Y, 14, H, "3-layer graph\nconvolutional\nnetwork per view", "#FFFFFF", BLUE)
    box(68, Y, 13, H, "Class\nprobabilities\nper view", "#FFFFFF", BLUE)
    box(87, Y, 12, H, "VCDN fusion\n-> final class", "#FFFFFF", BLUE)
    for a, b in [(15.8, 20.2), (42.8, 47.2), (62.8, 67.2), (81.8, 86.2)]:
        arrow(a, Y + H / 2, b, Y + H / 2)
    head(34, "Audit 1: swap the graph")
    GY, GH = 17, 11
    xs = [1, 26, 51, 76]
    for x, t in zip(xs, ["No edges\n(MLP encoders)", "Random edges\n(degrees kept)", "Edges built from\nanother view",
                         "Fewer or more\nedges (k = 2-20)"]):
        box(x, GY, 22, GH, t, "#EAF4FB", LBLUE)
        ax.plot([x + 11, x + 11], [GY + GH + 0.4, 31], color=LBLUE, lw=1.0)
    ax.plot([xs[0] + 11, xs[-1] + 11], [31, 31], color=LBLUE, lw=1.0)
    arrow(31, 31, 31, Y - 0.6, LBLUE)
    head(13.5, "Audit 2: non-graph models on the same features   |   Audit 3: calibration and stability")
    for x, t in [(1, "Logistic\nregression"), (19, "Random\nforest"), (37, "XGBoost"), (55, "MLP")]:
        box(x, 1, 15, 7.5, t, "#E3F4EE", GREEN)
    box(75, 1, 24, 7.5, "NLL, ECE, reliability;\nzero-out importance overlap", "#FFFFFF", "#444444")
    return fig


if __name__ == "__main__":
    up = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "mogonet_upstream")
    out = os.path.join(ROOT, "results", "figures")
    os.makedirs(out, exist_ok=True)
    for name, fig in [("fig_forest", fig_forest()), ("fig_reliability", fig_reliability(up)), ("fig_architecture", fig_architecture())]:
        fig.savefig(os.path.join(out, name + ".png"))
        plt.close(fig)
        print("wrote", name)
