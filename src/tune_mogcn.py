"""Step 6b: tune MoGCN's main settings on TRAINING data only, then evaluate once on the shipped test set.

What is tuned (grid, 7 x 2 x 2 x 2 = 56 configurations; MoGCN's own defaults are one grid point):
  threshold     adjacency threshold on the fused SNF matrix (default 0.005)   {0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.01}
  hidden        GCN hidden units (default 64)                                 {64, 128}
  weight_decay  Adam weight decay (default 0.01)                              {0.01, 0.001}
  max_epochs    cap on GCN epochs (default 150)                               {150, 1000}
Fixed as upstream: autoencoder (latent 100, 100 epochs), SNF (K=20, mu=0.5), dropout 0.5, lr 1e-3, checkpoint = lowest
training loss with patience 20. A threshold that leaves a patient without any neighbour is infeasible and is skipped.

Selection rule (fixed before any result was seen): 5-fold stratified CV inside the shipped training set (random_state=0).
In each fold the GCN is fitted with the labels of the fold-train patients only (all patients stay in the graph, as in
MoGCN's transductive setup; the test labels are never used); the score is F1 (ROSMAP) or macro-F1 (BRCA) on the fold's
held-out training patients, averaged over folds and over two autoencoder seeds (0, 1). NLL breaks near-ties: among
configurations within 0.005 of the best score the one with the lowest mean NLL wins.
The chosen configuration is then run with seeds 0..4 exactly like the default (autoencoder retrained per seed, fitted on
all training patients, test set used once) -> results/mogcn_tuned_<ds>.json (method name "mogcn_tuned").
Usage: python src/tune_mogcn.py <upstream_dir> ROSMAP|BRCA
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mogcn_compare as mc  # noqa: E402  (sets up the vendored MoGCN, snfpy and the scikit-learn shim)
from gcn_model import GCN  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TIE = 0.005
GRID = dict(threshold=[0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.01], hidden=[64, 128], weight_decay=[0.01, 0.001], max_epochs=[150, 1000])
DEFAULT = dict(threshold=0.005, hidden=64, weight_decay=0.01, max_epochs=150)


def adj_from_fused(fused, threshold):
    m = fused.copy()
    m[m < threshold] = 0
    exist = (m != 0) * 1.0
    deg = exist.sum(1)
    if not (deg > 0).all():
        return None
    return exist / deg[:, None]


def fit_predict(z, A, lab, idx_fit, cfg, K, reseed=None):
    """GCN on latent z, row-normalised adjacency A; fitted on nodes idx_fit; returns softmax probs of ALL nodes at the
    checkpoint with the lowest fit-loss (patience 20). reseed=None continues the RNG stream (as mogcn_compare.run_seed)."""
    if reseed is not None:
        torch.manual_seed(reseed)
    gcn = GCN(n_in=100, n_hid=cfg["hidden"], n_out=K, dropout=0.5)
    opt = torch.optim.Adam(gcn.parameters(), lr=1e-3, weight_decay=cfg["weight_decay"])
    best, best_ep, bad, best_state = 1000.0, 0, 0, None
    for ep in range(cfg["max_epochs"]):
        gcn.train(); opt.zero_grad()
        out = gcn(z, A)
        loss = F.cross_entropy(out[idx_fit], lab[idx_fit])
        loss.backward(); opt.step()
        if loss.item() < best:
            best, best_ep, bad = loss.item(), ep, 0
            best_state = {k: v.clone() for k, v in gcn.state_dict().items()}
        else:
            bad += 1
        if bad == 20:
            break
    gcn.load_state_dict(best_state); gcn.eval()
    with torch.no_grad():
        return F.softmax(gcn(z, A), 1).numpy(), best_ep, ep


def score(y, p, K):
    pred = p.argmax(1)
    return f1_score(y, pred) if K == 2 else f1_score(y, pred, average="macro")


def nll(y, p):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def main(upstream, ds):
    torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
    K = mc.K_CLASSES[ds]
    views, y_tr, y_te = mc.load_views(os.path.join(upstream, ds))
    n_tr = len(y_tr)
    lab = torch.tensor(np.concatenate([y_tr, y_te]), dtype=torch.long)
    _, fused = mc.build_adj(views)          # fused SNF matrix over all patients (unsupervised), threshold applied per config
    zs = {s: mc.train_latent(views, s) for s in (0, 1)}
    # self-test: the default configuration reproduces mogcn_compare.run_seed bit for bit (seed 0, fit on all train nodes)
    adj0, _ = mc.build_adj(views)
    p_ref, be_ref, _ = mc.run_seed(views, y_tr, y_te, adj0, K, 0, 150)
    z0 = mc.train_latent(views, 0)
    p_chk, be_chk, _ = fit_predict(z0, torch.tensor(adj_from_fused(fused, DEFAULT["threshold"]), dtype=torch.float), lab,
                                   torch.arange(n_tr), DEFAULT, K)
    assert np.allclose(p_chk[n_tr:], p_ref, atol=1e-6) and be_chk == be_ref, "default config does not reproduce run_seed"
    print("self-test passed: default config reproduces mogcn_compare.run_seed", flush=True)

    skf = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n_tr), y_tr))
    rows, lines, t0 = [], [], time.time()
    keys = list(GRID)
    for vals in itertools.product(*[GRID[k] for k in keys]):
        cfg = dict(zip(keys, vals))
        adj = adj_from_fused(fused, cfg["threshold"])
        if adj is None:
            lines.append(f"    {json.dumps(cfg)}  infeasible (isolated patient)")
            continue
        A = torch.tensor(adj, dtype=torch.float)
        sc, nl = [], []
        for s, z in zs.items():
            for f, (tr, va) in enumerate(skf):
                p, _, _ = fit_predict(z, A, lab, torch.tensor(tr), cfg, K, reseed=10_000 + 10 * s + f)
                sc.append(score(y_tr[va], p[va], K)); nl.append(nll(y_tr[va], p[va]))
        rows.append((cfg, float(np.mean(sc)), float(np.mean(nl)), float((adj > 0).sum(1).mean())))
        print(ds, cfg, "cv %.3f nll %.3f edges/node %.1f" % rows[-1][1:], f"{time.time() - t0:.0f}s", flush=True)
    best = max(r[1] for r in rows)
    chosen = min([r for r in rows if best - r[1] <= TIE], key=lambda r: r[2])
    cfg = chosen[0]
    head = [f"{ds}: MoGCN tuning, 5-fold CV inside the training set ({n_tr} patients), 2 autoencoder seeds, primary = "
            f"{'F1' if K == 2 else 'macro-F1'}, NLL breaks near-ties (within {TIE}); {len(rows)} feasible configurations"]
    table = [f"  {'*' if r[0] == cfg else ' '} {json.dumps(r[0])}  cv {r[1]:.3f}  nll {r[2]:.3f}  edges/node {r[3]:.1f}"
             for r in sorted(rows, key=lambda r: -r[1])]
    dflt = [r for r in rows if r[0] == DEFAULT]
    tail = [f"  default {json.dumps(DEFAULT)}: cv {dflt[0][1]:.3f}  nll {dflt[0][2]:.3f}" if dflt else "  default infeasible",
            f"  chosen: {json.dumps(cfg)}  (cv {chosen[1]:.3f}, nll {chosen[2]:.3f})"]
    open(os.path.join(ROOT, "results", f"step6_tuning_{ds.lower()}_mogcn.txt"), "w").write(
        "\n".join(head + table + (["  infeasible:"] + lines if lines else []) + tail) + "\n")
    print("\n".join(head + tail), flush=True)

    A = torch.tensor(adj_from_fused(fused, cfg["threshold"]), dtype=torch.float)
    res = {"mogcn_tuned": {}}
    for seed in range(5):
        z = mc.train_latent(views, seed)
        p, be, last = fit_predict(z, A, lab, torch.arange(n_tr), cfg, K)
        res["mogcn_tuned"][str(seed)] = dict(prob=np.round(p[n_tr:], 6).tolist(), best_epoch=be, stop_epoch=last)
        print(ds, "tuned seed", seed, {k: round(v, 3) for k, v in mc.metrics(y_te, p[n_tr:], K).items()}, "best_ep", be, flush=True)
    json.dump(res, open(os.path.join(ROOT, "results", f"mogcn_tuned_{ds.lower()}.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
