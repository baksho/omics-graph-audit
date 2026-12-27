"""MoGCN (Li et al. 2022, Front. Genet. 13:806842) on the same shipped splits, features and seeds as the MOGONET audit.

Upstream code (github.com/Lifoof/MoGCN, commit b44c268) is imported, not re-implemented, for the two networks:
  autoencoder_model.MMAE  and  gcn_model.GCN
What is re-implemented here (a few lines each, because the upstream CLI scripts write model files with Windows path
handling and call deprecated NumPy aliases) is only the glue, copied from upstream's defaults:
  1. MMAE (latent 100, view weights a=0.6 b=0.1 c=0.3, 100 epochs, batch 32, Adam lr 1e-3), trained on the features of
     ALL patients (train + test, no labels). This is what upstream does (AE_run.py); it is transductive and unsupervised.
  2. Patient network = SNF over the three views of ALL patients (K=20, mu=0.5, sqeuclidean; snfpy). Also unsupervised.
  3. Adjacency = SNF matrix with entries < 0.005 set to 0, binarised, row-normalised (D^-1 A)   [utils.load_data].
  4. GCN (hidden 64, dropout 0.5, Adam lr 1e-3, weight decay 0.01, <=150 epochs), cross-entropy on TRAIN nodes only;
     checkpoint = epoch of lowest TRAIN loss, patience 20   [GCN_run.py mode 1].
No hyper-parameter is tuned. Test labels are never used. Output: softmax probabilities of the test patients per seed.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
# MoGCN's own files are vendored in third_party/mogcn (MIT, unmodified); snfpy (LGPL) is cloned at a pinned commit by scripts/fetch_data.sh --mogcn
MOGCN = os.environ.get("MOGCN_DIR", os.path.join(ROOT, "third_party", "mogcn"))   # vendored, unmodified upstream files
SNFPY = os.environ.get("SNFPY_DIR", os.path.join(ROOT, "data", "snfpy"))   # pure-python source, imported in place
for p in (MOGCN, SNFPY):
    sys.path.insert(0, p)
import sklearn.utils.validation as _skv  # noqa: E402
import functools  # noqa: E402

# snfpy (2019) passes `force_all_finite`, renamed `ensure_all_finite` in recent scikit-learn. Compatibility shim only;
# the snfpy source on disk is untouched and its numerical code is not changed.
_orig_check_array = _skv.check_array


@functools.wraps(_orig_check_array)
def _check_array_compat(*a, **k):
    if "force_all_finite" in k:
        k["ensure_all_finite"] = k.pop("force_all_finite")
    return _orig_check_array(*a, **k)


_skv.check_array = _check_array_compat
import snf  # noqa: E402
import snf.compute as _snfc  # noqa: E402
_snfc.check_array = _check_array_compat
from autoencoder_model import MMAE  # noqa: E402
from gcn_model import GCN  # noqa: E402

K_CLASSES = {"ROSMAP": 2, "BRCA": 5}


def load_views(folder):
    tr = [np.loadtxt(os.path.join(folder, f"{v}_tr.csv"), delimiter=",") for v in (1, 2, 3)]
    te = [np.loadtxt(os.path.join(folder, f"{v}_te.csv"), delimiter=",") for v in (1, 2, 3)]
    y_tr = np.loadtxt(os.path.join(folder, "labels_tr.csv"), delimiter=",").astype(int)
    y_te = np.loadtxt(os.path.join(folder, "labels_te.csv"), delimiter=",").astype(int)
    views = [np.concatenate([a, b], 0) for a, b in zip(tr, te)]   # train rows first, then test rows
    return views, y_tr, y_te


def build_adj(views, threshold=0.005):
    aff = snf.make_affinity([v.astype(np.float64) for v in views], metric="sqeuclidean", K=20, mu=0.5)
    fused = snf.snf(aff, K=20)
    m = fused.copy()
    m[m < threshold] = 0
    exist = (m != 0) * 1.0
    deg = exist.sum(1)
    assert (deg > 0).all(), "isolated node after thresholding"
    return exist / deg[:, None], fused


def train_latent(views, seed):
    """Seed, train upstream's MMAE on ALL patients (no labels) and return the 100-d latent matrix z (n_all, 100).
    Split out of run_seed unchanged so that src/tune_mogcn.py can reuse it; the RNG stream is the same as before."""
    torch.manual_seed(seed); np.random.seed(seed)
    in_feas = [v.shape[1] for v in views]
    X = torch.tensor(np.concatenate(views, 1), dtype=torch.float)
    loader = Data.DataLoader(Data.TensorDataset(X, torch.zeros(len(X))), batch_size=32, shuffle=True)
    ae = MMAE(in_feas, latent_dim=100, a=0.6, b=0.1, c=0.3)
    # upstream train_MMAE writes snapshot files to the relative path model/AE/ and prints every epoch:
    # run it inside a throw-away directory and silence it
    import contextlib, io, tempfile
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "model", "AE")); os.makedirs(os.path.join(tmp, "result"))
        os.chdir(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ae.train(); ae.train_MMAE(loader, learning_rate=1e-3, device=torch.device("cpu"), epochs=100); ae.eval()
        finally:
            os.chdir(cwd)
    with torch.no_grad():
        z, *_ = ae.forward(X[:, :in_feas[0]], X[:, in_feas[0]:in_feas[0] + in_feas[1]], X[:, in_feas[0] + in_feas[1]:])
    return z


def run_seed(views, y_tr, y_te, adj, K, seed, max_epochs=150):
    z = train_latent(views, seed)
    A = torch.tensor(adj, dtype=torch.float)
    n_tr = len(y_tr)
    lab = torch.tensor(np.concatenate([y_tr, y_te]), dtype=torch.long)
    idx_tr = torch.arange(n_tr)
    gcn = GCN(n_in=100, n_hid=64, n_out=K, dropout=0.5)
    opt = torch.optim.Adam(gcn.parameters(), lr=1e-3, weight_decay=0.01)
    best, best_ep, bad, best_state = 1000.0, 0, 0, None
    for ep in range(max_epochs):
        gcn.train(); opt.zero_grad()
        out = gcn(z, A)
        loss = F.cross_entropy(out[idx_tr], lab[idx_tr])
        loss.backward(); opt.step()
        if loss.item() < best:
            best, best_ep, bad = loss.item(), ep, 0
            best_state = {k: v.clone() for k, v in gcn.state_dict().items()}   # state after this epoch's update, as upstream saves
        else:
            bad += 1
        if bad == 20:
            break
    gcn.load_state_dict(best_state); gcn.eval()
    with torch.no_grad():
        prob = F.softmax(gcn(z, A), 1)[n_tr:].numpy()
    return prob, best_ep, ep


def metrics(y, p, K):
    pred = p.argmax(1)
    d = dict(acc=accuracy_score(y, pred))
    if K == 2:
        d.update(f1=f1_score(y, pred), auc=roc_auc_score(y, p[:, 1]))
    else:
        d.update(f1w=f1_score(y, pred, average="weighted"), f1m=f1_score(y, pred, average="macro"))
    return d


if __name__ == "__main__":
    data_root, ds, seeds, outp = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")], sys.argv[4]
    torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
    K = K_CLASSES[ds]
    views, y_tr, y_te = load_views(os.path.join(data_root, ds))
    for i, v in enumerate(views):
        print(f"view{i+1}: shape {v.shape}, min {v.min():.3f}, max {v.max():.3f}", flush=True)
    adj, fused = build_adj(views)
    print("SNF built; edges/node after threshold: mean %.1f min %d max %d" % ((adj > 0).sum(1).mean(), (adj > 0).sum(1).min(), (adj > 0).sum(1).max()), flush=True)
    method = os.environ.get("MOGCN_NAME", "mogcn")   # default config = "mogcn"; sensitivity runs use another name
    out = {method: {}}
    for s in seeds:
        t0 = time.time()
        prob, best_ep, last_ep = run_seed(views, y_tr, y_te, adj, K, s, int(os.environ.get('MOGCN_EPOCHS', '150')))
        out[method][str(s)] = dict(prob=np.round(prob, 6).tolist(), best_epoch=best_ep, stop_epoch=last_ep)
        print(ds, "seed", s, {k: round(v, 3) for k, v in metrics(y_te, prob, K).items()}, "best_ep", best_ep, "stop", last_ep, f"{time.time()-t0:.0f}s", flush=True)
        json.dump(out, open(outp, "w"))
