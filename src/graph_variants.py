"""Graph controls for MOGONET-style patient-similarity graphs (step 3).

A "view" dict (see diag_mogonet.make_view) holds, per omics view, the training adjacency `adj_tr`
(n_tr x n_tr) and the evaluation adjacency `adj_te` ((n_tr+n_ev) x (n_tr+n_ev); train-train block empty,
train<->eval cross edges only, as in upstream). Variants:

  original  : unchanged (cosine kNN, k from upstream per dataset)
  kK        : same construction with K average edges per node (set in make_view, not here)
  identity  : no edges at all (self loops only) -> every GCN layer is a plain linear layer, i.e. MLP
              encoders feeding the same VCDN
  random    : degree- and weight-preserving random graph. Train nodes are relabelled by a random
              permutation pi in the adjacency only (A'[i,j] = A[pi(i), pi(j)]; evaluation nodes keep their
              index so each is attached to the neighbourhood of random training patients). The same pi is
              used for the training graph and every evaluation graph of one view, so the model sees one
              consistent graph. Independent pi per omics view.
  crossview : view v uses the graph that was built from view v+1 (cyclic). Same patients, graph from
              another omics layer.
"""
import numpy as np
import torch

from utils import to_sparse


def _dense(a):
    return a.to_dense() if a.is_sparse else a


def apply_variant(views, variant, seed):
    """Modify `views` (list of view dicts sharing the same training nodes) in place."""
    if variant == "original" or variant.startswith("k"):
        return
    n_views = len(views[0]["adj_tr"])
    n_tr = views[0]["tr"][0].shape[0]
    if variant == "identity":
        for V in views:
            V["adj_tr"] = [to_sparse(torch.eye(n_tr)) for _ in range(n_views)]
            n_all = V["trev"][0].shape[0]
            V["adj_te"] = [to_sparse(torch.eye(n_all)) for _ in range(n_views)]
    elif variant == "random":
        rs = np.random.RandomState(10_000 + seed)
        perms = [rs.permutation(n_tr) for _ in range(n_views)]
        for V in views:
            n_all = V["trev"][0].shape[0]
            new_tr, new_te = [], []
            for v in range(n_views):
                p = perms[v]
                A = _dense(V["adj_tr"][v])
                new_tr.append(to_sparse(A[p][:, p].contiguous()))
                idx = torch.from_numpy(np.concatenate([p, np.arange(n_tr, n_all)])).long()
                B = _dense(V["adj_te"][v])
                new_te.append(to_sparse(B[idx][:, idx].contiguous()))
            V["adj_tr"], V["adj_te"] = new_tr, new_te
    elif variant == "crossview":
        for V in views:
            V["adj_tr"] = V["adj_tr"][1:] + V["adj_tr"][:1]
            V["adj_te"] = V["adj_te"][1:] + V["adj_te"][:1]
    else:
        raise ValueError(variant)
