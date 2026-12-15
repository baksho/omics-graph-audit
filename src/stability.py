"""Step 4b: stability of feature importance under training-set resampling.

Perturbation (one replicate r = 0..R-1): train on a stratified 80% subsample of the shipped training set
(the same subsample and seed as the `valsplit` runs of step 2: train_test_split(..., random_state=r)).
Importance is always computed against the SHIPPED TEST set (as in upstream MOGONET). Stability = agreement of
the importance rankings between replicates.

MOGONET importance (upstream `feat_importance.cal_feat_imp`): zero feature j of view i in the train and test
matrices, rebuild that view's patient graph from the modified training data (k fixed), re-predict the test set,
importance = (drop in test F1) * dim(view i). Because F1 is discrete this gives many exact ties, so we also
report the drop in test negative log-likelihood (continuous), scaled by the same dim(view i):
    imp_nll(i, j) = (NLL_without_feature - NLL_base) * dim(view i).
For the no-graph variant (`identity`) the graph is not rebuilt (it is the identity either way).

Non-MOGONET references (computed on the same 80% subsample, same features):
    lr_abs_coef : sum over classes of |coef| of the CV-selected logistic regression on concatenated features
    rf_gini     : impurity importance of a 500-tree random forest
    anova_f     : univariate ANOVA F statistic (no model at all)
"""
import os
import sys
from itertools import combinations

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_mogonet as dg  # noqa: E402  (also puts third_party/mogonet on the path)
import repro_mogonet as rm  # noqa: E402
import train_test as up  # noqa: E402
from utils import cal_adj_mat_parameter, gen_test_adj_mat_tensor  # noqa: E402

EPS = 1e-12


def _f1(y, prob, K):
    return f1_score(y, prob.argmax(1)) if K == 2 else f1_score(y, prob.argmax(1), average="macro")


def _nll(y, prob):
    return float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], EPS, 1.0))))


def importance_zero_out(md, V, K, adj_k, rebuild=True):
    """Per-view arrays of raw drops (no dim scaling): dict(f1=[...], nll=[...]) plus base metrics.

    V is the test-type view dict from diag_mogonet.make_view (V['tr'], V['trev'], V['idx'], V['adj_te'], V['y_ev']).
    The input tensors are restored after every feature; V itself is not modified."""
    tr = [x.clone() for x in V["tr"]]
    trev = [x.clone() for x in V["trev"]]
    adj_te = list(V["adj_te"])
    idx, y = V["idx"], V["y_ev"]
    with torch.no_grad():
        p0 = up.test_epoch(trev, adj_te, idx["te"], md)
        f1_0, nll_0 = _f1(y, p0, K), _nll(y, p0)
        out = dict(f1=[], nll=[], base_f1=f1_0, base_nll=nll_0)
        for i in range(len(tr)):
            d = tr[i].shape[1]
            df1, dnll = np.zeros(d), np.zeros(d)
            for j in range(d):
                c_tr, c_trev = tr[i][:, j].clone(), trev[i][:, j].clone()
                tr[i][:, j] = 0
                trev[i][:, j] = 0
                adj_i = adj_te
                if rebuild:
                    par = cal_adj_mat_parameter(adj_k, tr[i], "cosine")
                    adj_i = list(adj_te)
                    adj_i[i] = gen_test_adj_mat_tensor(trev[i], idx, par, "cosine")
                p = up.test_epoch(trev, adj_i, idx["te"], md)
                df1[j] = f1_0 - _f1(y, p, K)
                dnll[j] = _nll(y, p) - nll_0
                tr[i][:, j] = c_tr
                trev[i][:, j] = c_trev
            out["f1"].append(df1)
            out["nll"].append(dnll)
    return out


def scaled(imp_views, dims):
    """Concatenate per-view raw importances after upstream's dim(view) scaling."""
    return np.concatenate([a * d for a, d in zip(imp_views, dims)])


def load_author_models(md, folder):
    for k in md:
        md[k].load_state_dict(torch.load(os.path.join(folder, k + ".pth"), map_location="cpu"))
    return md


def upstream_reference_f1(md, data_folder, k, adj_parameter_views=(1, 2, 3)):
    """Re-implementation of upstream cal_feat_imp loop (all views' graphs rebuilt each time), F1 only, for tests."""
    view_list = list(adj_parameter_views)
    K = len(np.unique(np.loadtxt(os.path.join(data_folder, "labels_tr.csv"), delimiter=",")))
    tr, trev, idx, labels = up.prepare_trte_data(data_folder, view_list)
    adj_tr, adj_te = up.gen_trte_adj_mat(tr, trev, idx, k)
    with torch.no_grad():
        p = up.test_epoch(trev, adj_te, idx["te"], md)
        f1 = _f1(labels[idx["te"]], p, K)
        res = []
        for i in range(len(tr)):
            imp = np.zeros(tr[i].shape[1])
            for j in range(tr[i].shape[1]):
                a, b = tr[i][:, j].clone(), trev[i][:, j].clone()
                tr[i][:, j] = 0
                trev[i][:, j] = 0
                adj_tr, adj_te = up.gen_trte_adj_mat(tr, trev, idx, k)
                pt = up.test_epoch(trev, adj_te, idx["te"], md)
                imp[j] = f1 - _f1(labels[idx["te"]], pt, K)
                tr[i][:, j] = a
                trev[i][:, j] = b
            res.append(imp)
    return res


# ----- stability metrics -------------------------------------------------------------------------------------------
def topk_set(score, k):
    """Indices of the k largest scores; ties broken by a stable sort on the index (deterministic)."""
    order = np.lexsort((np.arange(len(score)), -np.asarray(score)))
    return set(order[:k].tolist())


def mean_pairwise_jaccard(scores, k):
    sets = [topk_set(s, k) for s in scores]
    js = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
    return float(np.mean(js)), js


def mean_pairwise_spearman(scores):
    rs = [spearmanr(a, b).correlation for a, b in combinations(scores, 2)]
    return float(np.nanmean(rs)), rs


def jaccard_chance(P, k):
    """Expected Jaccard of two independent uniformly random k-subsets of P items (exact, hypergeometric)."""
    from math import comb
    e = 0.0
    for o in range(0, k + 1):
        pr = comb(k, o) * comb(P - k, k - o) / comb(P, k)
        e += pr * o / (2 * k - o)
    return e


def core_fraction(scores, k, min_reps):
    """Share of the union of top-k sets that appears in at least `min_reps` replicates."""
    sets = [topk_set(s, k) for s in scores]
    cnt = {}
    for s in sets:
        for j in s:
            cnt[j] = cnt.get(j, 0) + 1
    return sum(c >= min_reps for c in cnt.values()) / len(cnt), cnt


# ----- non-MOGONET references ---------------------------------------------------------------------------------------
def reference_scores(Xtr_cat, ytr, rows, seed):
    X, y = Xtr_cat[rows], ytr[rows]
    lrm = LogisticRegressionCV(Cs=[1e-2, 1e-1, 1, 10, 100], cv=5, scoring="neg_log_loss", max_iter=3000,
                               n_jobs=1, random_state=0).fit(X, y)
    rf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=1).fit(X, y)
    F, _ = f_classif(X, y)
    return dict(lr_abs_coef=np.abs(lrm.coef_).sum(0), rf_gini=rf.feature_importances_, anova_f=np.nan_to_num(F))
