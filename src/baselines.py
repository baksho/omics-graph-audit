"""Step 3: non-graph baselines on the SAME shipped split and the same pre-selected features as MOGONET.

Every method sees exactly the training rows of the shipped split, nothing else; hyper-parameters are
either fixed (stated below) or chosen by 5-fold stratified CV inside the training set (logistic
regression strength C only). The test set is touched once per fitted model, for evaluation.

Methods
  lr_concat / lr_concat_bal : logistic regression on the concatenated views (C by CV, neg. log-loss)
  lr_view1..3               : same, one omics view only (is multi-omics integration doing anything?)
  lr_latefusion             : average of the three per-view logistic-regression probabilities
  rf_concat / rf_concat_bal : random forest, 500 trees, sklearn defaults otherwise
  xgb_concat                : XGBoost, 300 trees, depth 3, lr 0.1, otherwise defaults (not tuned)
  mlp_concat                : sklearn MLP (200, 100), Adam, alpha 1e-3, 500 iterations, no early stopping
"""
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
NUM_CLASS = {"ROSMAP": 2, "BRCA": 5}


def load(root, name):
    d = os.path.join(root, name)
    ytr = np.loadtxt(os.path.join(d, "labels_tr.csv"), delimiter=",").astype(int)
    yte = np.loadtxt(os.path.join(d, "labels_te.csv"), delimiter=",").astype(int)
    Xtr = [np.loadtxt(os.path.join(d, f"{v}_tr.csv"), delimiter=",") for v in (1, 2, 3)]
    Xte = [np.loadtxt(os.path.join(d, f"{v}_te.csv"), delimiter=",") for v in (1, 2, 3)]
    return Xtr, ytr, Xte, yte


def metrics(y, prob, K):
    pred = prob.argmax(1)
    if K == 2:
        return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred), auc=roc_auc_score(y, prob[:, 1]))
    return dict(acc=accuracy_score(y, pred), f1w=f1_score(y, pred, average="weighted"),
                f1m=f1_score(y, pred, average="macro"))


def lr(Xtr, ytr, Xte, balanced=False):
    m = LogisticRegressionCV(Cs=[1e-2, 1e-1, 1, 10, 100], cv=5, scoring="neg_log_loss", max_iter=3000,
                             class_weight="balanced" if balanced else None, n_jobs=1, random_state=0)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)


def run(root, name, seeds=(0, 1, 2, 3, 4)):
    Xtr, ytr, Xte, yte = load(root, name)
    K = NUM_CLASS[name]
    cat_tr, cat_te = np.hstack(Xtr), np.hstack(Xte)
    out = {}

    def rec(method, seed, prob):
        out.setdefault(method, {})[seed] = dict(metrics=metrics(yte, prob, K), prob=prob.tolist())
        print(name, method, "seed", seed, {k: round(v, 3) for k, v in out[method][seed]["metrics"].items()}, flush=True)

    t0 = time.time()
    rec("lr_concat", 0, lr(cat_tr, ytr, cat_te))
    rec("lr_concat_bal", 0, lr(cat_tr, ytr, cat_te, True))
    pv = []
    for v in range(3):
        p = lr(Xtr[v], ytr, Xte[v]); pv.append(p); rec(f"lr_view{v + 1}", 0, p)
    rec("lr_latefusion", 0, np.mean(pv, axis=0))
    print("LR family done", f"{time.time() - t0:.0f}s", flush=True)
    for s in seeds:
        rf = RandomForestClassifier(n_estimators=500, random_state=s, n_jobs=1).fit(cat_tr, ytr)
        rec("rf_concat", s, rf.predict_proba(cat_te))
        rfb = RandomForestClassifier(n_estimators=500, random_state=s, n_jobs=1, class_weight="balanced").fit(cat_tr, ytr)
        rec("rf_concat_bal", s, rfb.predict_proba(cat_te))
        xg = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.1, n_jobs=1, random_state=s,
                           eval_metric="mlogloss", verbosity=0).fit(cat_tr, ytr)
        rec("xgb_concat", s, xg.predict_proba(cat_te))
        mlp = MLPClassifier(hidden_layer_sizes=(200, 100), alpha=1e-3, max_iter=500, random_state=s).fit(cat_tr, ytr)
        rec("mlp_concat", s, mlp.predict_proba(cat_te))
    return out


if __name__ == "__main__":
    res = run(sys.argv[1], sys.argv[2])
    json.dump(res, open(sys.argv[3], "w"))
