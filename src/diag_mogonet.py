"""Step 2 diagnostics: per-epoch curves and validation-based checkpoint selection for MOGONET.

Two modes (same upstream model, loop and hyper-parameters as src/repro_mogonet.py):
  full     : train on the whole shipped training set, log TEST metrics every `eval_every` epochs.
             Purpose: measure epoch-to-epoch noise and what a TEST-selected checkpoint would score
             (a diagnostic of how optimistic test-selected numbers are; never a reported result).
  valsplit : hold out 20% of the shipped training set (stratified, seeded) as validation, train on the
             remaining 80%, log VAL and TEST metrics every `eval_every` epochs. Test graph edges go to
             the 80% training patients only. A checkpoint can then be chosen on validation alone.

Evaluation sets are always evaluated in separate graphs (val and test never share a graph), so no
information flows between evaluation patients.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repro_mogonet as rm  # noqa: E402
import graph_variants as gv  # noqa: E402
import train_test as up  # noqa: E402
from models import init_model_dict, init_optim  # noqa: E402
from utils import one_hot_tensor, cal_sample_weight  # noqa: E402


def make_view(D, tr_rows, ev_rows, adj_parameter=None):
    """Training graph over `tr_rows` and a test-type graph from `ev_rows` to `tr_rows`.
    Rows index the concatenated [shipped-train ; shipped-test] matrices in D['data_trte']."""
    X = D["data_trte"]
    tr = [x[tr_rows].clone() for x in X]
    trev = [torch.cat([x[tr_rows], x[ev_rows]], 0) for x in X]
    n_tr, n_ev = len(tr_rows), len(ev_rows)
    idx = {"tr": list(range(n_tr)), "te": list(range(n_tr, n_tr + n_ev))}
    adj_tr, adj_te = up.gen_trte_adj_mat(tr, trev, idx, adj_parameter or D["cfg"]["adj_parameter"])
    return dict(tr=tr, trev=trev, idx=idx, adj_tr=adj_tr, adj_te=adj_te,
                y_tr=D["labels"][tr_rows], y_ev=D["labels"][ev_rows])


def run(D, seed, mode, eval_every=10, hp=rm.HP, variant="original", keep_model=False):
    n_tr_ship = len(D["idx"]["tr"])
    ship_tr = np.arange(n_tr_ship)
    test_rows = np.array(D["idx"]["te"])
    y_ship = D["labels"][ship_tr]
    if mode == "full":
        tr_rows, val_rows = ship_tr, None
    else:
        tr_rows, val_rows = train_test_split(ship_tr, test_size=0.2, stratify=y_ship, random_state=seed)
        tr_rows, val_rows = np.sort(tr_rows), np.sort(val_rows)
        assert set(tr_rows).isdisjoint(val_rows) and set(tr_rows) | set(val_rows) == set(ship_tr)
    assert max(tr_rows) < n_tr_ship and min(test_rows) >= n_tr_ship  # test rows never in training pool
    k_override = int(variant[1:]) if variant.startswith("k") else None
    V_test = make_view(D, tr_rows, test_rows, k_override)
    V_val = make_view(D, tr_rows, val_rows, k_override) if val_rows is not None else None
    gv.apply_variant([v for v in (V_test, V_val) if v is not None], variant, seed)
    K = D["cfg"]["num_class"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    lab_t = torch.LongTensor(V_test["y_tr"])
    onehot = one_hot_tensor(lab_t, K)
    w = torch.FloatTensor(cal_sample_weight(V_test["y_tr"], K))
    dim_list = [x.shape[1] for x in V_test["tr"]]
    md = init_model_dict(len(rm.VIEWS), K, dim_list, D["cfg"]["dim_he_list"], K ** len(rm.VIEWS))
    optim = init_optim(len(rm.VIEWS), md, hp["lr_e_pretrain"], hp["lr_c"])
    for _ in range(hp["num_epoch_pretrain"]):
        up.train_epoch(V_test["tr"], V_test["adj_tr"], lab_t, onehot, w, md, optim, train_VCDN=False)
    optim = init_optim(len(rm.VIEWS), md, hp["lr_e"], hp["lr_c"])
    out = dict(epochs=[], test=[], val=[], val_rows=None if val_rows is None else val_rows.tolist())
    for epoch in range(hp["num_epoch"] + 1):
        up.train_epoch(V_test["tr"], V_test["adj_tr"], lab_t, onehot, w, md, optim)
        if epoch % eval_every == 0:
            with torch.no_grad():
                p = up.test_epoch(V_test["trev"], V_test["adj_te"], V_test["idx"]["te"], md)
                out["test"].append(rm.metrics(V_test["y_ev"], p, K))
                if epoch == hp["num_epoch"]:
                    out["test_prob_last"] = p.tolist()  # softmax probabilities of the last-epoch model (for calibration)
                if V_val is not None:
                    out.setdefault("test_prob_all", []).append(np.round(p, 6).tolist())  # test probs at every logged epoch (valsplit): lets a validation-selected checkpoint be scored with patient-bootstrap CIs
                    pv = up.test_epoch(V_val["trev"], V_val["adj_te"], V_val["idx"]["te"], md)
                    out["val"].append(rm.metrics(V_val["y_ev"], pv, K))
            out["epochs"].append(epoch)
    if keep_model:  # for step-4 stability: also hand back the trained model dict and the test-type view
        return out, md, V_test
    return out


if __name__ == "__main__":
    data_root, name, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    seeds = [int(s) for s in sys.argv[4].split(",")]
    out_path = sys.argv[5]
    variant = sys.argv[6] if len(sys.argv) > 6 else "original"
    torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
    D = rm.load(os.path.join(data_root, name))
    res = {}
    for s in seeds:
        t0 = time.time()
        res[s] = run(D, s, mode, variant=variant)
        last = res[s]["test"][-1]
        print(name, mode, variant, "seed", s, "last-epoch test", {k: round(v, 3) for k, v in last.items()},
              f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(out_path, "w"))
