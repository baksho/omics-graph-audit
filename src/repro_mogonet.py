"""Step 2: faithful reproduction of MOGONET on the datasets shipped with the upstream repo.

The training loop below mirrors upstream `train_test.train_test` line by line
(same pretraining, same alternating C_i / VCDN updates, same hyper-parameters
as upstream `main_mogonet.py`). Differences, all deliberate:
  * a random seed is set (upstream sets none),
  * the model is evaluated at fixed epochs and the metrics are returned instead of printed,
  * the data / graphs are built once and shared across seeds.
Reported number = test metrics at the LAST epoch (no early stopping, no model
selection on the test set; upstream has none either).
"""
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "mogonet"))

import train_test as up  # noqa: E402  (vendored upstream)
from models import init_model_dict, init_optim  # noqa: E402
from utils import one_hot_tensor, cal_sample_weight  # noqa: E402

# upstream per-dataset settings (train_test.train_test + main_mogonet.py)
CFG = {
    "ROSMAP": dict(num_class=2, adj_parameter=2, dim_he_list=[200, 200, 100]),
    "BRCA": dict(num_class=5, adj_parameter=10, dim_he_list=[400, 400, 200]),
}
HP = dict(lr_e_pretrain=1e-3, lr_e=5e-4, lr_c=1e-3, num_epoch_pretrain=500, num_epoch=2500)
VIEWS = [1, 2, 3]


def metrics(y, prob, num_class):
    pred = prob.argmax(1)
    if num_class == 2:
        return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred),
                    auc=roc_auc_score(y, prob[:, 1]))
    return dict(acc=accuracy_score(y, pred), f1w=f1_score(y, pred, average="weighted"),
                f1m=f1_score(y, pred, average="macro"))


def load(data_folder):
    """Load data + build the training / test adjacency matrices (deterministic)."""
    name = os.path.basename(os.path.normpath(data_folder))
    cfg = CFG[name]
    data_tr_list, data_trte_list, trte_idx, labels_trte = up.prepare_trte_data(data_folder, VIEWS)
    adj_tr_list, adj_te_list = up.gen_trte_adj_mat(data_tr_list, data_trte_list, trte_idx,
                                                   cfg["adj_parameter"])
    return dict(name=name, cfg=cfg, data_tr=data_tr_list, data_trte=data_trte_list, idx=trte_idx,
                labels=labels_trte, adj_tr=adj_tr_list, adj_te=adj_te_list)


def run_seed(D, seed, eval_every=250, hp=HP):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg, K = D["cfg"], D["cfg"]["num_class"]
    idx, labels = D["idx"], D["labels"]
    y_tr, y_te = labels[idx["tr"]], labels[idx["te"]]
    lab_t = torch.LongTensor(y_tr)
    onehot = one_hot_tensor(lab_t, K)
    w = torch.FloatTensor(cal_sample_weight(y_tr, K))
    dim_list = [x.shape[1] for x in D["data_tr"]]
    model_dict = init_model_dict(len(VIEWS), K, dim_list, cfg["dim_he_list"], K ** len(VIEWS))
    optim = init_optim(len(VIEWS), model_dict, hp["lr_e_pretrain"], hp["lr_c"])
    for _ in range(hp["num_epoch_pretrain"]):
        up.train_epoch(D["data_tr"], D["adj_tr"], lab_t, onehot, w, model_dict, optim, train_VCDN=False)
    optim = init_optim(len(VIEWS), model_dict, hp["lr_e"], hp["lr_c"])
    traj = {}
    for epoch in range(hp["num_epoch"] + 1):
        up.train_epoch(D["data_tr"], D["adj_tr"], lab_t, onehot, w, model_dict, optim)
        if epoch % eval_every == 0 or epoch == hp["num_epoch"]:
            with torch.no_grad():
                prob = up.test_epoch(D["data_trte"], D["adj_te"], idx["te"], model_dict)
            traj[epoch] = metrics(y_te, prob, K)
    return traj, prob


if __name__ == "__main__":
    import json
    data_root, name = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3].split(",")]
    torch.set_num_threads(2)
    D = load(os.path.join(data_root, name))
    out = {}
    for s in seeds:
        t0 = time.time()
        traj, _ = run_seed(D, s)
        out[s] = traj
        print(name, "seed", s, "final", {k: round(v, 3) for k, v in traj[max(traj)].items()},
              f"{time.time() - t0:.0f}s", flush=True)
        json.dump(out, open(sys.argv[4], "w"), indent=1)  # incremental save
