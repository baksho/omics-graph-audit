Vendored from https://github.com/txWang/MOGONET (MIT License, see LICENSE)
Upstream commit: 32d9066b7fe289b3f7cdb496a5668834079c274c (2021-03-31)
Files: models.py, train_test.py, utils.py, feat_importance.py (unchanged except as listed).
Only change: utils.py, cal_adj_mat_parameter: np.asscalar(...) -> (...).item()
  (np.asscalar was removed in NumPy 1.23; the value computed is identical).
Data (BRCA/, ROSMAP/) is NOT vendored (BRCA is ~50 MB); scripts/fetch_data.sh clones the pinned commit.
