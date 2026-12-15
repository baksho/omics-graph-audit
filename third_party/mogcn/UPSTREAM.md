Vendored from https://github.com/Lifoof/MoGCN (MIT License, see LICENSE)
Upstream commit: b44c2688f7c68ee09bf42a5fcd52df96ea789890
Files: autoencoder_model.py, gcn_model.py, layer.py (byte-identical to upstream; no changes).
Not vendored: AE_run.py, GCN_run.py, SNF.py, utils.py (not used here; the driver src/mogcn_compare.py supplies its own training loop calls).
snfpy (LGPL-3.0) is NOT vendored: scripts/fetch_data.sh --mogcn clones it at a pinned commit into data/snfpy.
