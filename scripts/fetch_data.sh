#!/usr/bin/env bash
# Fetch external code and data at pinned commits (nothing here is committed to this repo).
#   bash scripts/fetch_data.sh            -> MOGONET repo (carries the ROSMAP and BRCA datasets) in data/mogonet_upstream
#   bash scripts/fetch_data.sh --mogcn    -> additionally snfpy (data/snfpy) for src/mogcn_compare.py (MoGCN's own files are vendored in third_party/mogcn)
set -euo pipefail
cd "$(dirname "$0")/.."
clone() { # url dir commit
  [ -d "$2/.git" ] || git clone "$1" "$2"
  git -C "$2" checkout "$3"
}
clone https://github.com/txWang/MOGONET.git data/mogonet_upstream 32d9066b7fe289b3f7cdb496a5668834079c274c
if [ "${1:-}" = "--mogcn" ]; then
  clone https://github.com/rmarkello/snfpy.git data/snfpy fd65e388a560dbe106ddd7b0c37599c0a499fb3e
fi
