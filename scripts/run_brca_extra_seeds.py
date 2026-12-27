"""Next-step run: BRCA seeds 3 and 4 for every MOGONET graph variant, under both protocols (last epoch = 'full', and the
validation-selected 'valsplit'), plus MoGCN (default and 1000-epoch cap) on the same seeds.
Each (variant, protocol) is written to its own file under results/new/ so a stopped run loses little and can be resumed
(finished files are skipped); scripts/merge_extra_seeds.py then adds seeds 3 and 4 to the main result files.
Usage: python scripts/run_brca_extra_seeds.py <upstream_dir> <stream>      stream = A, B or all  (A and B split the work in two,
one thread each, for a 2-core machine)."""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
upstream, stream = sys.argv[1], sys.argv[2]
NEW = os.path.join(ROOT, "results", "new")
os.makedirs(NEW, exist_ok=True)
A = ["original", "identity", "random", "k2"]
B = ["crossview", "k5", "k20"]
variants = {"A": A, "B": B, "all": A + B}[stream]
env = dict(os.environ, NTHREADS="1", PYTHONHASHSEED="0")


def run(cmd, out, extra_env=None):
    if os.path.exists(out):
        print("skip (exists)", os.path.basename(out), flush=True)
        return
    r = subprocess.run(cmd, cwd=ROOT, env=dict(env, **(extra_env or {})))
    assert r.returncode == 0, cmd


for v in variants:
    run([sys.executable, "src/diag_mogonet.py", upstream, "BRCA", "full", "3,4", f"{NEW}/var_brca_{v}_full_s34.json", v],
        f"{NEW}/var_brca_{v}_full_s34.json")
    run([sys.executable, "src/diag_mogonet.py", upstream, "BRCA", "valsplit", "3,4", f"{NEW}/vs_brca_{v}_s34.json", v],
        f"{NEW}/vs_brca_{v}_s34.json")
if stream in ("B", "all"):
    run([sys.executable, "src/mogcn_compare.py", upstream, "BRCA", "3,4", f"{NEW}/mogcn_brca_s34.json"], f"{NEW}/mogcn_brca_s34.json")
    run([sys.executable, "src/mogcn_compare.py", upstream, "BRCA", "3,4", f"{NEW}/mogcn1000_brca_s34.json"],
        f"{NEW}/mogcn1000_brca_s34.json", dict(MOGCN_EPOCHS="1000", MOGCN_NAME="mogcn_1000ep"))
print("stream", stream, "done", flush=True)
