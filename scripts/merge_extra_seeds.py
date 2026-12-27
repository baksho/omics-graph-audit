"""Add the BRCA seed 3 and 4 results (results/new/*_s34.json, written by scripts/run_brca_extra_seeds.py) to the main
result files. Existing seeds are never overwritten: the script stops if a seed is already present with different values
(an already-merged seed with identical values is skipped, so the script is safe to run twice).
Usage: python scripts/merge_extra_seeds.py"""
import glob
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES, NEW = os.path.join(ROOT, "results"), os.path.join(ROOT, "results", "new")


def merge_seed_dict(main_path, new_path):
    main, new = json.load(open(main_path)), json.load(open(new_path))
    added = []
    for s, v in new.items():
        if s in main:
            assert main[s] == v, f"seed {s} already in {os.path.basename(main_path)} with different values"
        else:
            main[s] = v
            added.append(s)
    if added:
        json.dump(main, open(main_path, "w"))
    return added


for f in sorted(glob.glob(f"{NEW}/var_brca_*_full_s34.json")):
    v = os.path.basename(f)[len("var_brca_"):-len("_full_s34.json")]
    print("full   ", v, merge_seed_dict(f"{RES}/var_brca_{v}_full.json", f))
for f in sorted(glob.glob(f"{NEW}/vs_brca_*_s34.json")):
    v = os.path.basename(f)[len("vs_brca_"):-len("_s34.json")]
    print("valsplit", v, merge_seed_dict(f"{RES}/vs_brca_{v}.json", f))
for f in sorted(glob.glob(f"{NEW}/mogcn*_brca_s34.json")):
    name = os.path.basename(f).replace("_s34", "")
    main_path = f"{RES}/{name}"
    main, new = json.load(open(main_path)), json.load(open(f))
    added = []
    for m, per in new.items():
        for s, v in per.items():
            if s in main[m]:
                assert main[m][s] == v, f"{m} seed {s} differs"
            else:
                main[m][s] = v
                added.append((m, s))
    if added:
        json.dump(main, open(main_path, "w"))
    print("mogcn  ", name, added)
