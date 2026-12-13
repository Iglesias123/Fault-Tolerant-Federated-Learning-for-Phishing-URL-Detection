"""Compare two result folders run by run (e.g. the shipped results/ against your laptop's re-run).

  python src/compare_results.py results_reference results          # tolerance 0.01 on final F1
Reports how many runs are bit-identical, the largest difference, and every run above the tolerance.

Why differences can appear even with fixed seeds: the MLP uses float32 matrix products (BLAS). Another
CPU, numpy build or BLAS library may add numbers in another order, so weights differ in the 7th digit;
a sample that sits exactly on the 0.5 decision threshold then flips and F1 moves by about 1/N_val
(here ~0.001). That is not a bug. A difference of several points, missing runs, or different
rounds-to-target for many runs IS a problem (different data file, seeds, config or code version).
Exit code 0 = within tolerance, 1 = otherwise.
"""
import argparse
import glob
import json
import os
import sys


def final(path):
    c = json.load(open(path))["curve"]
    return c[-1]["val_f1"], c[-1]["test_f1"], c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=0.01, help="largest accepted |difference| of final F1")
    a = ap.parse_args()
    rf = {os.path.basename(p): p for p in glob.glob(os.path.join(a.ref, "runs", "*.json"))}
    nf = {os.path.basename(p): p for p in glob.glob(os.path.join(a.new, "runs", "*.json"))}
    missing, extra = sorted(set(rf) - set(nf)), sorted(set(nf) - set(rf))
    same = bad = 0
    worst, rows = 0.0, []
    for name in sorted(set(rf) & set(nf)):
        v0, t0, c0 = final(rf[name])
        v1, t1, c1 = final(nf[name])
        d = max(abs(v0 - v1), abs(t0 - t1))
        first = next((x["round"] for x, y in zip(c0, c1) if x["val_f1"] != y["val_f1"]), None)
        same += d == 0 and first is None
        worst = max(worst, d)
        if d > a.tol:
            bad += 1
            rows.append((name, d, first))
    n = len(set(rf) & set(nf))
    print(f"compared {n} runs: {same} bit-identical, {n - same} differ in the last digits or more, "
          f"largest |final F1 difference| = {worst:.5f}")
    for name, d, first in rows:
        print(f"  ABOVE TOLERANCE {name}: {d:.5f} (first different round: {first})")
    if missing:
        print(f"  {len(missing)} runs only in {a.ref}, e.g. {missing[:3]}")
    if extra:
        print(f"  {len(extra)} runs only in {a.new}, e.g. {extra[:3]}")
    ok = not bad and not missing and not extra and n > 0
    print("RESULT:", "OK, within tolerance" if ok else "NOT OK - find the cause before continuing")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
