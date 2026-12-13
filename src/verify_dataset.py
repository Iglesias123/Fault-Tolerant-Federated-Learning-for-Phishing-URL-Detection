"""Verify data/phishing_websites.csv against the original UCI file (id 327, "Training Dataset.arff").

  python src/verify_dataset.py                       # downloads the UCI zip (needs internet), then compares
  python src/verify_dataset.py --arff "Training Dataset.arff"   # use a file you downloaded by hand
  python src/verify_dataset.py --zip phishing+websites.zip

Checks: number of rows and columns, label values and counts, feature values (row by row, and as a
multiset in case the row order differs). Exit code 0 = identical, 1 = difference found.
Writes data/uci_verification.json as evidence for the report.
"""
import argparse
import io
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "data", "phishing_websites.csv")
URL = "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip"


def read_arff(text):
    """Minimal ARFF reader (numeric/nominal attributes, no sparse data, no quoted commas)."""
    names, rows, in_data = [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if in_data:
            rows.append([v.strip().strip("'\"") for v in s.split(",")])
        elif low.startswith("@attribute"):
            names.append(s.split(None, 2)[1].strip("'\""))
        elif low.startswith("@data"):
            in_data = True
    df = pd.DataFrame(rows, columns=names).apply(pd.to_numeric)
    return df.astype(int)


def get_arff_texts(a):
    """Return [(name, text)] for every .arff found (a zip can hold several)."""
    if a.arff:
        return [(a.arff, open(a.arff, encoding="utf-8", errors="replace").read())]
    raw = open(a.zip, "rb").read() if a.zip else urllib.request.urlopen(URL, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        print("files in the UCI zip:", z.namelist())
        return [(n, z.read(n).decode("utf-8", errors="replace")) for n in z.namelist() if n.lower().endswith(".arff")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arff")
    ap.add_argument("--zip")
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--report", default=os.path.join(HERE, "..", "data", "uci_verification.json"))
    a = ap.parse_args()

    try:
        cands = get_arff_texts(a)
        if not cands:
            raise ValueError("no .arff file in the archive")
    except Exception as e:  # network blocked etc.
        sys.exit(f"cannot get the UCI file ({e}).\nDownload 'Training Dataset.arff' from "
                 "https://archive.ics.uci.edu/dataset/327/phishing+websites and pass --arff <path>.")
    mine = pd.read_csv(a.csv)
    parsed = [(n, read_arff(t)) for n, t in cands]
    for n, d in parsed:
        print(f"candidate {n}: {len(d)} rows x {d.shape[1]} columns")
    # compare with the candidate that has the CSV's shape; otherwise with the largest one
    source, uci = next(((n, d) for n, d in parsed if d.shape == mine.shape), max(parsed, key=lambda p: len(p[1])))
    print("comparing against:", source)
    res = {"candidates": {n: list(d.shape) for n, d in parsed}, "source": source, "uci_shape": list(uci.shape), "csv_shape": list(mine.shape), "checks": {}}
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        res["checks"][name] = {"pass": bool(passed), "detail": str(detail)}
        print(f"[{'OK ' if passed else 'FAIL'}] {name} {detail}")

    check("rows (expected 11055)", len(uci) == len(mine) == 11055, f"uci={len(uci)} csv={len(mine)}")
    check("columns (30 features + label)", uci.shape[1] == mine.shape[1] == 31, f"uci={uci.shape[1]} csv={mine.shape[1]}")
    if uci.shape[1] != mine.shape[1]:
        sys.exit(1)
    uci.columns = mine.columns  # ARFF names can differ in spelling; position is what matters
    res["column_names_equal_to_arff_header"] = None
    lab_u, lab_m = uci.iloc[:, -1], mine.iloc[:, -1]
    check("label values are {-1, 1}", set(lab_u.unique()) == set(lab_m.unique()) == {-1, 1},
          f"uci={sorted(map(int, lab_u.unique()))} csv={sorted(map(int, lab_m.unique()))}")
    cu, cm = lab_u.value_counts().to_dict(), lab_m.value_counts().to_dict()
    check("label counts", cu == cm, f"uci={cu} csv={cm}")
    check("feature value sets per column",
          all(set(uci[c].unique()) == set(mine[c].unique()) for c in mine.columns[:-1]))
    same_order = uci.shape == mine.shape and bool((uci.to_numpy() == mine.to_numpy()).all())
    check("every cell equal, same row order", same_order)
    if not same_order:
        key = lambda d: d.sort_values(list(d.columns)).reset_index(drop=True)
        multiset = uci.shape == mine.shape and key(uci).equals(key(mine))
        check("same rows as a multiset (order ignored)", multiset)
        if uci.shape == mine.shape and not multiset:
            diff = (uci.to_numpy() != mine.to_numpy())
            res["n_differing_cells_positional"] = int(diff.sum())
            res["differing_rows_positional"] = int(diff.any(1).sum())
            print("  positional differences: cells", int(diff.sum()), "rows", int(diff.any(1).sum()))
    feats = list(mine.columns[:-1])
    res["duplicate_rows_full"] = int(mine.duplicated().sum())
    res["unique_feature_vectors"] = int(len(mine.drop_duplicates(feats)))
    res["contradictory_label_vectors"] = int((mine.groupby(feats)["Result"].transform("nunique") > 1).sum())
    print(f"info: exact duplicate rows={res['duplicate_rows_full']}, unique feature vectors="
          f"{res['unique_feature_vectors']}, rows in contradictory-label groups={res['contradictory_label_vectors']}")
    res["identical"] = bool(ok)
    with open(a.report, "w") as f:
        json.dump(res, f, indent=2)
    print("\nRESULT:", "IDENTICAL to UCI" if ok else "DIFFERENT from UCI - do not continue before you find out why",
          f"(report: {os.path.normpath(a.report)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
