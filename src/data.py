"""UCI Phishing Websites (id 327, CC BY 4.0). y = 1 phishing (Result = -1), 0 legitimate."""
import os

import numpy as np
import pandas as pd

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "phishing_websites.csv")


def load_raw(path=DEFAULT_CSV, dedup=False):
    df = pd.read_csv(path)
    if dedup:  # one row per unique feature vector; vectors with contradictory labels are removed
        x = list(df.columns[:-1])
        df = df[df.groupby(x)["Result"].transform("nunique") == 1].drop_duplicates(x)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = (df.iloc[:, -1].to_numpy() == -1).astype(np.int64)
    return X, y


def split_and_scale(X, y, split_seed=42):
    """Stratified 70/15/15 split; scaling statistics come from the training set only."""
    rng = np.random.default_rng(split_seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        a, b = int(0.70 * len(idx)), int(0.85 * len(idx))
        tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    tr, va, te = (rng.permutation(np.concatenate(p)) for p in (tr, va, te))
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    f = lambda i: ((X[i] - mu) / sd).astype(np.float32)
    return (f(tr), y[tr]), (f(va), y[va]), (f(te), y[te])
