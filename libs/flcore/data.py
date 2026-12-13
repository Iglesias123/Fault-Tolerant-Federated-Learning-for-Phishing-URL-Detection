"""UCI Phishing Websites (id 327, CC BY 4.0). y = 1 phishing (Result = -1), 0 legitimate.

Numpy-only loader (no pandas) so the service images stay small. The split is byte-for-byte the same
procedure as the research project's data.split_and_scale (stratified 70/15/15, scaler from train only).
"""
import os

import numpy as np

DEFAULT_CSV = os.environ.get(
    "DATA_PATH", os.path.join(os.path.dirname(__file__), "..", "..", "data", "phishing_websites.csv"))


def feature_names(path=DEFAULT_CSV):
    with open(path) as f:
        return f.readline().strip().split(",")[:-1]


def load_raw(path=DEFAULT_CSV):
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    return arr[:, :-1], (arr[:, -1] == -1).astype(np.int64)


def split_and_scale(X, y, split_seed=42):
    """Returns (train, val, test, scaler); each split is (X_scaled, y).
    scaler = {"mu", "sd", "fill"}: fill = most frequent raw value per feature in the training set
    (used by the inference service when a feature is unknown)."""
    rng = np.random.default_rng(split_seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        a, b = int(0.70 * len(idx)), int(0.85 * len(idx))
        tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    tr, va, te = (rng.permutation(np.concatenate(p)) for p in (tr, va, te))
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    fill = np.array([np.unique(col, return_counts=True)[0][np.argmax(np.unique(col, return_counts=True)[1])]
                     for col in X[tr].T], dtype=np.float32)
    f = lambda i: ((X[i] - mu) / sd).astype(np.float32)
    return (f(tr), y[tr]), (f(va), y[va]), (f(te), y[te]), {"mu": mu.astype(np.float32),
                                                            "sd": sd.astype(np.float32), "fill": fill}
