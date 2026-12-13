"""Load + preprocess the UCI Phishing Websites dataset (11,055 rows, 30 features)."""
import numpy as np


def load_raw(source: str):
    """Return (X, y) with y = 1 for phishing, 0 for legitimate.

    source: "uci"            -> download with ucimlrepo (needs internet, dataset id 327)
            "csv:<path>"     -> local CSV whose last column is the label (-1 phishing / 1 legitimate)
            "synthetic"      -> fake data of the same shape. ONLY for smoke-testing the code.
    """
    if source == "synthetic":
        return _synthetic()
    if source == "uci":
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=327)
        X = ds.data.features.to_numpy(dtype=np.float32)
        r = ds.data.targets.to_numpy().ravel()
    elif source.startswith("csv:"):
        import pandas as pd
        df = pd.read_csv(source[4:])
        X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
        r = df.iloc[:, -1].to_numpy()
    else:
        raise ValueError(f"unknown source {source!r}")
    # TODO verify on the UCI page: Result = -1 means phishing, 1 means legitimate.
    y = (r == -1).astype(np.int64)
    return X, y


def _synthetic(n=11055, d=30, seed=123):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    z = rng.normal(size=(n, d))
    logit = z @ w / np.sqrt(d) + rng.normal(scale=0.7, size=n)
    y = (logit > np.quantile(logit, 0.56)).astype(np.int64)        # about 44% positive
    X = np.clip(np.round(z + 0.9 * (2 * y[:, None] - 1) * (w[None, :] > 0)), -1, 1)
    return X.astype(np.float32), y


def split_and_scale(X, y, split_seed=42):
    """Stratified 70/15/15 split. Scaling statistics come from the TRAIN set only (no leakage)."""
    rng = np.random.default_rng(split_seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n = len(idx)
        a, b = int(0.70 * n), int(0.85 * n)
        tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    tr, va, te = (rng.permutation(np.concatenate(p)) for p in (tr, va, te))
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    f = lambda i: ((X[i] - mu) / sd).astype(np.float32)
    return (f(tr), y[tr]), (f(va), y[va]), (f(te), y[te])
