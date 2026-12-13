"""A small MLP written in NumPy (no deep-learning framework needed).

Weights are a list of float32 arrays [W1, b1, W2, b2, ...], which is exactly the format Flower
sends between server and clients. Positive class (1) = phishing.
"""
import numpy as np


def init_weights(in_dim, hidden, rng):
    dims = [in_dim, *hidden, 1]
    w = []
    for a, b in zip(dims[:-1], dims[1:]):
        w.append((rng.normal(size=(a, b)) * np.sqrt(2.0 / a)).astype(np.float32))  # He init
        w.append(np.zeros(b, dtype=np.float32))
    return w


def _forward(w, X):
    acts, h = [X], X
    n = len(w) // 2
    for i in range(n):
        z = h @ w[2 * i] + w[2 * i + 1]
        h = z if i == n - 1 else np.maximum(z, 0)
        acts.append(h)
    return acts


def predict_proba(w, X):
    z = _forward(w, X)[-1].ravel()
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_epochs(w, X, y, epochs, batch_size, lr, rng):
    """Mini-batch SGD on binary cross-entropy. Returns NEW weights (input is not modified)."""
    w = [a.copy() for a in w]
    n_layers = len(w) // 2
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch_size):
            b = order[s:s + batch_size]
            acts = _forward(w, X[b])
            p = 1.0 / (1.0 + np.exp(-np.clip(acts[-1].ravel(), -30, 30)))
            delta = ((p - y[b]) / len(b))[:, None]
            for i in reversed(range(n_layers)):
                gW, gb = acts[i].T @ delta, delta.sum(0)
                if i > 0:
                    delta = (delta @ w[2 * i].T) * (acts[i] > 0)
                w[2 * i] -= lr * gW.astype(np.float32)
                w[2 * i + 1] -= lr * gb.astype(np.float32)
    return w


def metrics(w, X, y):
    pred = (predict_proba(w, X) >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": (tp + tn) / len(y), "precision": prec, "recall": rec, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def model_bytes(w):
    return int(sum(a.nbytes for a in w))
