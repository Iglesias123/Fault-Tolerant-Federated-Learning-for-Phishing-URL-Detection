"""Split the TRAIN set across clients: IID and Dirichlet label-skew non-IID."""
import numpy as np


def iid_partition(y, n_clients, rng):
    idx = rng.permutation(len(y))
    return [np.sort(p) for p in np.array_split(idx, n_clients)]


def dirichlet_partition(y, n_clients, alpha, rng, min_size=50, max_tries=200):
    """For each class, split its rows among clients with proportions ~ Dirichlet(alpha).

    Small alpha -> each client sees mostly one class. Re-draws until every client has >= min_size rows.
    """
    for _ in range(max_tries):
        parts = [[] for _ in range(n_clients)]
        for c in np.unique(y):
            idx = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p)) for p in parts]
    raise RuntimeError("could not build a valid non-IID partition; increase alpha or lower min_size")


def make_partition(kind, y, n_clients, alpha, rng, min_size):
    if kind == "iid":
        return iid_partition(y, n_clients, rng)
    if kind == "noniid":
        return dirichlet_partition(y, n_clients, alpha, rng, min_size)
    raise ValueError(kind)
