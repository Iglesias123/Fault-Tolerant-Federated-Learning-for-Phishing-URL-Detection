"""Fault schedule, aggregation and client partitioning, shared by the simulator and the TCP testbed."""
import numpy as np

from . import model as mlp
from . import partition


def make_clients(cfg, dist, seed, y):
    alpha = cfg.alpha_severe if dist == "noniid_severe" else cfg.alpha
    kind = "iid" if dist == "iid" else "noniid"
    return partition.make_partition(kind, y, cfg.num_clients, alpha,
                                    np.random.default_rng([seed, 1]), cfg.min_client_size)


def fault_schedule(cfg, model, rate, seed):
    """Boolean array [rounds, clients]; True = the client's update is lost in that round.
    independent: exactly round(rate*K) random clients each round.
    bursty:      two-state Markov chain per client, long-run offline fraction = rate,
                 mean outage = cfg.burst_length rounds (correlated, repeated absence)."""
    T, K = cfg.num_rounds, cfg.num_clients
    off = np.zeros((T, K), dtype=bool)
    if rate == 0:
        return off
    rng = np.random.default_rng([seed, 999, int(rate * 100), model == "bursty"])
    if model == "independent":
        for t in range(T):
            off[t, rng.permutation(K)[: int(round(rate * K))]] = True
    else:
        recover = 1.0 / cfg.burst_length
        fail = rate * recover / (1.0 - rate)
        state = rng.random(K) < rate
        for t in range(T):
            off[t] = state
            state = np.where(state, rng.random(K) >= recover, rng.random(K) < fail)
    return off


class Aggregator:
    """method="fedavg": size-weighted average of the models that arrived.
    method="stale":  also reuse each missing client's last update (delta), with its weight
                     multiplied by gamma**age. With no dropout it is identical to fedavg."""

    def __init__(self, method, gamma):
        self.method, self.gamma = method, gamma
        self.cache = {}  # client id -> (delta, num_examples, round)

    def step(self, rnd, w, replies):
        """replies: {client_id: (new_weights, num_examples)} that arrived before the deadline."""
        terms = []
        for cid, (new, n) in sorted(replies.items()):
            delta = [a - b for a, b in zip(new, w)]
            self.cache[cid] = (delta, n, rnd)
            terms.append((float(n), delta))
        if self.method == "stale":
            for cid, (delta, n, r) in sorted(self.cache.items()):
                if cid not in replies:
                    terms.append((n * self.gamma ** (rnd - r), delta))
        total = sum(c for c, _ in terms)
        if total == 0:
            return w
        return [(a + sum((c / total) * d[i] for c, d in terms)).astype(np.float32)
                for i, a in enumerate(w)]


def local_update(cfg, seed, cid, rnd, w, X, y):
    return mlp.train_epochs(w, X, y, cfg.local_epochs, cfg.batch_size, cfg.lr,
                            np.random.default_rng([seed, cid, rnd]))
