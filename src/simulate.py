"""In-process federated simulation (no Ray, works on Windows/Linux/macOS)."""
import time

import numpy as np

import core
import model as mlp


def _row(w, va, te):
    mv, mt = mlp.metrics(w, *va), mlp.metrics(w, *te)
    return {**{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()}}


def run_federated(cfg, dist, rate, failure, method, seed, tr, va, te):
    idx = core.make_clients(cfg, dist, seed, tr[1])
    off = core.fault_schedule(cfg, failure, rate, seed)
    w = mlp.init_weights(tr[0].shape[1], cfg.hidden, np.random.default_rng([seed, 0]))
    agg, nbytes, curve, t0 = core.Aggregator(method, cfg.gamma), mlp.model_bytes(w), [], time.time()
    for t in range(cfg.num_rounds):
        replies = {k: (core.local_update(cfg, seed, k, t + 1, w, tr[0][i], tr[1][i]), len(i))
                   for k, i in enumerate(idx) if not off[t, k]}
        w = agg.step(t + 1, w, replies)
        curve.append({"round": t + 1, **_row(w, va, te), "received": len(replies),
                      "bytes_down": cfg.num_clients * nbytes, "bytes_up": len(replies) * nbytes})
    return {"curve": curve, "train_seconds": time.time() - t0,
            "client_sizes": [len(i) for i in idx],
            "client_phishing_ratio": [float(tr[1][i].mean()) for i in idx], "final_weights": w}


def run_centralized(cfg, seed, tr, va, te):
    w = mlp.init_weights(tr[0].shape[1], cfg.hidden, np.random.default_rng([seed, 0]))
    rng, curve, t0 = np.random.default_rng([seed, 7]), [], time.time()
    for ep in range(1, cfg.num_rounds * cfg.local_epochs + 1):
        w = mlp.train_epochs(w, tr[0], tr[1], 1, cfg.batch_size, cfg.lr, rng)
        curve.append({"round": ep, **_row(w, va, te)})
    return {"curve": curve, "train_seconds": time.time() - t0}
