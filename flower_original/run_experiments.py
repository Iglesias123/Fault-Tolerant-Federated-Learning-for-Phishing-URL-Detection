"""Run the centralized baseline and all federated conditions. Finished runs are skipped, so you can resume.

Examples
  python src/run_experiments.py --source synthetic --rounds 6 --n-seeds 2 --out results_smoke   # smoke test
  python src/run_experiments.py --source uci --out results                                    # full experiment
"""
import argparse
import dataclasses
import json
import os
import time

import numpy as np
from flwr.simulation import run_simulation

import data
import fl_apps
import model as mlp
import partition
from config import Config


def run_centralized(cfg, seed, tr, va, te, path):
    """Baseline: one MLP trained on ALL training data, same number of epochs as rounds x local_epochs."""
    w = mlp.init_weights(tr[0].shape[1], cfg.hidden, np.random.default_rng([seed, 0]))  # same init as FL
    rng = np.random.default_rng([seed, 7])
    curve, t0 = [], time.time()
    for ep in range(1, cfg.num_rounds * cfg.local_epochs + 1):
        w = mlp.train_epochs(w, tr[0], tr[1], 1, cfg.batch_size, cfg.lr, rng)
        mv, mt = mlp.metrics(w, *va), mlp.metrics(w, *te)
        curve.append({"epoch": ep, **{f"val_{k}": v for k, v in mv.items()},
                      **{f"test_{k}": v for k, v in mt.items()}})
    with open(path, "w") as f:
        json.dump({"curve": curve, "train_seconds": time.time() - t0}, f)


def run_federated(cfg, dist, rate, seed, tr, va, te, path):
    rng = np.random.default_rng([seed, 1])
    idx = partition.make_partition(dist, tr[1], cfg.num_clients, cfg.alpha, rng, cfg.min_client_size)
    parts = [(tr[0][i], tr[1][i]) for i in idx]
    sizes = [len(p[1]) for p in parts]
    server_app, client_app = fl_apps.build_apps(cfg, seed, rate, parts, va, te, path)
    run_simulation(server_app, client_app, num_supernodes=cfg.num_clients,
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}})
    with open(path) as f:
        out = json.load(f)
    out["client_sizes"] = sizes
    out["client_phishing_ratio"] = [float(p[1].mean()) for p in parts]
    with open(path, "w") as f:
        json.dump(out, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="uci", help='"uci", "csv:<path>" or "synthetic" (smoke test only)')
    ap.add_argument("--out", default="results")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    a = ap.parse_args()

    cfg = Config()
    if a.rounds:
        cfg = dataclasses.replace(cfg, num_rounds=a.rounds)
    if a.n_seeds:
        cfg = dataclasses.replace(cfg, seeds=tuple(range(a.n_seeds)))
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump({**dataclasses.asdict(cfg), "source": a.source}, f, indent=2)

    X, y = data.load_raw(a.source)
    tr, va, te = data.split_and_scale(X, y, cfg.split_seed)
    print(f"rows={len(y)} features={X.shape[1]} phishing_ratio={y.mean():.3f} "
          f"train/val/test={len(tr[1])}/{len(va[1])}/{len(te[1])}")

    jobs = [("centralized", "-", s) for s in cfg.seeds]
    jobs += [(d, r, s) for d in cfg.distributions for r in cfg.dropout_rates for s in cfg.seeds]
    for i, (dist, rate, seed) in enumerate(jobs, 1):
        name = f"centralized_s{seed}" if dist == "centralized" else f"{dist}_d{rate}_s{seed}"
        path = os.path.join(a.out, "runs", name + ".json")
        if os.path.exists(path):
            continue
        print(f"[{i}/{len(jobs)}] {name}", flush=True)
        if dist == "centralized":
            run_centralized(cfg, seed, tr, va, te, path)
        else:
            run_federated(cfg, dist, rate, seed, tr, va, te, path)


if __name__ == "__main__":
    main()
