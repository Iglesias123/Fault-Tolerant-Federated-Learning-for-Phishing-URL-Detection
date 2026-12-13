"""Run every condition and write one row per run.

  python src/run_experiments.py                  # main experiment (about 10-20 minutes on a laptop CPU)
  python src/run_experiments.py --dedup          # sensitivity check without duplicate rows
  python src/run_experiments.py --sweep gamma    # gamma in {0.25,0.5,0.75,1.0}, non-IID 0.1, 40% dropout
  python src/run_experiments.py --sweep k        # K in {10,20}, non-IID 0.5, 40% dropout
  python src/run_experiments.py --n-seeds 1 --rounds 3 --out results_quick   # quick test
Finished runs are skipped, so an interrupted experiment can be restarted.
The sweeps write one sub-folder per setting (results_sweep_gamma/g0.25/, results_sweep_k/K10/, ...);
analyse them with: python src/analysis.py --sweep results_sweep_gamma   (and results_sweep_k).
"""
import argparse
import dataclasses
import json
import os
import platform

import numpy as np

import data
import simulate
from config import Config


def conditions(cfg):
    for d in cfg.distributions:
        for r in cfg.dropout_rates:
            if r == 0:
                yield d, r, "none", "fedavg"
                continue
            for f in cfg.failure_models:
                for m in cfg.methods:
                    yield d, r, f, m


def blas_info():
    try:
        d = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return f"{d.get('name')} {d.get('version')}"
    except Exception:
        return "unknown"


def write_config(cfg, out, X, y, tr, va, te, extra=None):
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    info = {**dataclasses.asdict(cfg), "rows": len(y), "phishing_ratio": float(y.mean()),
            "train_val_test": [len(tr[1]), len(va[1]), len(te[1])], "python": platform.python_version(),
            "numpy": np.__version__, "os": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "blas": blas_info(), **(extra or {})}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(info, f, indent=2)


def run_jobs(cfg, out, jobs, tr, va, te):
    """jobs: list of (dist, rate, failure, method, seed)."""
    for i, (dist, rate, fail, method, seed) in enumerate(jobs, 1):
        path = os.path.join(out, "runs", f"{dist}__{rate}__{fail}__{method}__{seed}.json")
        if os.path.exists(path):
            continue
        print(f"[{i}/{len(jobs)}] {out}/{os.path.basename(path)}", flush=True)
        if method == "central":
            res = simulate.run_centralized(cfg, seed, tr, va, te)
        else:
            res = simulate.run_federated(cfg, dist, rate, fail, method, seed, tr, va, te)
            del res["final_weights"]
        with open(path + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(path + ".tmp", path)


def sweep_settings(cfg, kind):
    """Yield (sub_folder, config for that setting, jobs). Only the swept value changes."""
    seeds = cfg.seeds
    if kind == "gamma":
        d, r = cfg.gamma_sweep_dist, cfg.gamma_sweep_rate
        # FedAvg does not use gamma, so it is run once and shared by all gamma settings.
        yield "fedavg", cfg, [(d, r, f, "fedavg", s) for f in cfg.failure_models for s in seeds]
        for g in cfg.gamma_sweep:
            yield f"g{g}", dataclasses.replace(cfg, gamma=g), \
                [(d, r, f, "stale", s) for f in cfg.failure_models for s in seeds]
    else:
        d, r = cfg.k_sweep_dist, cfg.k_sweep_rate
        for k in cfg.k_sweep:
            yield f"K{k}", dataclasses.replace(cfg, num_clients=k), \
                [(d, r, f, m, s) for f in cfg.failure_models for m in cfg.methods for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--sweep", choices=["gamma", "k"], help="extra experiment instead of the main grid")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--n-seeds", type=int)
    a = ap.parse_args()
    cfg = Config()
    if a.rounds:
        cfg = dataclasses.replace(cfg, num_rounds=a.rounds)
    if a.n_seeds:
        cfg = dataclasses.replace(cfg, seeds=tuple(range(a.n_seeds)))

    X, y = data.load_raw(dedup=a.dedup)
    tr, va, te = data.split_and_scale(X, y, cfg.split_seed)

    if a.sweep:
        out = a.out or f"results_sweep_{a.sweep}" + ("_dedup" if a.dedup else "")
        for sub, c, jobs in sweep_settings(cfg, a.sweep):
            o = os.path.join(out, sub)
            write_config(c, o, X, y, tr, va, te, {"sweep": a.sweep, "setting": sub})
            run_jobs(c, o, jobs, tr, va, te)
        print("done:", out)
        return

    out = a.out or ("results_dedup" if a.dedup else "results")
    write_config(cfg, out, X, y, tr, va, te)
    jobs = [("centralized", 0.0, "none", "central", s) for s in cfg.seeds]
    jobs += [(*c, s) for c in conditions(cfg) for s in cfg.seeds]
    run_jobs(cfg, out, jobs, tr, va, te)
    print("done:", out)


if __name__ == "__main__":
    main()
