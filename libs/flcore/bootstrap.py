"""Train a centralized baseline once at image build time, so the checker works before any FL session.

    python -m flcore.bootstrap /app/bootstrap_model.npz
"""
import sys
import time

import numpy as np

from . import artifact, data, model as mlp
from .config import Config


def main(out):
    cfg, t0 = Config(), time.time()
    X, y = data.load_raw()
    tr, va, te, scaler = data.split_and_scale(X, y, cfg.split_seed)
    w = mlp.init_weights(tr[0].shape[1], cfg.hidden, np.random.default_rng([0, 0]))
    rng = np.random.default_rng([0, 7])
    for _ in range(10):
        w = mlp.train_epochs(w, *tr, 1, cfg.batch_size, cfg.lr, rng)
    m = mlp.metrics(w, *te)
    meta = {"version": 0, "source": "bootstrap-centralized",
            "note": "Centralized baseline trained at build time. Run a federated session to replace it.",
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rounds": 10, "metrics": m}
    with open(out, "wb") as f:
        f.write(artifact.dump(w, scaler, data.feature_names(), meta))
    print(f"bootstrap model written to {out}: test F1 {m['f1']:.4f} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bootstrap_model.npz")
