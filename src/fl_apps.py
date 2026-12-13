"""Federated learning with Flower (new ServerApp / ClientApp API, simulation mode).

Dropout is simulated on the server: every round the model is sent to ALL clients, but the updates of
round(dropout_rate * n_clients) randomly chosen clients are discarded before aggregation, as if those
clients had crashed or disconnected. Standard FedAvg then averages whatever arrived.
"""
import json
import time

import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

import model as mlp


class DropoutFedAvg(FedAvg):
    """Standard FedAvg + simulated client dropout + per-round communication logging."""

    def __init__(self, dropout_rate, seed, model_nbytes, **kw):
        super().__init__(**kw)
        self.dropout_rate, self.seed, self.model_nbytes = dropout_rate, seed, model_nbytes
        self.comm = {}   # round -> dict(sent, received, bytes_down, bytes_up)

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        n_drop = int(round(self.dropout_rate * len(replies)))
        rng = np.random.default_rng([self.seed, server_round, 999])
        dropped = set(rng.permutation(len(replies))[:n_drop].tolist())
        kept = [m for i, m in enumerate(replies) if i not in dropped]
        self.comm[server_round] = {
            "sent": len(replies), "received": len(kept),
            "bytes_down": len(replies) * self.model_nbytes,
            "bytes_up": len(kept) * self.model_nbytes,
        }
        return super().aggregate_train(server_round, kept)


def build_apps(cfg, seed, dropout_rate, parts, val, test, out_path):
    """Create (ServerApp, ClientApp). `parts` = list of (X, y) per client. Results go to out_path (JSON)."""
    Xv, yv = val
    Xt, yt = test
    in_dim = parts[0][0].shape[1]

    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context) -> Message:
        pid = context.node_config["partition-id"]
        X, y = parts[pid]
        weights = msg.content["arrays"].to_numpy_ndarrays()
        rnd = int(msg.content["config"].get("server-round", 0))
        rng = np.random.default_rng([seed, pid, rnd])
        new_w = mlp.train_epochs(weights, X, y, cfg.local_epochs, cfg.batch_size, cfg.lr, rng)
        content = RecordDict({
            "arrays": ArrayRecord(new_w),
            "metrics": MetricRecord({"num-examples": len(y)}),
        })
        return Message(content=content, reply_to=msg)

    server_app = ServerApp()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        w0 = mlp.init_weights(in_dim, cfg.hidden, np.random.default_rng([seed, 0]))
        strategy = DropoutFedAvg(
            dropout_rate, seed, mlp.model_bytes(w0),
            fraction_train=1.0, fraction_evaluate=0.0,
            min_train_nodes=cfg.num_clients, min_available_nodes=cfg.num_clients,
        )
        curve = []
        t0 = time.time()

        def eval_fn(server_round, arrays):
            w = arrays.to_numpy_ndarrays()
            mv, mt = mlp.metrics(w, Xv, yv), mlp.metrics(w, Xt, yt)
            curve.append({"round": server_round, "time": time.time() - t0,
                          **{f"val_{k}": v for k, v in mv.items()},
                          **{f"test_{k}": v for k, v in mt.items()}})
            return MetricRecord({"val_f1": mv["f1"], "test_f1": mt["f1"]})

        strategy.start(grid=grid, initial_arrays=ArrayRecord(w0), num_rounds=cfg.num_rounds,
                       train_config=ConfigRecord({}), evaluate_fn=eval_fn)
        for row in curve:
            row.update(strategy.comm.get(row["round"], {"sent": 0, "received": 0, "bytes_down": 0, "bytes_up": 0}))
        with open(out_path, "w") as f:
            json.dump({"curve": curve, "train_seconds": time.time() - t0}, f)

    return server_app, client_app
