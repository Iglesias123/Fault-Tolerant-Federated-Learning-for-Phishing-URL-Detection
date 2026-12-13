import socket
from dataclasses import replace

import numpy as np

from flcore import artifact, core, data, model as mlp, wire
from flcore.config import Config


def test_dataset_and_split_match_the_research_setup():
    X, y = data.load_raw()
    assert X.shape == (11055, 30) and abs(y.mean() - 0.44306) < 1e-4
    tr, va, te, sc = data.split_and_scale(X, y, 42)
    assert [len(s[1]) for s in (tr, va, te)] == [7737, 1659, 1659]
    assert np.allclose(tr[0].mean(0), 0, atol=1e-4)           # scaler fitted on train only
    assert set(np.unique(sc["fill"])) <= {-1.0, 0.0, 1.0}


def test_stale_equals_fedavg_without_dropout():
    cfg, rng = Config(), np.random.default_rng(0)
    w = mlp.init_weights(30, cfg.hidden, rng)
    replies = {k: ([a + rng.normal(size=a.shape).astype(np.float32) for a in w], 100 + k) for k in range(5)}
    a = core.Aggregator("fedavg", 0.5).step(1, w, replies)
    b = core.Aggregator("stale", 0.5).step(1, w, replies)
    assert all(np.allclose(x, y) for x, y in zip(a, b))


def test_stale_reuses_missing_client_update():
    cfg, rng = Config(), np.random.default_rng(1)
    w = mlp.init_weights(30, cfg.hidden, rng)
    new = lambda d: [a + d for a in w]
    stale, plain = core.Aggregator("stale", 0.5), core.Aggregator("fedavg", 0.5)
    for agg in (stale, plain):
        agg.step(1, w, {0: (new(1), 100), 1: (new(5), 100)})
    s = stale.step(2, w, {0: (new(1), 100)})   # client 1 is silent, its old +5 delta is reused (weight 100 * 0.5)
    p = plain.step(2, w, {0: (new(1), 100)})
    assert np.allclose(p[0], w[0] + 1)
    assert not np.allclose(s[0], p[0])        # client 1's cached delta still contributes


def test_fault_schedule_rates():
    cfg = replace(Config(), num_rounds=2000)
    ind = core.fault_schedule(cfg, "independent", 0.4, 3)
    assert (ind.sum(1) == 2).all()                         # exactly round(0.4 * 5) clients per round
    bur = core.fault_schedule(cfg, "bursty", 0.4, 3)
    assert abs(bur.mean() - 0.4) < 0.05
    assert not core.fault_schedule(cfg, "bursty", 0.0, 3).any()


def test_wire_roundtrip_and_no_pickle():
    a, b = socket.socketpair()
    w = mlp.init_weights(30, (32, 16), np.random.default_rng(0))
    wire.send(a, "round", round=np.int64(7), **wire.pack(w))
    msg, size = wire.recv(b)
    assert str(msg["type"]) == "round" and int(msg["round"]) == 7 and size > 0
    assert all(np.array_equal(x, y) for x, y in zip(w, wire.weights(msg)))


def test_artifact_roundtrip():
    X, y = data.load_raw()
    *_, sc = data.split_and_scale(X, y, 42)
    w = mlp.init_weights(30, (32, 16), np.random.default_rng(0))
    out = artifact.load(artifact.dump(w, sc, data.feature_names(), {"version": 3}))
    assert out["meta"]["version"] == 3 and len(out["feature_names"]) == 30
    assert all(np.array_equal(x, y) for x, y in zip(w, out["weights"]))
