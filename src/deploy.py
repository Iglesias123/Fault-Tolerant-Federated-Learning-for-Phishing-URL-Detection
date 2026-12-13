"""Real client-server deployment over TCP (one server process + K client processes).

One command on one computer:
  python src/deploy.py local --dist noniid --rate 0.4 --failure bursty --method stale
Automatic crash demo (kills client 2 when round 8 starts, restarts it when round 14 starts; logs events):
  python src/deploy.py local --crash-client 2 --crash-round 8 --restart-round 14 --log deploy_crash_log.json
For a clean crash demo (no scheduled faults mixed in) add: --rate 0 --failure independent --min-round-seconds 1.5
Manual crash demo: run "local" (or the separate terminals below) and press Ctrl+C in ONE client's terminal.
Separate terminals or separate computers (each needs this repo and the data file):
  python src/deploy.py server --host 0.0.0.0 --port 5000 [options]
  python src/deploy.py client --id 0 --host <server-ip> --port 5000 [same options]   (ids 0..4)

Messages are a 4-byte length followed by an .npz archive (no pickle). Only model weights and the
client's sample count are sent; rows of data never leave a client.
A scheduled fault is an omission failure: the client does not answer and the server waits until the
round deadline. Killing a client process (crash failure) is also tolerated, and it may reconnect.
"""
import argparse
import io
import json
import os
import platform
import queue
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np

import core
import data
import model as mlp
from config import Config


def send(sock, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    msg = struct.pack("!I", buf.tell()) + buf.getvalue()
    sock.sendall(msg)
    return len(msg)


def _exact(sock, n):
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        out += chunk
    return bytes(out)


def recv(sock):
    n = struct.unpack("!I", _exact(sock, 4))[0]
    with np.load(io.BytesIO(_exact(sock, n)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}, n + 4


def weights(msg):
    return [msg[f"w{i}"] for i in range(sum(k.startswith("w") for k in msg))]


def pack(w):
    return {f"w{i}": a for i, a in enumerate(w)}


def server(cfg, a, hook=None):
    (_, _), va, te = data.split_and_scale(*data.load_raw(), cfg.split_seed)
    conns, inbox, events, cur = {}, queue.Queue(), [], {"round": 0}
    t_start = time.time()
    note = lambda kind, cid: events.append({"t": round(time.time() - t_start, 3), "round": cur["round"],
                                            "event": kind, "client": cid})
    ls = socket.create_server((a.host, a.port))

    def reader(cid, sock):
        try:
            while True:
                inbox.put((cid, *recv(sock)))
        except (OSError, ConnectionError):
            if conns.get(cid) is sock:
                del conns[cid]
                if cur.get("done"):
                    return  # normal shutdown, not a failure
                note("disconnected", cid)
                print(f"server: client {cid} disconnected (round {cur['round']})", flush=True)

    def acceptor():
        while True:
            try:
                sock, _ = ls.accept()
                hello, _ = recv(sock)
            except (OSError, ConnectionError):
                return
            cid = int(hello["id"])
            conns[cid] = sock
            note("connected", cid)
            print(f"server: client {cid} connected (round {cur['round']})", flush=True)
            threading.Thread(target=reader, args=(cid, sock), daemon=True).start()

    threading.Thread(target=acceptor, daemon=True).start()
    print("server: waiting for clients", flush=True)
    while len(conns) < cfg.num_clients:
        time.sleep(0.05)

    w = mlp.init_weights(va[0].shape[1], cfg.hidden, np.random.default_rng([a.seed, 0]))
    agg, log, t0 = core.Aggregator(a.method, cfg.gamma), [], time.time()
    for rnd in range(1, cfg.num_rounds + 1):
        start, down, up, waiting, replies = time.time(), 0, 0, set(), {}
        cur["round"] = rnd
        if hook:
            hook(rnd)  # used by the automatic crash demo (local mode only)
        for cid, sock in list(conns.items()):
            try:
                down += send(sock, round=rnd, **pack(w))
                waiting.add(cid)
            except OSError:
                pass
        while waiting:
            left = a.deadline - (time.time() - start)
            if left <= 0:
                break
            try:
                cid, msg, size = inbox.get(timeout=min(left, 0.1))
            except queue.Empty:
                waiting &= set(conns)  # do not wait for crashed clients
                continue
            if int(msg["round"]) != rnd:
                continue  # late reply from an earlier round is ignored
            replies[cid] = (weights(msg), int(msg["n"]))
            up += size
            waiting.discard(cid)
        w = agg.step(rnd, w, replies)
        time.sleep(max(0.0, a.min_round_seconds - (time.time() - start)))  # slow demo: time to press Ctrl+C / reconnect
        mv, mt = mlp.metrics(w, *va), mlp.metrics(w, *te)
        log.append({"round": rnd, "received": len(replies), "bytes_down": down, "bytes_up": up,
                    "received_ids": sorted(replies), "connected": sorted(conns),
                    "seconds": time.time() - start, "val_f1": mv["f1"], "test_f1": mt["f1"]})
        print(f"round {rnd:2d}  replies {len(replies)}/{cfg.num_clients}  val_f1 {mv['f1']:.4f}  "
              f"test_f1 {mt['f1']:.4f}  {log[-1]['seconds']:.2f}s", flush=True)
    cur["done"] = True
    for sock in list(conns.values()):
        try:
            send(sock, stop=1)
        except OSError:
            pass
    ls.close()
    with open(a.log, "w") as f:
        json.dump({"args": vars(a), "total_seconds": time.time() - t0, "events": events, "rounds": log,
                   "env": {"python": platform.python_version(), "os": platform.platform(),
                           "machine": platform.machine(), "processor": platform.processor(),
                           "cpu_count": os.cpu_count()}}, f, indent=1)
    print(f"server: finished, log written to {a.log}")


def client(cfg, a):
    (X, y), _, _ = data.split_and_scale(*data.load_raw(), cfg.split_seed)
    idx = core.make_clients(cfg, a.dist, a.seed, y)[a.id]
    X, y = X[idx], y[idx]
    off = core.fault_schedule(cfg, a.failure, a.rate, a.seed)
    for _ in range(100):
        try:
            sock = socket.create_connection((a.host, a.port))
            break
        except OSError:
            time.sleep(0.2)
    else:
        sys.exit("client: cannot reach the server")
    send(sock, id=a.id)
    while True:
        try:
            msg, _ = recv(sock)
        except (OSError, ConnectionError):
            return
        if "stop" in msg:
            return
        rnd = int(msg["round"])
        if off[rnd - 1, a.id]:
            continue  # injected omission fault
        new = core.local_update(cfg, a.seed, a.id, rnd, weights(msg), X, y)
        send(sock, round=rnd, n=len(y), **pack(new))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["local", "server", "client"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--id", type=int, default=0)
    p.add_argument("--dist", default="noniid", choices=["iid", "noniid", "noniid_severe"])
    p.add_argument("--rate", type=float, default=0.4)
    p.add_argument("--failure", default="bursty", choices=["independent", "bursty"])
    p.add_argument("--method", default="stale", choices=["fedavg", "stale"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deadline", type=float, default=2.0, help="seconds the server waits per round")
    p.add_argument("--min-round-seconds", type=float, default=0.0,
                   help="server pauses so a round lasts at least this long (e.g. 1.5 for a crash demo)")
    p.add_argument("--log", default="deploy_log.json")
    p.add_argument("--crash-client", type=int, default=None, help="local mode: kill this client process ...")
    p.add_argument("--crash-round", type=int, default=8, help="... when this round starts")
    p.add_argument("--restart-round", type=int, default=None, help="... and start it again when this round starts")
    a = p.parse_args()
    cfg = Config()
    if a.role == "server":
        server(cfg, a)
    elif a.role == "client":
        client(cfg, a)
    else:
        # options meant for the launcher only must not be forwarded to the client processes
        drop = {"--crash-client", "--crash-round", "--restart-round", "--log"}
        common, it = [], iter(sys.argv[2:])
        for tok in it:
            if tok in drop:
                next(it, None)
            else:
                common.append(tok)
        start = lambda i: subprocess.Popen([sys.executable, __file__, "client", "--id", str(i), *common])
        procs = {i: start(i) for i in range(cfg.num_clients)}

        def hook(rnd):
            if a.crash_client is None:
                return
            if rnd == a.crash_round:
                print(f"launcher: KILLING client {a.crash_client} (crash failure)", flush=True)
                procs[a.crash_client].kill()
            elif a.restart_round is not None and rnd == a.restart_round:
                print(f"launcher: RESTARTING client {a.crash_client}", flush=True)
                procs[a.crash_client] = start(a.crash_client)
        try:
            server(cfg, a, hook)
        finally:
            for pr in procs.values():
                pr.terminate()

if __name__ == "__main__":
    main()
