"""FL client service: a long-lived worker that owns one shard of the training data.

 * connects to the coordinator over TCP and reconnects forever (exponential back-off, max 5 s)
 * receives a "session" message (distribution, failure model, seed ...) and derives its own data shard and
   fault schedule from it, then answers every "round" message with a locally trained model
 * exposes a tiny HTTP side-car: GET /healthz (container health check) and POST /crash (chaos testing;
   needs the internal token, only reachable on the private network)
Only model weights and the number of local examples leave this process, never data rows.
"""
import json
import logging
import os
import socket
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from flcore import core, data, wire
from flcore.config import Config

env = os.environ.get
CID = int(env("CLIENT_ID", "0"))
HOST, PORT = env("COORDINATOR_HOST", "coordinator"), int(env("COORDINATOR_PORT", "5000"))
HEALTH_PORT = int(env("HEALTH_PORT", "8000"))
TOKEN = env("INTERNAL_TOKEN", "dev-token")
CFG = replace(Config(), num_clients=int(env("NUM_CLIENTS", "5")))

logging.basicConfig(level=logging.INFO, format=f"%(asctime)s %(levelname)s client-{CID} %(message)s")
log = logging.getLogger("client")
state = {"connected": False, "session": None, "rounds_done": 0, "started": time.time()}


class Side(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep health-check probes out of the logs
        pass

    def _json(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/healthz", "/readyz"):
            self._json(200, {"client": CID, "connected": state["connected"], "session": bool(state["session"]),
                             "rounds_done": state["rounds_done"], "uptime": round(time.time() - state["started"], 1)})
        else:
            self._json(404, {"detail": "not found"})

    def do_POST(self):
        if self.path != "/crash":
            return self._json(404, {"detail": "not found"})
        if self.headers.get("x-internal-token") != TOKEN:
            return self._json(403, {"detail": "forbidden"})
        self._json(202, {"client": CID, "action": "crashing"})
        log.warning("CRASH requested - exiting with status 1 (the container runtime should restart me)")
        threading.Timer(0.2, lambda: os._exit(1)).start()


def prepare(msg, X, y):
    """Derive this client's shard and fault schedule from the session description."""
    cfg = replace(CFG, num_rounds=int(msg["num_rounds"]))
    dist, failure, rate, seed = str(msg["dist"]), str(msg["failure"]), float(msg["rate"]), int(msg["seed"])
    idx = core.make_clients(cfg, dist, seed, y)[CID]
    off = core.fault_schedule(cfg, failure, rate, seed)
    log.info("session: dist=%s failure=%s rate=%.2f seed=%d -> %d local examples, %.0f%% phishing",
             dist, failure, rate, seed, len(idx), 100 * y[idx].mean())
    return {"cfg": cfg, "seed": seed, "idx": idx, "off": off}


def serve(sock, X, y):
    wire.send(sock, "hello", id=CID)
    state["connected"] = True
    log.info("connected to coordinator %s:%d", HOST, PORT)
    while True:
        msg, _ = wire.recv(sock)
        kind = str(msg["type"])
        if kind == "session":
            state["session"] = prepare(msg, X, y)
        elif kind == "stop":
            state["session"] = None
        elif kind == "round":
            s, rnd = state["session"], int(msg["round"])
            if s is None:
                continue
            if s["off"][rnd - 1, CID]:
                log.info("round %d: injected omission fault, staying silent", rnd)
                continue
            new = core.local_update(s["cfg"], s["seed"], CID, rnd, wire.weights(msg), X[s["idx"]], y[s["idx"]])
            wire.send(sock, "update", round=rnd, n=len(s["idx"]), **wire.pack(new))
            state["rounds_done"] += 1


def main():
    threading.Thread(target=lambda: ThreadingHTTPServer(("0.0.0.0", HEALTH_PORT), Side).serve_forever(),
                     daemon=True, name="side-car").start()
    (X, y), _, _, _ = data.split_and_scale(*data.load_raw(), CFG.split_seed)
    delay = 0.2
    while True:
        try:
            with socket.create_connection((HOST, PORT), timeout=5) as sock:
                sock.settimeout(None)
                delay = 0.2
                serve(sock, X, y)
        except (OSError, ConnectionError) as e:
            if state["connected"]:
                log.warning("lost the coordinator: %s", e)
            state["connected"], state["session"] = False, None
            time.sleep(delay)
            delay = min(delay * 2, 5.0)


if __name__ == "__main__":
    main()
