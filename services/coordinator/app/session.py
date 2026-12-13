"""One federated-learning session at a time: rounds, deadline, aggregation, metrics, publishing."""
import copy
import json
import logging
import os
import queue
import threading
import time
from dataclasses import replace

import httpx
import numpy as np

from flcore import artifact, core, data, model as mlp, wire
from flcore.config import Config

log = logging.getLogger("session")


class SessionError(Exception):
    pass


class Runner:
    def __init__(self, hub, cfg, settings):
        self.hub, self.cfg, self.s = hub, cfg, settings
        X, y = data.load_raw(settings["data_path"])
        self.tr, self.va, self.te, self.scaler = data.split_and_scale(X, y, cfg.split_seed)
        self.feature_names = data.feature_names(settings["data_path"])
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._st = {"state": "idle", "params": None, "round": 0, "rounds": [], "result": None, "error": None,
                    "partition": None, "started_at": None, "finished_at": None}
        self.history = self._load_history()

    # ---- state ----------------------------------------------------------------------------
    def snapshot(self):
        with self._lock:
            st = copy.deepcopy(self._st)
        conn = set(self.hub.connected())
        part = st["partition"] or [{} for _ in range(self.cfg.num_clients)]
        st["clients"] = [{"id": i, "connected": i in conn, **part[i]} for i in range(self.cfg.num_clients)]
        st["events"] = list(self.hub.events)[-40:]
        st["num_clients"] = self.cfg.num_clients
        return st

    def _set(self, **kw):
        with self._lock:
            self._st.update(kw)

    def _load_history(self):
        path = os.path.join(self.s["data_dir"], "sessions.jsonl")
        try:
            with open(path) as f:
                return [json.loads(l) for l in f.read().splitlines()[-20:]]
        except OSError:
            return []

    def _save_history(self, entry):
        self.history = (self.history + [entry])[-20:]
        try:
            os.makedirs(self.s["data_dir"], exist_ok=True)
            with open(os.path.join(self.s["data_dir"], "sessions.jsonl"), "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as e:
            log.warning("could not persist session history: %s", e)

    # ---- control --------------------------------------------------------------------------
    def start(self, p):
        if self._thread and self._thread.is_alive():
            raise SessionError("A session is already running.")
        if not self.hub.connected():
            raise SessionError("No FL client is connected yet.")
        cfg = replace(self.cfg, num_rounds=p["num_rounds"])
        idx = core.make_clients(cfg, p["dist"], p["seed"], self.tr[1])
        part = [{"n_train": int(len(i)), "phishing_ratio": round(float(self.tr[1][i].mean()), 3)} for i in idx]
        self._stop.clear()
        with self._lock:
            self._st.update(state="running", params=p, round=0, rounds=[], result=None, error=None,
                            partition=part, started_at=time.time(), finished_at=None)
        self._thread = threading.Thread(target=self._run, args=(p, cfg), daemon=True, name="session")
        self._thread.start()

    def stop(self):
        self._stop.set()

    # ---- the session ----------------------------------------------------------------------
    def _run(self, p, cfg):
        hub, t_start = self.hub, time.time()
        try:
            off = core.fault_schedule(cfg, p["failure"], p["rate"], p["seed"])
            session = {"dist": np.array(p["dist"]), "failure": np.array(p["failure"]), "rate": np.float64(p["rate"]),
                       "seed": np.int64(p["seed"]), "num_rounds": np.int64(p["num_rounds"])}
            hub.drain()
            hub.session_msg = session
            hub.round = 0
            hub.broadcast("session", **session)
            w = mlp.init_weights(self.va[0].shape[1], cfg.hidden, np.random.default_rng([p["seed"], 0]))
            agg, rounds = core.Aggregator(p["method"], cfg.gamma), []
            for rnd in range(1, cfg.num_rounds + 1):
                if self._stop.is_set():
                    break
                hub.round = rnd
                start, down, up, replies = time.time(), 0, 0, {}
                started_conn = hub.connected()
                waiting = set()
                for cid in started_conn:
                    try:
                        down += hub.send(cid, "round", round=np.int64(rnd), **wire.pack(w))
                        waiting.add(cid)
                    except OSError:
                        pass
                while waiting:
                    left = p["deadline"] - (time.time() - start)
                    if left <= 0:
                        break
                    try:
                        cid, msg, size = hub.inbox.get(timeout=min(left, 0.1))
                    except queue.Empty:
                        waiting &= set(hub.connected())  # a crashed client will not answer: stop waiting for it
                        continue
                    if str(msg["type"]) != "update" or int(msg["round"]) != rnd:
                        continue  # late reply from an earlier round
                    replies[cid] = (wire.weights(msg), int(msg["n"]))
                    up += size
                    waiting.discard(cid)
                w = agg.step(rnd, w, replies)
                time.sleep(max(0.0, p["min_round_seconds"] - (time.time() - start)))
                mv, mt = mlp.metrics(w, *self.va), mlp.metrics(w, *self.te)
                status = []
                for cid in range(cfg.num_clients):
                    if cid in replies:
                        status.append("ok")
                    elif cid not in started_conn:
                        status.append("down")      # not connected when the round started (crashed / restarting)
                    elif off[rnd - 1, cid]:
                        status.append("fault")     # scheduled omission failure
                    else:
                        status.append("late")      # connected, no fault scheduled, but no answer before the deadline
                row = {"round": rnd, "received": len(replies), "client_status": status,
                       "bytes_down": down, "bytes_up": up, "seconds": round(time.time() - start, 3),
                       "val_f1": round(mv["f1"], 5), "test_f1": round(mt["f1"], 5)}
                rounds.append(row)
                with self._lock:
                    self._st["round"] = rnd
                    self._st["rounds"] = list(rounds)
                log.info("round %2d replies %d/%d val_f1 %.4f test_f1 %.4f", rnd, len(replies), cfg.num_clients,
                         mv["f1"], mt["f1"])
            stopped = self._stop.is_set() and len(rounds) < cfg.num_rounds
            result = self._result(p, cfg, rounds, w, time.time() - t_start)
            if not stopped and rounds:
                result["published"] = self._publish(p, cfg, w, result)
            self._set(state="stopped" if stopped else "finished", result=result, finished_at=time.time())
            self._save_history({"finished_at": time.time(), "state": "stopped" if stopped else "finished",
                                "params": p, "result": result})
        except Exception as e:  # keep the service alive whatever happens in a session
            log.exception("session failed")
            self._set(state="error", error=str(e), finished_at=time.time())
        finally:
            hub.session_msg = None
            hub.broadcast("stop")

    def _result(self, p, cfg, rounds, w, seconds):
        if not rounds:
            return None
        hit = lambda thr: next((r["round"] for r in rounds if r["val_f1"] >= thr), None)
        mt = mlp.metrics(w, *self.te)
        return {"test": {k: round(v, 5) for k, v in mt.items()}, "rounds_run": len(rounds),
                "rounds_to_target": hit(cfg.target_f1), "rounds_to_target_loose": hit(cfg.target_f1_loose),
                "target_f1": cfg.target_f1, "target_f1_loose": cfg.target_f1_loose,
                "mb_total": round(sum(r["bytes_down"] + r["bytes_up"] for r in rounds) / 1e6, 3),
                "mean_replies": round(float(np.mean([r["received"] for r in rounds])), 2),
                "seconds": round(seconds, 1), "published": None}

    def _publish(self, p, cfg, w, result):
        meta = {"source": "federated", "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "rounds": result["rounds_run"], "metrics": result["test"],
                "session": {k: p[k] for k in ("dist", "rate", "failure", "method", "seed")}}
        body = artifact.dump(w, self.scaler, self.feature_names, meta)
        try:
            r = httpx.put(f"{self.s['inference_url']}/internal/model", content=body, timeout=10,
                          headers={"x-internal-token": self.s["token"], "content-type": "application/octet-stream"})
            r.raise_for_status()
            log.info("published model to inference service: %s", r.json())
            return {"ok": True, "version": r.json().get("version")}
        except Exception as e:
            log.warning("publishing the model failed: %s", e)
            return {"ok": False, "error": str(e)[:200]}
