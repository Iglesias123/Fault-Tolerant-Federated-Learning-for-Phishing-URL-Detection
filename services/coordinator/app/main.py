"""Coordinator service = FL server + control API.

Control plane (HTTP, this file):   start/stop sessions, status, crash a client, system health.
Data plane (TCP, hub.py/session.py): model weights to / updates from the FL client services.
Stateful (one session, one TCP port): run exactly ONE replica. Scale the clients, not the coordinator.
"""
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from flcore.config import Config
from hub import Hub
from session import Runner, SessionError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("coordinator")

env = os.environ.get
SETTINGS = {
    "data_path": env("DATA_PATH", "/app/data/phishing_websites.csv"),
    "data_dir": env("DATA_DIR", "/data"),
    "inference_url": env("INFERENCE_URL", "http://inference:8000").rstrip("/"),
    "features_url": env("FEATURES_URL", "http://features:8000").rstrip("/"),
    "client_url": env("CLIENT_URL_TEMPLATE", "http://fl-client-{id}:8000"),
    "token": env("INTERNAL_TOKEN", "dev-token"),
}
CFG = replace(Config(), num_clients=int(env("NUM_CLIENTS", "5")))
DEFAULT_DEADLINE = float(env("ROUND_DEADLINE", "1.5"))
DEFAULT_PACE = float(env("MIN_ROUND_SECONDS", "0.5"))

hub = Hub(env("FL_HOST", "0.0.0.0"), int(env("FL_PORT", "5000")))
runner: Runner | None = None


@asynccontextmanager
async def lifespan(_app):
    global runner
    runner = Runner(hub, CFG, SETTINGS)
    hub.start()
    yield


app = FastAPI(title="coordinator-service", version="1.0", lifespan=lifespan)


class SessionRequest(BaseModel):
    dist: Literal["iid", "noniid", "noniid_severe"] = "noniid"
    rate: float = Field(0.2, ge=0.0, le=0.8, description="long-run fraction of clients that miss a round")
    failure: Literal["independent", "bursty"] = "independent"
    method: Literal["fedavg", "stale"] = "fedavg"
    seed: int = Field(0, ge=0, le=9999)
    num_rounds: int = Field(30, ge=1, le=100)
    deadline: float = Field(DEFAULT_DEADLINE, ge=0.2, le=10)
    min_round_seconds: float = Field(DEFAULT_PACE, ge=0, le=5)


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    if runner is None:
        raise HTTPException(503, "starting")
    return {"status": "ready", "clients_connected": hub.connected()}


@app.get("/status")
def status():
    return runner.snapshot()


@app.get("/sessions")
def sessions():
    return {"sessions": list(reversed(runner.history))}


@app.post("/sessions", status_code=202)
def start_session(req: SessionRequest):
    try:
        runner.start(req.model_dump())
    except SessionError as e:
        raise HTTPException(409, str(e))
    return {"state": "running"}


@app.post("/sessions/stop", status_code=202)
def stop_session():
    runner.stop()
    return {"state": "stopping"}


@app.post("/clients/{cid}/crash", status_code=202)
def crash_client(cid: int):
    """Chaos button: ask one client container to terminate itself. The container runtime restarts it
    (restart policy) and the client re-joins the running session on its own."""
    if not 0 <= cid < CFG.num_clients:
        raise HTTPException(404, "no such client")
    if cid not in hub.connected():
        raise HTTPException(409, "client is not connected")
    try:
        httpx.post(SETTINGS["client_url"].format(id=cid) + "/crash", timeout=3,
                   headers={"x-internal-token": SETTINGS["token"]}).raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(502, f"could not reach client {cid}: {e}")
    log.warning("crash requested for client %d", cid)
    return {"client": cid, "action": "crash"}


def _probe(url):
    try:
        r = httpx.get(url, timeout=1.5)
        return {"ok": r.status_code == 200, "detail": r.json() if r.status_code == 200 else None}
    except httpx.HTTPError:
        return {"ok": False, "detail": None}


@app.get("/system")
def system():
    """Aggregated health for the dashboard's status strip."""
    inf = _probe(SETTINGS["inference_url"] + "/model")
    feat = _probe(SETTINGS["features_url"] + "/readyz")
    return {"coordinator": {"ok": True}, "inference": {"ok": inf["ok"], "model": (inf["detail"] or {}).get("meta")},
            "features": {"ok": feat["ok"]},
            "clients": {"connected": hub.connected(), "total": CFG.num_clients}}
