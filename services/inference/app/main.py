"""Inference service: holds the current global model and classifies feature vectors.

The model lives in a file on a volume shared by all replicas (MODEL_DIR/model.npz). Each request
checks the file's mtime, so after the coordinator publishes a new model every replica picks it up.
That keeps the service stateless and horizontally scalable.
"""
import hmac
import logging
import os
import shutil
import tempfile
import threading
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from flcore import artifact, model as mlp

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s inference %(message)s")
log = logging.getLogger("inference")

MODEL_DIR = os.environ.get("MODEL_DIR", "/data")
BOOTSTRAP = os.environ.get("BOOTSTRAP_MODEL", "/app/bootstrap_model.npz")
TOKEN = os.environ.get("INTERNAL_TOKEN", "dev-token")
MODEL_FILE = os.path.join(MODEL_DIR, "model.npz")

app = FastAPI(title="inference-service", version="1.0")
_state = {"mtime": None, "path": None, "m": None}
_lock = threading.Lock()


def _current_path():
    return MODEL_FILE if os.path.exists(MODEL_FILE) else (BOOTSTRAP if os.path.exists(BOOTSTRAP) else None)


def get_model():
    path = _current_path()
    if path is None:
        raise HTTPException(503, "No model available yet. Run a training session first.")
    mtime = os.stat(path).st_mtime_ns
    with _lock:
        if _state["path"] != path or _state["mtime"] != mtime:
            with open(path, "rb") as f:
                _state.update(m=artifact.load(f.read()), path=path, mtime=mtime)
            m = _state["m"]["meta"]
            log.info("loaded model version=%s source=%s from %s", m.get("version"), m.get("source"), path)
        return _state["m"]


class PredictRequest(BaseModel):
    features: dict[str, int | None]


def _proba(m, raw):
    x = ((raw - m["scaler"]["mu"]) / m["scaler"]["sd"]).astype(np.float32)[None, :]
    return float(mlp.predict_proba(m["weights"], x)[0])


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    get_model()
    return {"status": "ready"}


@app.get("/model")
def model_info():
    m = get_model()
    return {"meta": m["meta"], "n_features": len(m["feature_names"])}


@app.post("/predict")
def predict(req: PredictRequest):
    m = get_model()
    names, fill = m["feature_names"], m["scaler"]["fill"]
    unknown_keys = [k for k in req.features if k not in names]
    if unknown_keys:
        raise HTTPException(422, f"Unknown feature(s): {', '.join(unknown_keys[:5])}")
    raw, imputed = np.zeros(len(names), dtype=np.float32), []
    for i, n in enumerate(names):
        v = req.features.get(n)
        if v is None:
            raw[i] = fill[i]; imputed.append(n)
        elif v in (-1, 0, 1):
            raw[i] = v
        else:
            raise HTTPException(422, f"Feature {n} must be -1, 0, 1 or null (got {v}).")
    p = _proba(m, raw)
    # simple occlusion explanation: how much does the phishing probability move if this feature
    # is replaced by the training average (a neutral value)?
    factors = []
    for i, n in enumerate(names):
        if n in imputed:
            continue
        neutral = raw.copy(); neutral[i] = m["scaler"]["mu"][i]
        factors.append({"feature": n, "value": int(raw[i]), "effect": round(p - _proba(m, neutral), 4)})
    factors.sort(key=lambda f: -abs(f["effect"]))
    meta = m["meta"]
    log.info("predict p=%.3f imputed=%d model_v=%s", p, len(imputed), meta.get("version"))
    return {"label": "phishing" if p >= 0.5 else "legitimate", "phishing_probability": round(p, 4),
            "imputed": imputed, "top_factors": factors[:6],
            "model": {"version": meta.get("version"), "source": meta.get("source"),
                      "trained_at": meta.get("trained_at"), "test_f1": (meta.get("metrics") or {}).get("f1")}}


@app.put("/internal/model", status_code=201)
async def publish_model(request: Request):
    """Called by the coordinator when a training session finishes. Not routed by the gateway."""
    if not hmac.compare_digest(request.headers.get("x-internal-token", ""), TOKEN):
        raise HTTPException(403, "forbidden")
    body = await request.body()
    try:
        new = artifact.load(body)
    except Exception:
        raise HTTPException(400, "not a valid model archive")
    try:
        cur = get_model()["meta"].get("version") or 0
    except HTTPException:
        cur = 0
    new["meta"]["version"] = int(cur) + 1
    os.makedirs(MODEL_DIR, exist_ok=True)
    data = artifact.dump(new["weights"], new["scaler"], new["feature_names"], new["meta"])
    fd, tmp = tempfile.mkstemp(dir=MODEL_DIR, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, MODEL_FILE)  # atomic: replicas never see a half-written file
    log.info("published model version=%s source=%s", new["meta"]["version"], new["meta"].get("source"))
    return {"version": new["meta"]["version"]}
