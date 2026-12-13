"""Feature service: turns a URL into the UCI phishing feature vector (the URL-only part) and publishes
the feature catalog. Stateless: scale it horizontally."""
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from catalog import NAMES, as_json
from extract import BadUrl, extract

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s features %(message)s")
log = logging.getLogger("features")
app = FastAPI(title="features-service", version="1.0")


class ExtractRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    return {"status": "ready", "features": len(NAMES)}


@app.get("/catalog")
def catalog():
    return {"features": as_json()}


@app.post("/extract")
def extract_features(req: ExtractRequest):
    try:
        out = extract(req.url)
    except BadUrl as e:
        raise HTTPException(422, str(e))
    feats = {n: out["features"].get(n) for n in NAMES}
    derived = [n for n, v in feats.items() if v is not None]
    log.info("extract host=%s derived=%d", out["host"], len(derived))
    return {"url": out["url"], "host": out["host"], "scheme": out["scheme"], "features": feats,
            "derived": derived, "unknown": [n for n in NAMES if n not in derived]}
