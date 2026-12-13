"""API gateway: the only service published to the outside. It
  * serves the static web app,
  * routes /api/<service>/... to the right backend (training -> coordinator, inference, features),
  * blocks every /internal/ path, rate-limits the expensive endpoints, adds a request id, and
  * turns an unreachable backend into a clean 502/504 JSON error instead of hanging the browser.
"""
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s gateway %(message)s")
log = logging.getLogger("gateway")
env = os.environ.get

UPSTREAMS = {
    "training": env("COORDINATOR_URL", "http://coordinator:8000").rstrip("/"),
    "inference": env("INFERENCE_URL", "http://inference:8000").rstrip("/"),
    "features": env("FEATURES_URL", "http://features:8000").rstrip("/"),
}
WEB_DIR = Path(env("WEB_DIR", Path(__file__).resolve().parent.parent / "web"))
# (service, first path segment) -> max requests per window per client IP
LIMITS = {("inference", "predict"): 30, ("features", "extract"): 30, ("training", "sessions"): 20}
WINDOW = float(env("RATE_WINDOW_SECONDS", "10"))
hits = defaultdict(deque)

app = FastAPI(title="gateway", version="1.0", docs_url=None, redoc_url=None, openapi_url=None)
client = httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=3.0))


def limited(key, ip):
    limit = LIMITS.get(key)
    if limit is None:
        return False
    q, now = hits[(key, ip)], time.monotonic()
    while q and now - q[0] > WINDOW:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.api_route("/api/{service}/{path:path}", methods=["GET", "POST"])
async def proxy(service: str, path: str, request: Request):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    base = UPSTREAMS.get(service)
    segs = [s for s in path.split("/") if s]
    if base is None or ".." in segs or "internal" in segs or (segs and segs[0].startswith("_")):
        return JSONResponse({"detail": "not found"}, 404, headers={"x-request-id": rid})
    ip = request.client.host if request.client else "?"
    if request.method == "POST" and limited((service, segs[0] if segs else ""), ip):
        return JSONResponse({"detail": "Too many requests, slow down."}, 429, headers={"x-request-id": rid, "retry-after": str(int(WINDOW))})
    body = await request.body()
    if len(body) > 64 * 1024:
        return JSONResponse({"detail": "request too large"}, 413, headers={"x-request-id": rid})
    t0 = time.monotonic()
    try:
        r = await client.request(request.method, f"{base}/{path}", params=request.query_params, content=body,
                                 headers={"content-type": request.headers.get("content-type", "application/json"),
                                          "x-request-id": rid})
    except httpx.TimeoutException:
        return JSONResponse({"detail": f"{service} service timed out"}, 504, headers={"x-request-id": rid})
    except httpx.HTTPError:
        log.warning("rid=%s upstream %s unreachable", rid, service)
        return JSONResponse({"detail": f"{service} service is unavailable"}, 502, headers={"x-request-id": rid})
    log.info("rid=%s %s /%s/%s -> %d (%.0f ms)", rid, request.method, service, path, r.status_code, 1000 * (time.monotonic() - t0))
    return Response(r.content, r.status_code, media_type=r.headers.get("content-type"),
                    headers={"x-request-id": rid, "cache-control": "no-store"})


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
