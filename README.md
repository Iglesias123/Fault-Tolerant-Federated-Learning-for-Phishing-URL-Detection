# Phishing-FL Platform

A cloud-native web application built from the federated-learning phishing-detection study
(`phishing_fl_v2`). Several independent services cooperate: federated clients train a phishing
classifier together without sharing their data, a coordinator runs the rounds, an inference service
serves the resulting model, and a web app lets you **run and break experiments live** and **check a
website** with the trained model.

## Quick start

```bash
cp .env.example .env          # optional: change INTERNAL_TOKEN
docker compose up --build     # builds 5 images, starts 9 containers (4 services + 5 FL clients)
# open http://localhost:8080
```

Check that everything works end to end (needs only Python 3, no packages):

```bash
python scripts/e2e_test.py http://localhost:8080
```

No Docker? `pip install -r requirements.txt && python scripts/run_local.py` starts the same services
as plain processes on the same URL. Clients are restarted by a small supervisor, like Docker's restart policy.

## Architecture

```mermaid
flowchart LR
  B[Browser] -->|HTTP :8080| G[gateway<br/>API gateway + web app]
  G -->|/api/training| C[coordinator<br/>FL server + control API]
  G -->|/api/inference| I[inference<br/>model store + predict]
  G -->|/api/features| F[features<br/>URL to feature vector]
  C <-->|TCP :5000<br/>weights / updates| K0[fl-client-0]
  C <-->|TCP :5000| K1[fl-client-1 ... fl-client-4]
  C -->|PUT /internal/model<br/>when training ends| I
  C -.->|POST /crash<br/>chaos button| K0
  I --- V[(model-store<br/>volume)]
  C --- D[(coordinator-data<br/>volume)]
```

| Service | Responsibility | Talks via | State | Scaling |
|---|---|---|---|---|
| **gateway** | Serves the web app, routes `/api/<service>/…`, blocks `/internal/` paths, rate-limits, request ids, clean 502/504 errors | HTTP | none | replicas behind a load balancer |
| **coordinator** | Runs one FL session: sends the global model, waits for updates until a deadline, aggregates (FedAvg or stale-reuse), evaluates, publishes the model | HTTP (control) + TCP (FL data plane) | current session, history on a volume | **exactly 1** (owns the TCP port and the session) |
| **fl-client ×5** | Owns one data shard, trains locally, answers rounds, reconnects forever, exposes `/healthz` and `/crash` | TCP + tiny HTTP side-car | its shard (simulated from the dataset file) | one container per participant |
| **inference** | Holds the current global model, `POST /predict` with a per-feature explanation | HTTP | model file on a shared volume (re-read when it changes) | stateless, scale freely |
| **features** | URL string → the 9 to 10 lexical UCI features; publishes the feature catalog. Never fetches the URL | HTTP | none | stateless, scale freely |

Only the gateway publishes a port. Every other service is reachable only on the private Compose network.

### Why this split
* **By capability, not by layer:** training orchestration, model serving and URL feature extraction
  change for different reasons and need different scaling (the coordinator must be a singleton, the
  other two can have many replicas), which a single monolith could not offer.
* **Each service owns its data:** the coordinator owns session history, the inference service owns the
  model file; nobody reads another service's storage, they call its API (the coordinator *publishes* a
  model with `PUT /internal/model`).
* **Failure is a feature to demonstrate:** the FL data plane tolerates crashes and omissions by design
  (deadline, aggregation over the clients that answered, optional reuse of stale updates), and the container
  runtime brings a crashed client back; the client then re-joins the running session on its own.

### Cloud-native checklist (what is implemented)
* One image per service, non-root user, `cap_drop: ALL`, `no-new-privileges`, CPU and memory limits
* Configuration only through environment variables (see `docker-compose.yml`, `.env.example`)
* Health checks on every container (`/healthz`, `/readyz`) and `depends_on: service_healthy` ordering
* `restart: unless-stopped` self-healing, log rotation, logs on stdout
* Persistent named volumes for the model and the session history
* Internal-only endpoints protected twice: not routed by the gateway and requiring `X-Internal-Token`
* Stateless services can be scaled; the inference replicas share the model through the volume

## Demo script (5 minutes)
1. Open the app. The status strip shows each service and `clients 5/5`.
2. **Training tab:** pick *Severe non-IID*, dropout 40 %, *Bursty*, *FedAvg*, press **Start training**.
   Watch the F1 curve and the participation matrix fill (green = updated, amber = injected fault).
3. While it runs press **Crash** on one client: its tile turns offline, the matrix shows a red cell, training
   continues with the remaining clients, and a few rounds later the container is back and green again.
4. Repeat with *Stale reuse*: compare how the curve behaves (the research question of your study).
5. When the run ends, the result card says the model was published as version *n*.
6. **Check a website tab:** analyse a URL. The page shows which features were read from the URL, the
   verdict, and which features moved the score. Add page evidence and press *Classify again*.
7. Optional, to show that stateless services can be replicated: `docker compose up -d --scale features=3`, then
   `docker compose ps`. Only the gateway publishes a port, so replicas do not clash, and the `inference`
   replicas share the model volume. Docker's DNS lists all replicas, but the gateway reuses keep-alive
   connections, so the load is not spread evenly; a real load balancer (or a Kubernetes Service) would do that.

## API (all through the gateway, `http://localhost:8080/api/...`)

| Method and path | Purpose |
|---|---|
| `GET  /training/status` | Full state: params, per-round metrics, per-client status, connection events, result |
| `POST /training/sessions` | Start a session `{dist, rate, failure, method, seed, num_rounds, deadline, min_round_seconds}` (409 if busy or no client) |
| `POST /training/sessions/stop` | Stop after the current round |
| `GET  /training/sessions` | Last 20 finished sessions |
| `POST /training/clients/{id}/crash` | Terminate one client container |
| `GET  /training/system` | Health of every service and the connected clients |
| `POST /features/extract` | `{url}` → 30 features, `null` where the page itself would be needed |
| `GET  /features/catalog` | Names, descriptions and allowed values of the 30 features |
| `POST /inference/predict` | `{features: {name: -1/0/1/null}}` → label, probability, imputed list, top factors |
| `GET  /inference/model` | Metadata of the model being served |

Each backend service is a FastAPI app and serves interactive docs at `/docs`. To browse them, temporarily add
`ports: ["8001:8000"]` to that service in `docker-compose.yml` (the gateway deliberately hides them).

## How this relates to the research code
`libs/flcore/` is your research code: `model.py`, `partition.py`, `config.py` and `core.py`
(fault schedule + `Aggregator`) are copied unchanged apart from import style; `wire.py` is the length-prefixed
`.npz` protocol from `deploy.py` (no pickle). New: the long-lived clients that receive a *session description*
and derive their shard and fault schedule from it, the coordinator control API, model publishing and the
inference/feature services. `data.py` is a numpy-only version of your loader; the splits are identical
(7737 / 1659 / 1659 rows, checked in the tests). Verified: sessions started from the web
app reproduce the stored runs of the study exactly (`noniid/0.2/independent/fedavg/seed 0` and
`noniid_severe/0.4/bursty/stale/seed 3`: identical test F1 in all 30 rounds). On a different CPU or BLAS the last
digits can differ (see the float-summation note in the original README), and a very slow machine can miss the round
deadline, which the matrix shows as grey "missed deadline" cells.

## Known limitations (say these before your lecturer does)
* **URL-only checks are weak.** Only about 10 of the 30 dataset features can be computed from a URL string; the other 20
  need the page, WHOIS or a search engine and are filled with the most common training value unless the user supplies them. The UI says so.
  Some dataset columns also do not behave like their documentation (for example `Prefix_Suffix = 1` never occurs in a phishing row), so the
  model leans on them heavily. Treat the checker as a demonstration of the architecture, not a detector.
* The five "clients" read the same CSV and cut their shard from it, as in the simulation study. A real deployment would have
  each organisation hold only its own data.
* The coordinator is a single point of failure by design (one session, one TCP port). Production would add leader election or a
  persisted session state; here a coordinator restart ends the running session.
* No TLS and no user authentication on the public side; the shared `INTERNAL_TOKEN` only protects internal endpoints.
  Put a TLS-terminating proxy in front and add auth before exposing it beyond a demo.
* The gateway returns 502/504 on a failing upstream but has no full circuit breaker or retries.

## Tests
```bash
pip install -r requirements.txt
python -m pytest -q tests          # 19 unit/service tests: aggregation, wire format, feature rules, API, gateway
python scripts/e2e_test.py         # against a running stack
```

## Layout
```
docker-compose.yml  .env.example  requirements.txt
libs/flcore/        shared research code (model, partition, aggregation, wire format, data)
services/{gateway,coordinator,fl-client,inference,features}/   Dockerfile + app/ (+ web/ for the gateway)
data/               UCI Phishing Websites CSV
scripts/            run_local.py (no Docker), e2e_test.py
tests/
```

## Dataset
R. Mohammad and L. McCluskey, *Phishing Websites*, UCI Machine Learning Repository (id 327),
https://doi.org/10.24432/C51W2X, licensed CC BY 4.0. 11,055 rows, 30 features.
