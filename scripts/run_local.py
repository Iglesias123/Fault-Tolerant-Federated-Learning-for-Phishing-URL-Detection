"""Run the whole platform WITHOUT Docker (handy on a laptop without Docker, or for debugging).

    pip install -r requirements.txt
    python scripts/run_local.py            # then open http://localhost:8080

Starts: gateway :8080, coordinator :8001 (+ FL TCP :5000), inference :8002, features :8003 and 5 FL clients.
Clients are supervised: when one exits (e.g. after the "Crash" button) it is restarted after 1 s,
which is what Docker's `restart: unless-stopped` does in the compose setup.
"""
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / ".local"
PY = sys.executable
N = int(os.environ.get("NUM_CLIENTS", "5"))
BASE = {**os.environ,
        "PYTHONPATH": str(ROOT / "libs"), "PYTHONUNBUFFERED": "1", "NUM_CLIENTS": str(N),
        "DATA_PATH": str(ROOT / "data" / "phishing_websites.csv"), "INTERNAL_TOKEN": os.environ.get("INTERNAL_TOKEN", "dev-token"),
        "MODEL_DIR": str(LOCAL / "model"), "DATA_DIR": str(LOCAL / "coordinator"),
        "BOOTSTRAP_MODEL": str(LOCAL / "bootstrap_model.npz"),
        "INFERENCE_URL": "http://127.0.0.1:8002", "FEATURES_URL": "http://127.0.0.1:8003",
        "COORDINATOR_URL": "http://127.0.0.1:8001", "CLIENT_URL_TEMPLATE": "http://127.0.0.1:{port}",
        "FL_HOST": "127.0.0.1", "FL_PORT": "5000", "COORDINATOR_HOST": "127.0.0.1", "COORDINATOR_PORT": "5000"}
procs, stopping = [], threading.Event()


def uvicorn(name, port, extra=None):
    app_dir = ROOT / "services" / name / "app"
    env = {**BASE, **(extra or {})}
    return subprocess.Popen([PY, "-m", "uvicorn", "main:app", "--app-dir", str(app_dir), "--host", "127.0.0.1",
                             "--port", str(port), "--log-level", "warning"], env=env)


def supervised_client(cid):
    env = {**BASE, "CLIENT_ID": str(cid), "HEALTH_PORT": str(9100 + cid)}
    while not stopping.is_set():
        p = subprocess.Popen([PY, str(ROOT / "services" / "fl-client" / "app" / "client.py")], env=env)
        procs.append(p)
        p.wait()
        if not stopping.is_set():
            print(f"[supervisor] client {cid} exited with {p.returncode}, restarting in 1 s", flush=True)
            time.sleep(1)


def main():
    LOCAL.mkdir(exist_ok=True)
    if not (LOCAL / "bootstrap_model.npz").exists():
        subprocess.run([PY, "-m", "flcore.bootstrap", str(LOCAL / "bootstrap_model.npz")], env=BASE, check=True)
    procs.append(uvicorn("inference", 8002))
    procs.append(uvicorn("features", 8003))
    procs.append(uvicorn("coordinator", 8001, {"CLIENT_URL_TEMPLATE": "http://127.0.0.1:91{id:02d}"}))
    time.sleep(1.5)
    for i in range(N):
        threading.Thread(target=supervised_client, args=(i,), daemon=True).start()
    procs.append(uvicorn("gateway", 8080, {"WEB_DIR": str(ROOT / "services" / "gateway" / "web")}))
    print("\nPlatform is starting: open http://localhost:8080   (Ctrl+C to stop)\n", flush=True)

    def shutdown(*_):
        stopping.set()
        for p in procs:
            if p.poll() is None:
                p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
