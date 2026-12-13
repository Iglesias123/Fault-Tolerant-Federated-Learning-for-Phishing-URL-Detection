"""End-to-end check of a RUNNING stack (Docker or run_local.py), through the public gateway only.

    python scripts/e2e_test.py [http://localhost:8080]

Trains a short federated session, crashes client 2 in the middle (it must come back by itself),
then checks that the new model was published and that the checker still answers. Stdlib only.
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/") + "/api"


def call(path, body=None, method=None):
    req = urllib.request.Request(BASE + path, method=method or ("POST" if body is not None else "GET"),
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        sys.exit(1)


for _ in range(60):  # wait for the stack
    try:
        s, sysinfo = call("/training/system")
        if s == 200 and len(sysinfo["clients"]["connected"]) == sysinfo["clients"]["total"] and sysinfo["inference"]["ok"] and sysinfo["features"]["ok"]:
            break
    except OSError:
        pass
    time.sleep(2)
else:
    check(False, "all services and all clients are up within 2 minutes")
check(True, f"all services up, {sysinfo['clients']['total']} clients connected")

v0 = (sysinfo["inference"]["model"] or {}).get("version", 0)
s, _ = call("/training/sessions", {"dist": "noniid", "rate": 0.2, "failure": "independent", "method": "stale",
                                    "num_rounds": 16, "deadline": 1.0, "min_round_seconds": 0.4})
check(s == 202, "training session accepted")
check(call("/training/sessions", {})[0] == 409, "second session is refused while one is running")

crashed = False
while True:
    s, st = call("/training/status")
    if st["round"] >= 4 and not crashed:
        check(call("/training/clients/2/crash", {})[0] == 202, "crash of client 2 accepted")
        crashed = True
    if st["state"] != "running":
        break
    time.sleep(0.3)
check(st["state"] == "finished", f"session finished ({st['state']})")
rows = st["rounds"]
check(any(r["client_status"][2] == "down" for r in rows), "the crash was visible in the round log")
time.sleep(8)  # let the restarted container reconnect
_, now = call("/training/system")
check(2 in now["clients"]["connected"], "client 2 restarted and re-connected on its own")
check(st["result"]["test"]["f1"] > 0.85, f"test F1 {st['result']['test']['f1']:.3f} is above 0.85")
check(st["result"]["published"]["ok"], "model published to the inference service")
check(now["inference"]["model"]["version"] > v0 and now["inference"]["model"]["source"] == "federated", "inference serves the new federated model")

_, ex = call("/features/extract", {"url": "http://a.b.c.secure-bank-login.com:8081/verify"})
s, pred = call("/inference/predict", {"features": ex["features"]})
check(s == 200 and pred["label"] in ("phishing", "legitimate"), f"prediction works ({pred['label']}, {pred['phishing_probability']})")
check(call("/inference/internal/model", {})[0] == 404, "internal endpoint is not reachable through the gateway")
print("\nAll checks passed.")
