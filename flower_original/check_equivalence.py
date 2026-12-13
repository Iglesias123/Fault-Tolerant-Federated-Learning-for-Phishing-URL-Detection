"""Optional (needs flwr[simulation]): your original Flower code vs results/ at 0% dropout.
Run from the project root after run_experiments.py:  python flower_original/check_equivalence.py"""
import json, os
import data, run_experiments as R
from config import Config

cfg = Config()
csv = os.path.join("data", "phishing_websites.csv")
tr, va, te = data.split_and_scale(*data.load_raw("csv:" + csv))
for d in ("iid", "noniid"):
    R.run_federated(cfg, d, 0.0, 0, tr, va, te, os.path.abspath(f"flower_{d}.json"))
    a = json.load(open(f"flower_{d}.json"))["curve"][1:]
    b = json.load(open(f"results/runs/{d}__0.0__none__fedavg__0.json"))["curve"]
    print(d, "max |val_f1 difference| =", max(abs(x["val_f1"] - y["val_f1"]) for x, y in zip(a, b)))
