# Federated phishing detection under client dropout (Flower simulation)

Experiment code for: *Fault-Tolerant Federated Learning for Phishing URL Detection: Effects of Client Dropout
and Communication Cost*. This is a **scaffold you must understand and own**: every `DECIDE` in
`src/config.py` is a design choice you have to justify in the report.

## What it does
- Data: UCI Phishing Websites (11,055 rows, 30 features). Stratified 70/15/15 split, fixed by `split_seed`.
  Scaling uses train statistics only (no leakage). Positive class = phishing.
- Model: small MLP in NumPy (weights are plain arrays, the format Flower exchanges).
- Federated: Flower simulation, 5 clients, standard FedAvg (average weighted by client dataset size).
- Dropout: each round the server sends the model to all clients, then discards the updates of
  `round(rate x 5)` random clients (rate 0.2 -> 1 client, 0.4 -> 2 clients) before FedAvg aggregates.
- Non-IID: Dirichlet label skew (`alpha` in config).
- Experiment grid: 2 distributions x 3 dropout rates x 10 seeds = 60 federated runs, plus 10 centralized runs.
  The centralized baseline uses the same initial weights and the same number of epochs.
- Metrics per round: validation/test accuracy, precision, recall, F1, FPR; bytes sent/received; wall-clock time.
- Analysis: Wilcoxon (RQ1), two-way ANOVA with eta-squared (RQ2, RQ3), convergence and rounds-to-target plots.

## Setup
```
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Tested with Python 3.12 and flwr 1.46.0. Flower's API changes between versions; if you use another
version and `fl_apps.py` fails, check the Flower docs for the ServerApp/ClientApp API of that version.

## Run
```
# 1. smoke test on FAKE data (about 2-3 minutes). Results are meaningless, it only checks the code runs.
python src/run_experiments.py --source synthetic --rounds 4 --n-seeds 2 --out results_smoke
python src/analysis.py --out results_smoke

# 2. real experiment (resumable: finished runs are skipped)
python src/run_experiments.py --source uci --out results
python src/analysis.py --out results
```
If `ucimlrepo` cannot download the data, download it from the UCI page and use `--source csv:<path>`
(last column = label, -1 phishing / 1 legitimate). Check that mapping on the dataset page.

## Do these BEFORE running the full experiment
1. Run the centralized baseline once and look at its test F1. If it is already above about 0.99, dropout will
   barely matter (ceiling effect). Discuss this honestly or change the setup.
2. Set `target_f1` from the baseline and write down why. Fix `num_rounds` so most runs can reach the target.
3. Choose `alpha`, learning rate, local epochs, and hidden sizes and write down the reason for each.

## Facts to put in the report (implementation and deployment section)
Python/Flower/NumPy versions, CPU/RAM of your machine, how long one run and the whole grid took, repo layout,
the exact command to reproduce, the seeds, how dropout is simulated, how bytes are counted
(model size x number of messages, float32), and `results/config.json` (saved automatically).

## Known limits (state them in the report)
- Dropout is simulated on the server by discarding updates, not by real crashes or network failures.
- Everything runs on one machine (Flower simulation), so wall-clock time is not real network time.
- The UCI data are hand-crafted website features (not raw URLs) and small (about 2,200 rows per client).
- Rounds-to-target is censored when a run never reaches the target; the analysis caps it at `num_rounds + 1`.
- Not included: Docker/multi-container deployment, database logging, any new fault-tolerance mechanism.
