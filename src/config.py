"""All experiment settings. Every value here is a design choice your group must be able to justify."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    num_clients: int = 5
    dropout_rates: tuple = (0.0, 0.2, 0.4)
    distributions: tuple = ("iid", "noniid", "noniid_severe")
    failure_models: tuple = ("independent", "bursty")
    methods: tuple = ("fedavg", "stale")
    seeds: tuple = tuple(range(10))

    num_rounds: int = 30
    local_epochs: int = 1
    batch_size: int = 32
    lr: float = 0.05
    hidden: tuple = (32, 16)

    alpha: float = 0.5           # Dirichlet alpha for "noniid"
    alpha_severe: float = 0.1    # Dirichlet alpha for "noniid_severe"
    min_client_size: int = 50
    burst_length: float = 5.0    # mean outage length (rounds) in the bursty failure model
    gamma: float = 0.5           # staleness decay of a cached update (stale method)
    target_f1: float = 0.92      # about 97% of the centralized validation F1 (strict; close to the plateau)
    target_f1_loose: float = 0.90  # second, looser target reported next to target_f1
    split_seed: int = 42

    # Extra experiments (run_experiments.py --sweep gamma|k). Everything else stays as above.
    gamma_sweep: tuple = (0.25, 0.5, 0.75, 1.0)   # stale reuse, alpha=0.1, 40% dropout
    gamma_sweep_dist: str = "noniid_severe"
    gamma_sweep_rate: float = 0.4
    k_sweep: tuple = (10, 20)                     # number of clients (main grid uses K=5)
    k_sweep_dist: str = "noniid"                  # alpha=0.5
    k_sweep_rate: float = 0.4
