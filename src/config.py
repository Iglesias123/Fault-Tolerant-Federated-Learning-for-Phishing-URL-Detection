"""All experiment decisions in ONE place. Change values here, not inside the code.

Lines marked DECIDE are choices your group must make and justify in the report.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- federated setup (from the proposal) ---
    num_clients: int = 5                   # simulated clients
    dropout_rates: tuple = (0.0, 0.2, 0.4)  # fraction of clients whose update is lost each round
    distributions: tuple = ("iid", "noniid")
    seeds: tuple = tuple(range(10))        # 10 seeds -> 2 x 3 x 10 = 60 federated runs

    # --- training hyper-parameters ---
    num_rounds: int = 30                   # DECIDE: max communication rounds per run
    local_epochs: int = 1                  # DECIDE: local epochs per round
    batch_size: int = 32                   # DECIDE
    lr: float = 0.05                       # DECIDE: SGD learning rate
    hidden: tuple = (32, 16)               # DECIDE: MLP hidden layers

    # --- evaluation ---
    target_f1: float = 0.90                # DECIDE: set from the centralized baseline, BEFORE comparing conditions
    alpha: float = 0.5                     # DECIDE: Dirichlet alpha for non-IID (smaller = more skewed)
    split_seed: int = 42                   # fixed train/val/test split shared by every experiment
    min_client_size: int = 50              # non-IID partitions must give every client at least this many rows
