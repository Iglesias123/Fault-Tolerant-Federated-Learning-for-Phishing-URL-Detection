"""Summaries, statistical tests, and figures from the files written by run_experiments.py.

  python src/analysis.py --out results
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon


def load(out):
    cfg = json.load(open(os.path.join(out, "config.json")))
    rows, curves = [], []
    for p in sorted(glob.glob(os.path.join(out, "runs", "*.json"))):
        name = os.path.basename(p)[:-5]
        d = json.load(open(p))
        c = pd.DataFrame(d["curve"])
        seed = int(name.split("_s")[-1])
        if name.startswith("centralized"):
            last = c.iloc[-1]
            rows.append({"dist": "centralized", "dropout": np.nan, "seed": seed,
                         **{k: last[k] for k in c.columns if k.startswith("test_")},
                         "train_seconds": d["train_seconds"]})
            continue
        dist, rate = name.split("_")[0], float(name.split("_")[1][1:])
        reached = c[c["val_f1"] >= cfg["target_f1"]]
        r2t = int(reached["round"].iloc[0]) if len(reached) else np.nan
        last = c.iloc[-1]
        rows.append({"dist": dist, "dropout": rate, "seed": seed,
                     **{k: last[k] for k in c.columns if k.startswith("test_")},
                     "rounds_to_target": r2t, "reached": bool(len(reached)),
                     "rounds_capped": r2t if len(reached) else cfg["num_rounds"] + 1,
                     "mb_up": c["bytes_up"].sum() / 1e6, "mb_down": c["bytes_down"].sum() / 1e6,
                     "train_seconds": d["train_seconds"]})
        c["dist"], c["dropout"], c["seed"] = dist, rate, seed
        curves.append(c)
    return cfg, pd.DataFrame(rows), pd.concat(curves) if curves else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args()
    cfg, df, curves = load(a.out)
    fed = df[df.dist != "centralized"]
    fed.to_csv(os.path.join(a.out, "per_run.csv"), index=False)

    # 1) summary table: mean +- std over seeds
    cols = ["test_f1", "test_precision", "test_recall", "test_accuracy", "test_fpr",
            "rounds_to_target", "mb_up", "mb_down", "train_seconds"]
    g = fed.groupby(["dist", "dropout"])
    summ = pd.concat({"mean": g[cols].mean(), "std": g[cols].std(), "n_reached": g["reached"].sum()}, axis=1)
    summ.to_csv(os.path.join(a.out, "summary.csv"))
    print("\n=== Summary (mean/std over seeds) ===\n", summ.round(4).to_string())

    # 2) RQ1: Wilcoxon, centralized vs FedAvg (IID, 0% dropout), paired by seed, on TEST F1
    cen = df[df.dist == "centralized"].set_index("seed")["test_f1"]
    base = fed[(fed.dist == "iid") & (fed.dropout == 0.0)].set_index("seed")["test_f1"]
    common = cen.index.intersection(base.index)
    print("\n=== RQ1: Wilcoxon signed-rank (centralized vs FedAvg IID 0% dropout, test F1) ===")
    d = (cen[common] - base[common]).values
    if len(common) >= 5 and np.any(d != 0):
        print(f"n={len(common)}  mean diff={d.mean():.4f}  p={wilcoxon(cen[common], base[common]).pvalue:.4f}")
    else:
        print(f"n={len(common)}: not enough pairs / identical results for Wilcoxon (need >= 5 seeds)")

    # 3) RQ2, RQ3: two-way ANOVA (dropout x distribution)
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols
        for dv, label in [("test_f1", "RQ2 test F1"), ("rounds_capped", "RQ3 rounds to target (capped)")]:
            m = ols(f"{dv} ~ C(dropout) * C(dist)", data=fed).fit()
            t = sm.stats.anova_lm(m, typ=2)
            t["eta_sq"] = t["sum_sq"] / t["sum_sq"].sum()
            print(f"\n=== {label}: two-way ANOVA ===\n", t.round(4).to_string())
            t.to_csv(os.path.join(a.out, f"anova_{dv}.csv"))
    except ImportError:
        print("install statsmodels for ANOVA")
    print("\nNOTE: check ANOVA assumptions (residual normality, equal variance) and report runs that never "
          "reached the target F1 (column n_reached). Rounds are censored at num_rounds + 1.")

    # 4) figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, dist in zip(axes, ["iid", "noniid"]):
        for rate, grp in curves[curves.dist == dist].groupby("dropout"):
            s = grp.groupby("round")["val_f1"].agg(["mean", "std"]).fillna(0)
            ax.plot(s.index, s["mean"], label=f"dropout {int(rate*100)}%")
            ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.15)
        ax.axhline(cfg["target_f1"], ls="--", c="gray", lw=1); ax.set_title(dist.upper())
        ax.set_xlabel("communication round"); ax.legend()
    axes[0].set_ylabel("validation F1 (mean +- std)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "convergence.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(5, 4))
    pv = fed.groupby(["dropout", "dist"])["rounds_capped"].mean().unstack()
    pv.plot.bar(ax=ax); ax.set_ylabel("rounds to target F1 (capped)"); ax.set_xlabel("dropout rate")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "rounds_to_target.png"), dpi=150)
    print(f"\nSaved per_run.csv, summary.csv, anova_*.csv, convergence.png, rounds_to_target.png in {a.out}/")


if __name__ == "__main__":
    main()
