"""Tables, statistical tests and figures.
  python src/analysis.py --out results                     # main grid (also results_dedup)
  python src/analysis.py --sweep results_sweep_gamma       # gamma sweep
  python src/analysis.py --sweep results_sweep_k           # number-of-clients sweep

Statistics (see the notes printed at run time and in the report's limitations):
  * Primary analysis: two-way ANOVA (dropout x distribution) per failure model.
    Limitation: the same seed (same initial weights, same client split) is used in every cell, so
    observations are paired across cells and the independence assumption of ANOVA is violated;
    variances differ between cells and "rounds" is censored. p-values are therefore approximate.
  * Robustness check: rank-based / paired tests that respect the pairing by seed:
    Friedman test (blocks = seed, or distribution x seed when pooled) and pairwise Wilcoxon
    signed-rank tests with Holm correction, plus Levene/Shapiro diagnostics for the ANOVA.
"""
import argparse
import glob
import json
import sys
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import friedmanchisquare, levene, shapiro, wilcoxon
from statsmodels.formula.api import ols

KEYS = ["dist", "dropout", "failure", "method"]
DVS = ["test_f1", "instability", "rounds", "rounds_t90"]   # rounds = to val F1 >= 0.92, rounds_t90 = to >= 0.90
# numbers quoted in report/main.tex for the main grid (checked at run time, see check_report_claims)
REPORT_CLAIMS = {("independent", "test_f1", "C(dropout)"): 0.206, ("bursty", "test_f1", "C(dropout)"): 0.048,
                 ("independent", "test_f1", "C(dropout):C(dist)"): 0.253, ("bursty", "test_f1", "C(dropout):C(dist)"): 0.034}


def load(out):
    cfg = json.load(open(os.path.join(out, "config.json")))
    rows, curves = [], []
    for p in sorted(glob.glob(os.path.join(out, "runs", "*.json"))):
        dist, rate, fail, method, seed = os.path.basename(p)[:-5].split("__")
        d = json.load(open(p))
        c = pd.DataFrame(d["curve"])
        hit = c[c.val_f1 >= cfg["target_f1"]]
        hit90 = c[c.val_f1 >= cfg.get("target_f1_loose", 0.90)]
        r = {"dist": dist, "dropout": float(rate), "failure": fail, "method": method, "seed": int(seed),
             **{k: c.iloc[-1][k] for k in c.columns if k.startswith(("test_", "val_"))},
             "reached": len(hit) > 0, "reached_t90": len(hit90) > 0,
             "rounds": int(hit["round"].iloc[0]) if len(hit) else cfg["num_rounds"] + 1,
             "rounds_t90": int(hit90["round"].iloc[0]) if len(hit90) else cfg["num_rounds"] + 1,
             # mean absolute change of validation F1 between rounds 11..end (smaller = more stable)
             "instability": c.val_f1.iloc[10:].diff().abs().mean(), "seconds": d["train_seconds"]}
        if method != "central":
            r["mb_total"] = (c.bytes_up.sum() + c.bytes_down.sum()) / 1e6
            upto = c[c["round"] <= r["rounds"]]
            r["mb_to_target"] = (upto.bytes_up.sum() + upto.bytes_down.sum()) / 1e6 if len(hit) else np.nan
            upto = c[c["round"] <= r["rounds_t90"]]
            r["mb_to_target_t90"] = (upto.bytes_up.sum() + upto.bytes_down.sum()) / 1e6 if len(hit90) else np.nan
        rows.append(r)
        curves.append(c.assign(dist=dist, dropout=float(rate), failure=fail, method=method, seed=int(seed)))
    return cfg, pd.DataFrame(rows), pd.concat(curves)


def holm(p):
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def paired(a, b):
    d = (a - b).dropna()
    return d.mean(), (wilcoxon(d).pvalue if (d != 0).any() else 1.0)


def friedman(wide):
    """Friedman test on a blocks x treatments table. Returns (chi2, p, Kendall's W, n_blocks)."""
    wide = wide.dropna()
    n, k = wide.shape
    if n < 2 or k < 3 or (wide.nunique(axis=1) == 1).all():
        return np.nan, 1.0, np.nan, n
    chi2, p = friedmanchisquare(*[wide.iloc[:, j] for j in range(k)])
    return chi2, p, chi2 / (n * (k - 1)), n


def rank_checks(df, cfg, out):
    """Rank-based / paired robustness checks for RQ2 and RQ3 (FedAvg only), because the ANOVA assumes
    independent observations but every cell reuses seeds 0..9 (same initialisation and client split).
      Friedman over dropout levels, blocks = seed (per distribution) or distribution x seed (pooled);
      Friedman over distributions, blocks = seed (per dropout level) or dropout x seed (pooled);
      pairwise Wilcoxon signed-rank between dropout levels, Holm-corrected within each dv and failure model."""
    fed = df[df.method == "fedavg"]
    fr, wx = [], []
    for fail in cfg["failure_models"]:
        sub = fed[fed.failure.isin(["none", fail])]
        if sub.dropout.nunique() < 3:
            continue
        for dv in DVS:
            # dropout effect
            for d in cfg["distributions"] + ["ALL"]:
                s = sub if d == "ALL" else sub[sub.dist == d]
                wide = s.pivot_table(index=["dist", "seed"], columns="dropout", values=dv)
                chi2, p, w, n = friedman(wide)
                fr.append({"failure": fail, "dv": dv, "factor": "dropout", "within": d, "chi2": chi2,
                           "p": p, "kendall_W": w, "n_blocks": n})
                levels = sorted(wide.columns)
                for i, a in enumerate(levels):
                    for b in levels[i + 1:]:
                        diff, pp = paired(wide[b], wide[a])
                        wx.append({"failure": fail, "dv": dv, "within": d, "pair": f"{b} - {a}",
                                   "mean_diff": diff, "p": pp})
            # distribution effect
            for r in sorted(sub.dropout.unique()) + ["ALL"]:
                s = sub if r == "ALL" else sub[sub.dropout == r]
                wide = s.pivot_table(index=["dropout", "seed"], columns="dist", values=dv)
                chi2, p, w, n = friedman(wide)
                fr.append({"failure": fail, "dv": dv, "factor": "dist", "within": f"dropout={r}",
                           "chi2": chi2, "p": p, "kendall_W": w, "n_blocks": n})
    fr, wx = pd.DataFrame(fr), pd.DataFrame(wx)
    if len(wx):
        wx["p_holm"] = np.nan
        for _, idx in wx.groupby(["failure", "dv"]).groups.items():
            wx.loc[idx, "p_holm"] = holm(wx.loc[idx, "p"].values)
    if len(fr):
        fr.to_csv(os.path.join(out, "friedman_dropout_dist.csv"), index=False)
        wx.to_csv(os.path.join(out, "wilcoxon_dropout_pairs.csv"), index=False)
        print("\nRANK-BASED CHECK (Friedman, blocks = seed; 'ALL' pools distributions/dropout levels)")
        print(fr[fr.factor == "dropout"].round(4).to_string(index=False))
    return fr, wx


def anova_assumptions(sub, dv):
    """Levene (equal variances across cells) and Shapiro (normal residuals) for one ANOVA."""
    m = ols(f"{dv} ~ C(dropout) * C(dist)", data=sub).fit()
    groups = [g[dv].to_numpy() for _, g in sub.groupby(["dropout", "dist"]) if len(g) > 1]
    lev = levene(*groups).pvalue if len(groups) > 1 else np.nan
    sh = shapiro(m.resid).pvalue if len(m.resid) >= 3 else np.nan
    return lev, sh


def check_report_claims(anova_p):
    """Compare the ANOVA p-values quoted in report/main.tex with the recomputed ones."""
    print("\nCHECK of the p-values written in report/main.tex (RQ2, test F1; tolerance 0.0005 after rounding to 3 digits)")
    rows = []
    for (fail, dv, term), claim in REPORT_CLAIMS.items():
        got = anova_p.get((fail, dv, term))
        ok = got is not None and abs(round(got, 3) - claim) < 5e-4
        rows.append({"failure": fail, "dv": dv, "term": term, "report": claim, "recomputed": got,
                     "status": "MATCH" if ok else "MISMATCH"})
        print(f"  {fail:11s} {term:20s} report={claim:.3f}  recomputed={got if got is None else round(got, 4)}  {rows[-1]['status']}")
    if any(r["status"] == "MISMATCH" for r in rows):
        print("  -> MISMATCH after a re-run on another machine is expected when p is near 0.05 (float32 differences\n"
              "     move p in the 3rd digit). Do not keep the old numbers: write the recomputed ones in main.tex.")
    return pd.DataFrame(rows)


NAMES = {"iid": "IID", "noniid": "Non-IID (alpha=0.5)", "noniid_severe": "Non-IID (alpha=0.1)"}


def analyse_sweep(root, main_dir):
    """Summarise a sweep folder (one sub-folder per setting). Paired tests are over seeds."""
    parts = []
    for sub in sorted(os.listdir(root)):
        if os.path.exists(os.path.join(root, sub, "config.json")):
            cfg, df, _ = load(os.path.join(root, sub))
            df["setting"], df["gamma"], df["K"] = sub, cfg["gamma"], cfg["num_clients"]
            df["sweep"] = cfg.get("sweep")
            parts.append(df)
    if not parts:
        sys.exit(f"no sub-folders with results in {root}")
    df = pd.concat(parts, ignore_index=True)
    kind = df.sweep.iloc[0]
    if kind not in ("gamma", "k"):
        sys.exit(f"{root}: config.json has no 'sweep' entry; was it made with run_experiments.py --sweep ?")
    cols = ["test_f1", "test_recall", "test_fpr", "rounds", "rounds_t90", "instability"]

    if kind == "gamma":
        fedavg = df[df.method == "fedavg"]
        stale = df[df.method == "stale"]
        d = stale.dist.iloc[0]
        rate = stale.dropout.iloc[0]
        xs = sorted(stale.gamma.unique())
        label = lambda g: f"stale gamma={g}"
        series = {g: stale[stale.gamma == g] for g in xs}
        # consistency: gamma=0.5 must reproduce the main-grid stale runs exactly
        mp = os.path.join(main_dir, "per_run.csv")
        if os.path.exists(mp) and 0.5 in series:
            m = pd.read_csv(mp)
            m = m[(m.dist == d) & (m.dropout == rate) & (m.method == "stale")]
            j = series[0.5].merge(m, on=["failure", "seed"], suffixes=("", "_main"))
            print(f"consistency gamma=0.5 vs {main_dir}: max |test_f1 diff| = "
                  f"{(j.test_f1 - j.test_f1_main).abs().max():.2e} over {len(j)} runs")
    else:
        fedavg = df[df.method == "fedavg"]
        stale = df[df.method == "stale"]
        d, rate = stale.dist.iloc[0], stale.dropout.iloc[0]
        xs = sorted(df.K.unique())
        mp = os.path.join(main_dir, "per_run.csv")
        if os.path.exists(mp):  # K=5 reference from the main grid
            m = pd.read_csv(mp)
            m = m[(m.dist == d) & (m.dropout == rate) & m.failure.isin(["independent", "bursty"])].copy()
            m["setting"], m["K"], m["gamma"] = "K5", 5, 0.5
            df = pd.concat([m, df], ignore_index=True)
            xs = [5] + xs

    rows, tests = [], []
    for fail in sorted(df.failure.unique()):
        if kind == "gamma":
            sets = [("fedavg", fedavg[fedavg.failure == fail])] + \
                   [(f"stale g={g}", series[g][series[g].failure == fail]) for g in xs]
            fed_ref = fedavg[fedavg.failure == fail].set_index("seed")
        else:
            sets = [(f"{m} K={k}", df[(df.failure == fail) & (df.method == m) & (df.K == k)])
                    for k in xs for m in ("fedavg", "stale")]
        for name, g in sets:
            if g.empty:
                continue
            r = {"failure": fail, "setting": name, "n": len(g)}
            for c in cols:
                r[f"{c}_mean"], r[f"{c}_std"] = g[c].mean(), g[c].std()
            r["n_reached_t92"], r["n_reached_t90"] = int(g.reached.sum()), int(g.reached_t90.sum())
            rows.append(r)
        if kind == "gamma":
            for g in xs:   # paired against FedAvg
                a = series[g][series[g].failure == fail].set_index("seed")
                t = {"failure": fail, "setting": f"stale g={g} - fedavg"}
                for dv in ["test_f1", "instability", "rounds", "rounds_t90"]:
                    t[f"diff_{dv}"], t[f"p_{dv}"] = paired(a[dv], fed_ref[dv])
                tests.append(t)
            wide = pd.DataFrame({g: series[g][series[g].failure == fail].set_index("seed").test_f1 for g in xs})
            chi2, p, w, n = friedman(wide)
            tests.append({"failure": fail, "setting": f"Friedman over gamma (test_f1), n={n}", "diff_test_f1": chi2,
                          "p_test_f1": p})
            wide = pd.DataFrame({g: series[g][series[g].failure == fail].set_index("seed").instability for g in xs})
            chi2, p, w, n = friedman(wide)
            tests.append({"failure": fail, "setting": f"Friedman over gamma (instability), n={n}",
                          "diff_instability": chi2, "p_instability": p})
        else:
            for k in xs:   # stale vs fedavg at each K
                a = df[(df.failure == fail) & (df.method == "stale") & (df.K == k)].set_index("seed")
                b = df[(df.failure == fail) & (df.method == "fedavg") & (df.K == k)].set_index("seed")
                if a.empty or b.empty:
                    continue
                t = {"failure": fail, "setting": f"K={k}: stale - fedavg"}
                for dv in ["test_f1", "instability", "rounds", "rounds_t90"]:
                    t[f"diff_{dv}"], t[f"p_{dv}"] = paired(a[dv], b[dv])
                tests.append(t)
    summ, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    for dv in ["test_f1", "instability", "rounds", "rounds_t90"]:
        if f"p_{dv}" in tests:
            mask = tests.setting.str.contains(" - ") & tests[f"p_{dv}"].notna()
            tests.loc[mask, f"pholm_{dv}"] = holm(tests.loc[mask, f"p_{dv}"].values)
    summ.round(5).to_csv(os.path.join(root, "sweep_summary.csv"), index=False)
    tests.round(5).to_csv(os.path.join(root, "sweep_tests.csv"), index=False)
    print(f"\nSWEEP {kind}: {NAMES.get(d, d)}, dropout {rate}")
    print(summ[["failure", "setting", "test_f1_mean", "test_f1_std", "instability_mean", "rounds_mean", "rounds_t90_mean",
                "n_reached_t92", "n_reached_t90"]].round(4).to_string(index=False))
    print("\nPaired tests (Wilcoxon over seeds; Holm within each metric; Friedman rows hold the chi2 statistic)")
    print(tests.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    for fail, ls in zip(sorted(df.failure.unique()), ["-", "--"]):
        s = summ[summ.failure == fail]
        for ax, c, t in zip(axes, ["test_f1", "instability", "rounds_t90"], ["Test F1", "Instability", "Rounds to val F1 0.90"]):
            if kind == "gamma":
                q = s[s.setting.str.startswith("stale")]
                ax.errorbar(xs, q[f"{c}_mean"], q[f"{c}_std"], ls=ls, marker="o", ms=3, lw=1, capsize=2, label=f"stale, {fail}")
                ax.axhline(s[s.setting == "fedavg"][f"{c}_mean"].iloc[0], ls=ls, c="gray", lw=.8, label=f"FedAvg, {fail}")
                ax.set_xlabel("gamma", fontsize=8)
            else:
                for m, mk in (("fedavg", "s"), ("stale", "o")):
                    q = s[s.setting.str.startswith(m)]
                    ax.errorbar(xs, q[f"{c}_mean"], q[f"{c}_std"], ls=ls, marker=mk, ms=3, lw=1, capsize=2, label=f"{m}, {fail}")
                ax.set_xlabel("Number of clients K", fontsize=8); ax.set_xticks(xs)
            ax.set_title(t, fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=.3)
    axes[0].legend(fontsize=5)
    fig.tight_layout(); fig.savefig(os.path.join(root, f"fig_sweep_{kind}.pdf")); fig.savefig(os.path.join(root, f"fig_sweep_{kind}.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--sweep", help="analyse a sweep folder (results_sweep_gamma or results_sweep_k)")
    ap.add_argument("--main", default="results", help="main results folder, used as reference by --sweep")
    args = ap.parse_args()
    if args.sweep:
        return analyse_sweep(args.sweep, args.main)
    out = args.out
    cfg, df, curves = load(out)
    df.to_csv(os.path.join(out, "per_run.csv"), index=False)
    cols = ["test_f1", "test_precision", "test_recall", "test_accuracy", "test_fpr",
            "rounds", "rounds_t90", "instability", "mb_total", "mb_to_target", "mb_to_target_t90"]
    g = df.groupby(KEYS)
    s = g[cols].agg(["mean", "std"]); s.columns = ["_".join(c) for c in s.columns]
    s["n_reached"] = g.reached.sum(); s["n_reached_t90"] = g.reached_t90.sum(); s["n"] = g.size()
    s.round(5).to_csv(os.path.join(out, "summary.csv"))
    print(s[["test_f1_mean", "test_f1_std", "rounds_mean", "rounds_t90_mean", "instability_mean",
             "n_reached", "n_reached_t90"]].round(4).to_string())

    pick = lambda d, r, f, m: df[(df.dist == d) & (df.dropout == r) & (df.failure == f) & (df.method == m)].set_index("seed")
    # RQ1
    c = pick("centralized", 0.0, "none", "central")
    rq1 = []
    for d in cfg["distributions"]:
        diff, p = paired(c.test_f1, pick(d, 0.0, "none", "fedavg").test_f1)
        rq1.append({"comparison": f"centralized - fedavg({d}, 0%)", "mean_diff_f1": diff, "p": p})
    rq1 = pd.DataFrame(rq1); rq1["p_holm"] = holm(rq1.p.values)
    rq1.to_csv(os.path.join(out, "rq1_wilcoxon.csv"), index=False); print("\nRQ1\n", rq1.to_string())

    # RQ2 / RQ3: ANOVA on standard FedAvg, separately per failure model (0% runs are the shared baseline).
    # PRIMARY analysis. Limitation: seeds are shared across cells (paired), so independence is violated;
    # see the rank-based checks below.
    print("\nNOTE: ANOVA is the primary analysis but the same seeds are used in every cell (observations are "
          "paired, not independent), variances differ and 'rounds' is censored: treat p-values as approximate "
          "and read them together with the Friedman/Wilcoxon checks.")
    fed = df[df.method == "fedavg"]
    anova_p, assum = {}, []
    for fail in cfg["failure_models"]:
        sub = fed[fed.failure.isin(["none", fail])]
        if sub.dropout.nunique() < 2:
            continue
        for dv in DVS:
            t = sm.stats.anova_lm(ols(f"{dv} ~ C(dropout) * C(dist)", data=sub).fit(), typ=2)
            t["partial_eta_sq"] = t.sum_sq / (t.sum_sq + t.sum_sq["Residual"])
            t.to_csv(os.path.join(out, f"anova_{fail}_{dv}.csv"))
            for term in t.index[:-1]:
                anova_p[(fail, dv, term)] = float(t.loc[term, "PR(>F)"])
            lev, sh = anova_assumptions(sub, dv)
            assum.append({"failure": fail, "dv": dv, "levene_p_equal_variance": lev, "shapiro_p_residual_normal": sh})
            print(f"\nANOVA {fail} {dv}   (Levene p={lev:.4f}, Shapiro p={sh:.4f})\n", t.round(5).to_string())
    pd.DataFrame(assum).to_csv(os.path.join(out, "anova_assumptions.csv"), index=False)
    if not out.rstrip("/\\").endswith("dedup"):
        check_report_claims(anova_p).to_csv(os.path.join(out, "anova_report_check.csv"), index=False)
    rank_checks(df, cfg, out)

    # RQ4: paired stale-reuse vs FedAvg
    rq4 = []
    for d in cfg["distributions"]:
        for r in cfg["dropout_rates"]:
            for f in cfg["failure_models"]:
                a, b = pick(d, r, f, "stale"), pick(d, r, f, "fedavg")
                if r == 0 or a.empty or b.empty:
                    continue
                row = {"dist": d, "dropout": r, "failure": f}
                for dv in ["test_f1", "instability", "rounds", "rounds_t90"]:
                    row[f"diff_{dv}"], row[f"p_{dv}"] = paired(a[dv], b[dv])
                rq4.append(row)
    if rq4:
        rq4 = pd.DataFrame(rq4)
        for dv in ["test_f1", "instability", "rounds", "rounds_t90"]:
            rq4[f"pholm_{dv}"] = holm(rq4[f"p_{dv}"].values)
        rq4.to_csv(os.path.join(out, "rq4_stale_vs_fedavg.csv"), index=False)
        print("\nRQ4\n", rq4.round(4).to_string())

    # figures: convergence under 40% dropout, and final F1
    names = NAMES
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.2), sharex=True, sharey=True)
    for row, fail in enumerate(cfg["failure_models"]):
        for col, d in enumerate(cfg["distributions"]):
            ax = axes[row, col]
            for (r, f, m, lab, ls) in [(0.0, "none", "fedavg", "no dropout", "-"),
                                       (0.4, fail, "fedavg", "FedAvg 40%", "--"),
                                       (0.4, fail, "stale", "Stale reuse 40%", ":")]:
                q = curves[(curves.dist == d) & (curves.dropout == r) & (curves.failure == f) & (curves.method == m)]
                if len(q):
                    ax.plot(q.groupby("round").val_f1.mean(), ls=ls, lw=1.2, label=lab)
            ax.set_title(f"{names[d]}, {fail}", fontsize=8); ax.tick_params(labelsize=7)
            ax.set_ylim(0.50, 0.97); ax.grid(alpha=.3)
    for ax in axes[1]:
        ax.set_xlabel("Communication round", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation F1", fontsize=8)
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_convergence.pdf")); fig.savefig(os.path.join(out, "fig_convergence.png"), dpi=150)



if __name__ == "__main__":
    main()
