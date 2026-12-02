import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BA_TO_INTERCONNECT          # same BA -> interconnection map as the pipeline

RESULTS_DIR = Path("")
OUTPUT_DIR = Path("")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AGGREGATE_CODES = {"EASTERN", "WESTERN", "ERCOT", "NATIONAL"}
EXCLUDED = {"AEC", "NSB", "PSEI"}               # removed for <95% test coverage (Section 2.1)
WARMUP_HOURS = 191                               # first 191 test hours excluded (Section 2.4)
REGIMES = ["pre_shock", "acute_covid", "recovery", "stable"]
REGIME_LABEL = {"all": "All", "pre_shock": "Pre-shock", "acute_covid": "Acute COVID",
                "recovery": "Recovery", "stable": "Stable"}
HEATMAP_REGIMES = ["pre_shock", "acute_covid", "recovery", "stable"]
SENSITIVITY_DROP = "SEC"                         # reporting spikes; decomposition also shown without it

#load BA errors
ic_of = {ba: str(ic).upper() for ba, ic in BA_TO_INTERCONNECT.items()}
err, y, regime = {}, {}, None
for f in sorted(RESULTS_DIR.glob("*.parquet")):
    ba = f.stem
    if ba in AGGREGATE_CODES or ba in EXCLUDED or ba not in ic_of:
        continue
    d = pd.read_parquet(f, columns=["datetime_utc", "subperiod", "y_true", "y_pred"])
    d["datetime_utc"] = pd.to_datetime(d["datetime_utc"], utc=True)
    d = d.set_index("datetime_utc").sort_index()
    err[ba] = d["y_true"] - d["y_pred"]
    y[ba] = d["y_true"]
    regime = d["subperiod"] if regime is None else regime.combine_first(d["subperiod"])

E = pd.DataFrame(err)
Y = pd.DataFrame(y)
print(f"{E.shape[1]} BAs loaded")

# common evaluation hours: every BA has an error, after the warm-up hours
E = E.dropna()
E = E.loc[E.index >= E.index.min() + pd.Timedelta(hours=WARMUP_HOURS)]
Y = Y.loc[E.index]
regime = regime.loc[E.index]
print(f"{len(E)} common evaluation hours (paper: 22,492)")
print(regime.value_counts().reindex(REGIMES))

# BA order: interconnection, then mean demand (largest first) -> readable heatmap blocks
IC_ORDER = ["EASTERN", "WESTERN", "ERCOT"]
order = sorted(E.columns, key=lambda b: (IC_ORDER.index(ic_of[b]), -Y[b].mean()))
E, Y = E[order], Y[order]

members = {
    "Eastern": [b for b in order if ic_of[b] == "EASTERN"],
    "Western": [b for b in order if ic_of[b] == "WESTERN"],
    "National": order,
}

# decomposition
def decompose(Eg, Yg):
    """Eg: hours x BAs errors. Returns dict of decomposition terms (population moments)."""
    X = Eg.to_numpy(dtype=float)
    agg = X.sum(axis=1)
    mse = np.mean(agg ** 2)
    var_i = X.var(axis=0)                       # ddof = 0
    var_sum = var_i.sum()
    cov_term = agg.var() - var_sum              # = 2 * sum_{i<j} Cov(e_i, e_j)
    bias2 = agg.mean() ** 2
    C = np.corrcoef(X, rowvar=False)
    off = C[np.triu_indices_from(C, k=1)]
    rmse_i = np.sqrt(np.mean(X ** 2, axis=0))
    return {
        "n_BA": X.shape[1],
        "MSE": mse,
        "sum_var": var_sum,
        "two_sum_cov": cov_term,
        "bias2": bias2,
        "mean_err_pct": 100 * agg.mean() / Yg.sum(axis=1).mean(),   # <0 = over-forecast
        "check_rel_err": abs(var_sum + cov_term + bias2 - mse) / mse,
        "var_share_pct": 100 * var_sum / mse,
        "cov_share_pct": 100 * cov_term / mse,
        "bias_share_pct": 100 * bias2 / mse,
        "mean_pair_corr": np.nanmean(off),
        "div_ratio": mse / rmse_i.sum() ** 2,   # 1 = no cancellation; small = strong cancellation
        "RMSE_pct": 100 * np.sqrt(mse) / Yg.sum(axis=1).mean(),
    }

rows = []
for drop in [None, SENSITIVITY_DROP]:
    for g, bas in members.items():
        bas_g = [b for b in bas if b != drop]
        if drop and drop not in bas:
            continue
        for r in ["all"] + REGIMES:
            mask = np.ones(len(E), bool) if r == "all" else (regime == r).to_numpy()
            res = decompose(E.loc[mask, bas_g], Y.loc[mask, bas_g])
            res.update(aggregate=g, regime=r, excluding=drop or "")
            rows.append(res)

tab = pd.DataFrame(rows)
cols = ["excluding", "aggregate", "regime", "n_BA", "RMSE_pct", "var_share_pct", "cov_share_pct",
        "bias_share_pct", "mean_err_pct", "mean_pair_corr", "div_ratio", "MSE", "sum_var", "two_sum_cov", "bias2",
        "check_rel_err"]
tab = tab[cols]
tab.to_csv(OUTPUT_DIR / "bu_mse_decomposition.csv", index=False)
assert tab["check_rel_err"].max() < 1e-8, "decomposition does not add up -- check inputs"
print("\nDecomposition (shares of aggregate MSE, %):")
print(tab[tab["excluding"] == ""][["aggregate", "regime", "var_share_pct", "cov_share_pct",
                                "bias_share_pct", "mean_pair_corr", "div_ratio"]].round(3).to_string(index=False))

# Check 1: sign of the aggregate bias (mean error as % of mean demand; negative = over-forecast)
print("\nMean aggregate error (% of mean demand; negative = over-forecast):")
print(tab[tab["excluding"] == ""].pivot(index="aggregate", columns="regime",
      values="mean_err_pct")[["all"] + REGIMES].round(3).to_string())

# Check 2: SEC sensitivity -- shares with and without SEC side by side
sens = tab[tab["aggregate"].isin(["Eastern", "National"])].pivot_table(
    index=["aggregate", "regime"], columns="excluding",
    values=["var_share_pct", "cov_share_pct", "bias_share_pct"]).round(1)
sens.columns = [f"{m}{'_noSEC' if ex else ''}" for m, ex in sens.columns]
print("\nSEC sensitivity (shares of MSE, %; _noSEC = SEC excluded):")
print(sens.to_string())

# National covariance split: within-interconnection vs cross-interconnection pairs
split = []
for r in ["all"] + REGIMES:
    mask = np.ones(len(E), bool) if r == "all" else (regime == r).to_numpy()
    S = np.cov(E.loc[mask].to_numpy(float), rowvar=False, ddof=0)
    ics = np.array([ic_of[b] for b in order])
    same = ics[:, None] == ics[None, :]
    offdiag = ~np.eye(len(order), dtype=bool)
    mse = np.mean(E.loc[mask].sum(axis=1).to_numpy() ** 2)
    split.append({"regime": r,
                  "within_ic_cov_share_pct": 100 * S[same & offdiag].sum() / mse,
                  "cross_ic_cov_share_pct": 100 * S[~same].sum() / mse})
pd.DataFrame(split).to_csv(OUTPUT_DIR / "national_cov_within_vs_cross.csv", index=False)
print("\nNational covariance share, within vs. across interconnections (%):")
print(pd.DataFrame(split).round(2).to_string(index=False))

# correlation matrices + heatmap
corr = {}
for r in HEATMAP_REGIMES:
    corr[r] = E.loc[(regime == r).to_numpy()].corr()
    corr[r].to_csv(OUTPUT_DIR / f"error_corr_{r}.csv")

n_pan = len(HEATMAP_REGIMES)
fig, axes = plt.subplots(1, n_pan, figsize=(6.5, 2.2 if n_pan == 4 else 3.4), squeeze=False)
bounds = np.cumsum([sum(ic_of[b] == ic for b in order) for ic in IC_ORDER])[:-1] - 0.5
mid = [np.mean([i for i, b in enumerate(order) if ic_of[b] == ic]) for ic in IC_ORDER]
for ax, r in zip(axes[0], HEATMAP_REGIMES):
    im = ax.imshow(corr[r].to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    for b in bounds:
        ax.axhline(b, color="black", lw=0.6); ax.axvline(b, color="black", lw=0.6)
    ax.set_title(REGIME_LABEL[r], fontsize=8)
    ax.set_xticks(mid, ["E", "W", "T"], fontsize=7)
    ax.set_yticks(mid, ["E", "W", "T"], fontsize=7)
    ax.tick_params(length=0)
cb = fig.colorbar(im, ax=axes[0].tolist(), orientation="horizontal", fraction=0.06, pad=0.12, aspect=50)
cb.set_label("Pairwise correlation of BA forecast errors", fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.savefig(OUTPUT_DIR / "error_corr_heatmap.pdf", bbox_inches="tight")
fig.savefig(OUTPUT_DIR / "error_corr_heatmap.png", dpi=300, bbox_inches="tight")
print(f"\nSaved outputs to {OUTPUT_DIR}")
