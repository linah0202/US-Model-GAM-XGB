import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BA_TO_INTERCONNECT

RESULTS_DIR = Path("")
OUTPUT_DIR = Path("")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AGGREGATE_CODES = {"EASTERN", "WESTERN", "ERCOT", "NATIONAL"}
EXCLUDED = {"AEC", "NSB", "PSEI"}
WARMUP_HOURS = 191
BATCH, TUNE = 24, 168
REGIMES = ["pre_shock", "acute_covid", "recovery", "stable"]
REGIME_LABEL = {"all": "All", "pre_shock": "Pre-shock", "acute_covid": "Acute COVID",
                "recovery": "Recovery", "stable": "Stable"}
CONFIGS = ["A", "B", "C", "D"]
CONFIG_LABEL = {"A": "A: fixed XGB, $\\lambda=1$", "B": "B: fixed XGB, rolling $\\lambda$",
                "C": "C: retrained XGB, $\\lambda=1$", "D": "D: proposed"}
NEEDED = ["datetime_utc", "subperiod", "y_true", "y_pred", "gam_pred",
          "xgb_static_pred", "xgb_res_pred", "lambda"]


def rolling_lambda(r, p, batch=BATCH, tune=TUNE):
    """Chronological 24-h lambda updates on static XGB predictions (configuration B)."""
    lam = np.empty(len(r))
    lam_val = 1.0
    for s in range(0, len(r), batch):
        e = min(s + batch, len(r))
        lam[s:e] = lam_val                      # forecast this batch with the current lambda
        lo = max(0, e - tune)                   # then re-estimate on observed hours only
        rr, pp = r[lo:e], p[lo:e]
        den = np.dot(pp, pp)
        if den > 0:
            lam_val = float(np.clip(np.dot(rr, pp) / den, 0.0, 1.0))
    return lam


# build the four configurations per BA
ic_of = {ba: str(ic).upper() for ba, ic in BA_TO_INTERCONNECT.items()}
pred = {c: {} for c in CONFIGS}
ytrue, lam_store, regime = {}, {"B": {}, "D": {}}, None
max_dev_D = 0.0
for f in sorted(RESULTS_DIR.glob("*.parquet")):
    ba = f.stem
    if ba in AGGREGATE_CODES or ba in EXCLUDED or ba not in ic_of:
        continue
    d = pd.read_parquet(f)
    missing = [c for c in NEEDED if c not in d.columns]
    if missing:
        raise SystemExit(f"{ba}: missing columns {missing} -- rerun GAM_XGB.ipynb to save them")
    d["datetime_utc"] = pd.to_datetime(d["datetime_utc"], utc=True)
    d = d.sort_values("datetime_utc").set_index("datetime_utc")

    gam, ps, pr = d["gam_pred"].to_numpy(float), d["xgb_static_pred"].to_numpy(float), d["xgb_res_pred"].to_numpy(float)
    r = d["y_true"].to_numpy(float) - gam
    lam_B = rolling_lambda(r, ps)

    pred["A"][ba] = pd.Series(gam + ps, d.index)
    pred["B"][ba] = pd.Series(gam + lam_B * ps, d.index)
    pred["C"][ba] = pd.Series(gam + pr, d.index)
    D_rebuilt = gam + d["lambda"].to_numpy(float) * pr
    max_dev_D = max(max_dev_D, np.max(np.abs(D_rebuilt - d["y_pred"].to_numpy(float))) /
                    max(1.0, np.mean(np.abs(d["y_true"]))))
    pred["D"][ba] = d["y_pred"].astype(float)
    ytrue[ba] = d["y_true"].astype(float)
    lam_store["B"][ba] = pd.Series(lam_B, d.index)
    lam_store["D"][ba] = d["lambda"].astype(float)
    regime = d["subperiod"] if regime is None else regime.combine_first(d["subperiod"])

print(f"{len(ytrue)} BAs loaded")
print(f"Check D = gam + lambda*xgb_res_pred reproduces saved y_pred: max relative deviation {max_dev_D:.2e}")

Y = pd.DataFrame(ytrue)
P = {c: pd.DataFrame(pred[c])[Y.columns] for c in CONFIGS}
ok = Y.notna().all(axis=1)
for c in CONFIGS:
    ok &= P[c].notna().all(axis=1)
idx = Y.index[ok]
idx = idx[idx >= idx.min() + pd.Timedelta(hours=WARMUP_HOURS)]
Y = Y.loc[idx]
P = {c: P[c].loc[idx] for c in CONFIGS}
regime = regime.loc[idx]
print(f"{len(idx)} common evaluation hours (paper: 22,492)")

members = {"Eastern": [b for b in Y.columns if ic_of[b] == "EASTERN"],
           "Western": [b for b in Y.columns if ic_of[b] == "WESTERN"],
           "National": list(Y.columns)}


def metrics(y, yhat):
    e = y - yhat
    return {"RMSE_pct": 100 * np.sqrt(np.mean(e ** 2)) / np.mean(y),
            "MAPE": 100 * np.mean(np.abs(e) / y),
            "WMAPE_pct": 100 * np.sum(np.abs(e)) / np.sum(y)}


# aggregate (bottom-up) accuracy
rows = []
for g, bas in members.items():
    y_agg = Y[bas].sum(axis=1)
    for c in CONFIGS:
        f_agg = P[c][bas].sum(axis=1)
        for r in ["all"] + REGIMES:
            m = np.ones(len(idx), bool) if r == "all" else (regime == r).to_numpy()
            rows.append({"level": g, "regime": r, "config": c, **metrics(y_agg[m].to_numpy(), f_agg[m].to_numpy())})
agg = pd.DataFrame(rows)
agg.to_csv(OUTPUT_DIR / "ablation_aggregate_metrics.csv", index=False)

for metric in ["RMSE_pct", "MAPE"]:
    print(f"\n{metric} by level, regime and configuration:")
    w = agg.pivot_table(index=["level", "regime"], columns="config", values=metric)
    w = w.reindex([(g, r) for g in members for r in ["all"] + REGIMES])
    print(w.round(3).to_string())

# BA-level summary (median across 52 BAs)
ba_rows = []
for b in Y.columns:
    for c in CONFIGS:
        for r in ["all"] + REGIMES:
            m = np.ones(len(idx), bool) if r == "all" else (regime == r).to_numpy()
            ba_rows.append({"ba": b, "config": c, "regime": r,
                            **metrics(Y[b][m].to_numpy(), P[c][b][m].to_numpy())})
ba_tab = pd.DataFrame(ba_rows)
ba_tab.to_csv(OUTPUT_DIR / "ablation_ba_metrics.csv", index=False)
print("\nMedian BA-level RMSE% across BAs:")
print(ba_tab.pivot_table(index="regime", columns="config", values="RMSE_pct", aggfunc="median")
      .reindex(["all"] + REGIMES).round(3).to_string())

#mean lambda by regime (B vs D)
lam_rows = []
for c in ["B", "D"]:
    L = pd.DataFrame(lam_store[c]).loc[idx]
    for r in ["all"] + REGIMES:
        m = np.ones(len(idx), bool) if r == "all" else (regime == r).to_numpy()
        lam_rows.append({"config": c, "regime": r, "mean_lambda": L[m].to_numpy().mean()})
lam_tab = pd.DataFrame(lam_rows).pivot(index="regime", columns="config", values="mean_lambda").reindex(["all"] + REGIMES)
lam_tab.to_csv(OUTPUT_DIR / "ablation_mean_lambda.csv")
print("\nMean lambda across BAs and hours:")
print(lam_tab.round(3).to_string())

# LaTeX tables (bold = numerically lowest)
for metric, name in [("RMSE_pct", "RMSE\\%"), ("MAPE", "MAPE (\\%)")]:
    w = agg.pivot_table(index=["level", "regime"], columns="config", values=metric)
    lines = [r"\begin{tabular}{p{1.6cm}p{2.3cm}" + r">{\centering\arraybackslash}p{1.6cm}" * 4 + "}",
             r"\hline", r"Level & Regime & A & B & C & D \\", r"\hline"]
    for g in members:
        for k, r in enumerate(["all"] + REGIMES):
            v = w.loc[(g, r), CONFIGS].round(2)
            cells = [f"\\textbf{{{x:.2f}}}" if x == v.min() else f"{x:.2f}" for x in v]
            lines.append(f"{g if k == 0 else ''} & {REGIME_LABEL[r]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    (OUTPUT_DIR / f"ablation_table_{metric}.tex").write_text("\n".join(lines))

# 7-day rolling national RMSE%, Feb-May 2020
y_nat = Y.sum(axis=1)
fig, ax = plt.subplots(figsize=(6.5, 2.8))
styles = {"A": ("0.55", "--"), "B": ("tab:blue", ":"), "C": ("tab:orange", "-."), "D": ("black", "-")}
for c in CONFIGS:
    e2 = (y_nat - P[c].sum(axis=1)) ** 2
    roll = 100 * np.sqrt(e2.rolling("168h").mean()) / y_nat.rolling("168h").mean()
    roll = roll.loc["2020-02-01":"2020-05-31"]
    col, ls = styles[c]
    ax.plot(roll.index, roll, color=col, ls=ls, lw=1.1, label=CONFIG_LABEL[c])
for start, end in [("2020-03-01", "2020-04-30")]:
    ax.axvspan(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), color="0.92", zorder=0)
ax.set_ylabel("National RMSE% (7-day)", fontsize=8)
ax.tick_params(labelsize=7.5)
ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
ax.margins(x=0)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "ablation_rolling_rmse_2020.pdf", bbox_inches="tight")
fig.savefig(OUTPUT_DIR / "ablation_rolling_rmse_2020.png", dpi=300, bbox_inches="tight")
print(f"\nSaved outputs to {OUTPUT_DIR}")
