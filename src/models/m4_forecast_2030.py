"""Model 4 - Where will completion be in 2030?

Series: UIS modelled completion rates (CR.MOD.1/2/3), annual 2000-2025, 165 countries.
These are already smoothed by the UIS Bayesian model, which makes them the right
input for trend projection (raw survey points are irregular and noisy).

Candidates (all on the logit scale so forecasts stay in 0-100 and growth slows
near the ceiling):
  1. persistence   - no change from the last observed year
  2. logit_trend   - per-country linear trend in logit(completion) over the last 10 years
  3. damped_trend  - logit trend with damping (phi = 0.9 per year)
  4. convergence   - global gradient-boosted panel model: 5-year-ahead logit change as a
                     function of current level, recent 5-year change, level, region and
                     income-related covariates (learns 'S-curve' dynamics across countries)

Back-test: origin 2015 -> predict 2020 and origin 2020 -> predict 2025, models fit only
on data available at the origin. The winner is refit at origin 2025 and projected to
2030. Prediction intervals come from the empirical distribution of back-test errors
(on the logit scale) per level.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import PROCESSED, SEED, TAB
from viz import CAT, REGION_COL, REGION_ORDER, TEXT2, direct_labels, plt, save

H = 5
LEVELS = {"prim": "Primary", "lsec": "Lower secondary", "usec": "Upper secondary"}


def logit(p):
    p = np.clip(np.asarray(p, float) / 100, 0.005, 0.995)
    return np.log(p / (1 - p))


def expit(z):
    return 100 / (1 + np.exp(-np.asarray(z)))


def trend_forecast(series: pd.Series, origin: int, h: int, damp: float | None = None) -> float:
    s = series.loc[origin - 9: origin].dropna()
    if len(s) < 4:
        return np.nan
    z = logit(s.values)
    b = np.polyfit(s.index.values, z, 1)[0]
    last = z[-1]
    steps = sum(damp ** k for k in range(1, h + 1)) if damp else h
    return float(expit(last + b * steps))


def make_features(w: pd.DataFrame, cov: pd.DataFrame, origin: int) -> pd.DataFrame:
    """w: country x year matrix of completion. Features known at `origin`."""
    f = pd.DataFrame(index=w.index)
    f["z0"] = logit(w[origin])
    f["dz5"] = f.z0 - logit(w[origin - 5])
    f["dz10"] = f.z0 - logit(w[origin - 10]) if origin - 10 in w.columns else np.nan
    f["level"] = w[origin]
    c = cov[cov.year == origin].set_index("iso3")
    for v in ["log_gdppc", "fertility", "u5_mortality", "urban_share", "pop_0_14_share"]:
        f[v] = c[v].reindex(f.index)
    return f


def train_convergence(w, cov, last_origin):
    rows = []
    for o in range(2010, last_origin - H + 1):
        f = make_features(w, cov, o)
        f["y"] = logit(w[o + H]) - f.z0
        rows.append(f.dropna(subset=["z0", "dz5", "y"]))
    tr = pd.concat(rows)
    m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                          subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1)
    cols = [c for c in tr.columns if c != "y"]
    m.fit(tr[cols], tr.y)
    return m, cols


def forecast_all(w, cov, origin, method, conv_model=None):
    if method == "persistence":
        return w[origin]
    if method in ("logit_trend", "damped_trend"):
        damp = 0.9 if method == "damped_trend" else None
        return w.apply(lambda r: trend_forecast(r, origin, H, damp), axis=1)
    if method == "convergence":
        m, cols = conv_model
        f = make_features(w, cov, origin)
        return pd.Series(expit(f.z0 + m.predict(f[cols])), index=w.index)
    raise ValueError(method)


def main() -> None:
    p = pd.read_parquet(PROCESSED / "panel_country_year.parquet")
    countries = pd.read_csv(PROCESSED / "countries.csv").set_index("iso3")
    cov = p[["iso3", "year", "log_gdppc", "fertility", "u5_mortality", "urban_share", "pop_0_14_share"]].copy()
    cov = cov.sort_values(["iso3", "year"])
    cov.iloc[:, 2:] = cov.groupby("iso3")[cov.columns[2:]].ffill()
    methods = ["persistence", "logit_trend", "damped_trend", "convergence"]

    bt_rows, all_fc, errors = [], {}, {}
    for lvl in LEVELS:
        w = p.pivot(index="iso3", columns="year", values=f"compl_{lvl}_mod").dropna(how="all")
        w = w.loc[w[2025].notna() & w[2005].notna()]
        # ---- back-test
        errs = {m: [] for m in methods}
        for origin in (2015, 2020):
            truth = w[origin + H]
            conv = train_convergence(w.loc[:, :origin], cov, origin)
            for m in methods:
                fc = forecast_all(w.loc[:, :origin], cov, origin, m, conv)
                e = (fc - truth).dropna()
                bt_rows.append({"level": lvl, "origin": origin, "method": m, "MAE": e.abs().mean(),
                                "bias": e.mean(), "n": len(e)})
                errs[m].append(pd.Series(logit(fc.reindex(e.index)) - logit(truth.reindex(e.index)), index=e.index))
        bt = pd.DataFrame([r for r in bt_rows if r["level"] == lvl])
        best = bt.groupby("method").MAE.mean().idxmin()
        # ensemble check: mean of damped trend and convergence
        errors[lvl] = (best, pd.concat(errs[best]))
        # ---- final forecast from 2025
        conv = train_convergence(w, cov, 2025)
        fc = forecast_all(w, cov, 2025, best, conv)
        e = errors[lvl][1]
        q = e.quantile([0.05, 0.1, 0.9, 0.95])
        z = logit(fc)
        all_fc[lvl] = pd.DataFrame({
            "c2025": w[2025], "c2030": fc,
            "lo80": expit(z - q[0.9]), "hi80": expit(z - q[0.1]),
            "lo90": expit(z - q[0.95]), "hi90": expit(z - q[0.05]), "method": best,
        })
        print(lvl, "best:", best, bt.groupby("method").MAE.mean().round(2).to_dict())

    bt = pd.DataFrame(bt_rows)
    bt.round(3).to_csv(TAB / "m4_backtest.csv", index=False)
    fc = pd.concat(all_fc, names=["level"]).reset_index().rename(columns={"level_1": "iso3"}) if False else \
        pd.concat({k: v for k, v in all_fc.items()}, names=["level", "iso3"]).reset_index()
    fc = fc.merge(countries[["name", "region", "income"]], left_on="iso3", right_index=True, how="left")
    fc.round(2).to_csv(PROCESSED / "m4_completion_forecast_2030.csv", index=False)

    # ---- aggregates (weights: 2025 population aged 0-14 as school-age proxy)
    p25 = p[p.year == 2024].set_index("iso3")
    wgt = (p25.population * p25.pop_0_14_share / 100)
    agg_rows = []
    for lvl, d in fc.groupby("level"):
        d = d.set_index("iso3").join(wgt.rename("w")).dropna(subset=["w"])
        for scope, g in [("World", d)] + list(d.groupby("region")):
            agg_rows.append({"level": lvl, "scope": scope, "n": len(g),
                             "c2025": np.average(g.c2025, weights=g.w), "c2030": np.average(g.c2030, weights=g.w),
                             "lo80": np.average(g.lo80, weights=g.w), "hi80": np.average(g.hi80, weights=g.w),
                             "share_ge95_2030": (g.c2030 >= 95).mean(), "share_ge95_2025": (g.c2025 >= 95).mean()})
    agg = pd.DataFrame(agg_rows)
    agg.round(2).to_csv(TAB / "m4_aggregates_2030.csv", index=False)
    print(agg.round(1).to_string())

    # ---- figure 1: back-test
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for ax, lvl in zip(axes, LEVELS):
        b = bt[bt.level == lvl].groupby("method").MAE.mean().reindex(methods)
        bars = ax.barh(range(4), b.values, color=[CAT[0] if m == errors[lvl][0] else "#bdbdbd" for m in methods],
                       height=0.6)
        for i, v in enumerate(b.values):
            ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=8.5)
        ax.set_yticks(range(4), [m.replace("_", " ") for m in methods])
        ax.set_title(LEVELS[lvl])
        ax.set_xlabel("5-year-ahead MAE (pp), origins 2015 & 2020")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Back-test: which forecasting method wins? (blue = selected)", x=0.01, ha="left",
                 fontweight="bold", fontsize=13, y=1.04)
    save(fig, "m4_backtest")

    # ---- figure 2: regional trajectories with 2030 projection (lower secondary)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, lvl in zip(axes, LEVELS):
        w = p.pivot(index="iso3", columns="year", values=f"compl_{lvl}_mod")
        hist = {}
        for r in REGION_ORDER:
            ids = [i for i in countries.index[countries.region == r] if i in w.index and i in wgt.index]
            sub = w.loc[ids, 2000:2025]
            ww = wgt.reindex(ids)
            ok = sub.notna().all(axis=1) & ww.notna()
            if ok.sum() == 0:
                continue
            hist[r] = (sub[ok].mul(ww[ok], axis=0).sum() / ww[ok].sum())
        ends = {}
        for r, s in hist.items():
            a = agg[(agg.level == lvl) & (agg.scope == r)].iloc[0]
            ax.plot(s.index, s.values, color=REGION_COL[r], lw=2)
            ax.plot([2025, 2030], [s.iloc[-1], a.c2030], color=REGION_COL[r], lw=2, ls="--")
            ax.fill_between([2025, 2030], [s.iloc[-1]] * 2 if False else [s.iloc[-1], a.lo80], [s.iloc[-1], a.hi80],
                            color=REGION_COL[r], alpha=0.12, lw=0)
            ends[r] = a.c2030
        direct_labels(ax, ends, REGION_COL, 4.2, 2030, fontsize=7.5)
        ax.axvline(2025, color=TEXT2, lw=0.8, ls=":")
        ax.set_xlim(2000, 2030)
        ax.set_ylim(0, 105)
        ax.set_title(LEVELS[lvl])
    axes[0].set_ylabel("Completion rate (%), weighted by child population")
    fig.subplots_adjust(wspace=0.6)
    fig.suptitle("Completion projected to 2030 (dashed, shaded = 80% interval): no region with gaps closes them by 2030",
                 x=0.01, ha="left", fontweight="bold", fontsize=13, y=1.03)
    save(fig, "m4_forecast_2030_regions", "History: UIS modelled completion (CR.MOD). Projection: back-test-selected "
         "method; intervals from empirical back-test errors.")

    # ---- figure 3: countries furthest from universal lower-secondary completion in 2030
    d = fc[fc.level == "lsec"].nsmallest(25, "c2030").sort_values("c2030", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    yy = np.arange(len(d))
    ax.hlines(yy, d.lo80, d.hi80, color="#9dc8f7", lw=5)
    ax.scatter(d.c2025, yy, color="#bdbdbd", s=30, zorder=3, label="2025 (UIS model)")
    ax.scatter(d.c2030, yy, color=CAT[0], s=36, zorder=4, label="2030 projection")
    ax.set_yticks(yy, d.name, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Lower-secondary completion rate (%), bar = 80% interval")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title("The 25 countries projected lowest in 2030")
    save(fig, "m4_lowest_2030_lsec")


if __name__ == "__main__":
    main()
