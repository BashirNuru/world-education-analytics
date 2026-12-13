"""Model 2 - What drives lower-secondary completion?

Two complementary lenses:

A. Predictive (cross-country): LightGBM on country-years with OBSERVED completion
   (CR.2, not the UIS modelled series, so we never model a model). Grouped 5-fold
   CV by country so the score reflects unseen countries. Benchmarked against a
   ridge regression and a GDP-only model. SHAP values explain the fitted model.

B. Within-country (panel fixed effects): two-way FE (country + year) regression of
   completion on 3-year lagged covariates, SEs clustered by country. This removes
   everything time-invariant about a country (history, geography, culture), so
   coefficients are *within-country associations*, still not causal effects.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from linearmodels.panel import PanelOLS
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import LABELS, PROCESSED, SEED, TAB
from viz import CAT, TEXT2, plt, save

TARGET = "compl_lsec"
FEATURES = ["log_gdppc", "urban_share", "fertility", "u5_mortality", "pop_0_14_share", "electricity_access",
            "internet_users", "gov_effectiveness", "edu_exp_gdp", "edu_exp_govshare", "ptr_prim",
            "preprim_participation", "repeat_prim", "fragile_int", "poverty_215"]
NICE = {**LABELS, "fragile_int": "Fragile/conflict-affected (FCS)", "poverty_215": "Extreme poverty rate ($2.15)",
        "edu_exp_govshare": "Education share of gov. budget (%)"}


def ffill_inputs(p: pd.DataFrame, cols, limit=3) -> pd.DataFrame:
    """Carry slow-moving inputs forward up to `limit` years within a country (spending, PTR are reported irregularly)."""
    p = p.sort_values(["iso3", "year"]).copy()
    p[cols] = p.groupby("iso3")[cols].ffill(limit=limit)
    return p


def predictive(p: pd.DataFrame):
    d = p[p[TARGET].notna() & p.log_gdppc.notna()].copy()
    X, y, g = d[FEATURES], d[TARGET], d.iso3
    gkf = GroupKFold(n_splits=5)
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)
    oof = {"lgbm": np.zeros(len(d)), "ridge": np.zeros(len(d)), "gdp_only": np.zeros(len(d))}
    for tr, te in gkf.split(X, y, g):
        m = lgb.LGBMRegressor(**params).fit(X.iloc[tr], y.iloc[tr])
        oof["lgbm"][te] = m.predict(X.iloc[te])
        r = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        oof["ridge"][te] = r.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        r1 = make_pipeline(StandardScaler(), RidgeCV()).fit(X.iloc[tr][["log_gdppc"]], y.iloc[tr])
        oof["gdp_only"][te] = r1.predict(X.iloc[te][["log_gdppc"]])
    scores = pd.DataFrame({k: {"MAE": mean_absolute_error(y, v), "R2": r2_score(y, np.clip(v, 0, 100))}
                           for k, v in oof.items()}).T
    scores["n_obs"], scores["n_countries"] = len(d), d.iso3.nunique()
    final = lgb.LGBMRegressor(**params).fit(X, y)
    expl = shap.TreeExplainer(final)
    sv = expl.shap_values(X)
    return d, X, sv, scores, oof


def fixed_effects(p: pd.DataFrame):
    lagvars = ["log_gdppc", "edu_exp_gdp", "ptr_prim", "preprim_participation", "gov_effectiveness",
               "u5_mortality", "urban_share"]
    q = p.sort_values(["iso3", "year"]).copy()
    for v in lagvars:
        q[f"L3_{v}"] = q.groupby("iso3")[v].shift(3)
    target = "compl_lsec_best"  # dense annual series needed for within-country variation
    cols = [f"L3_{v}" for v in lagvars]
    d = q[["iso3", "year", target] + cols].dropna()
    d = d[d.year.between(2005, 2025)]
    d = d.set_index(["iso3", "year"])
    res = {}
    for name, spec_cols in {"full": cols, "no_gdp": [c for c in cols if c != "L3_log_gdppc"]}.items():
        mod = PanelOLS(d[target], d[spec_cols], entity_effects=True, time_effects=True, drop_absorbed=True)
        res[name] = mod.fit(cov_type="clustered", cluster_entity=True)
    return d, res


def main() -> None:
    p = pd.read_parquet(PROCESSED / "panel_country_year.parquet")
    p["fragile_int"] = p.fragile.astype(int)
    p = ffill_inputs(p, ["edu_exp_gdp", "edu_exp_govshare", "ptr_prim", "preprim_participation", "repeat_prim",
                         "poverty_215", "gov_effectiveness"])

    # ---------------- A. predictive + SHAP
    d, X, sv, scores, oof = predictive(p)
    scores.round(3).to_csv(TAB / "m2_cv_scores.csv")
    print(scores.round(3).to_string())
    imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values()
    imp.round(3).rename("mean_abs_shap").to_csv(TAB / "m2_shap_importance.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ax.barh(range(len(imp)), imp.values, color=CAT[0], height=0.65)
    ax.set_yticks(range(len(imp)), [NICE.get(f, f) for f in imp.index], fontsize=8.5)
    ax.set_xlabel("Mean |SHAP value| (percentage points of completion)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Which inputs move predicted completion most?")
    ax = axes[1]
    top = imp.index[::-1][:8]
    for i, f in enumerate(top[::-1]):
        j = FEATURES.index(f)
        vals = X[f].values
        ok = ~np.isnan(vals)
        rk = pd.Series(vals[ok]).rank(pct=True).values
        y = i + np.random.default_rng(i).uniform(-0.28, 0.28, ok.sum())
        sc = ax.scatter(sv[ok, j], y, c=rk, cmap="coolwarm", s=6, alpha=0.7, vmin=0, vmax=1)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(top)), [NICE.get(f, f) for f in top[::-1]], fontsize=8.5)
    ax.set_xlabel("SHAP value: effect on predicted completion (pp)")
    ax.grid(axis="y", visible=False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("Feature value (percentile; blue low, red high)")
    ax.set_title("Direction of effect for the top 8 drivers")
    fig.subplots_adjust(wspace=0.75)
    save(fig, "m2_shap_drivers", "LightGBM on observed lower-secondary completion (UIS CR.2), "
         f"{scores.n_obs.iloc[0]} country-years, {scores.n_countries.iloc[0]} countries. SHAP = TreeExplainer.")

    # dependence plots for spending and PTR
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, f in zip(axes, ["log_gdppc", "edu_exp_gdp", "ptr_prim"]):
        j = FEATURES.index(f)
        ok = X[f].notna().values
        ax.scatter(X[f].values[ok], sv[ok, j], s=8, color=CAT[0], alpha=0.5)
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xlabel(NICE.get(f, f))
        ax.set_ylabel("SHAP (pp)")
    axes[0].set_title("Partial effects (SHAP dependence)")
    save(fig, "m2_shap_dependence")

    # ---------------- B. fixed effects
    fd, res = fixed_effects(p)
    rows = []
    for name, r in res.items():
        for v in r.params.index:
            rows.append({"spec": name, "variable": v, "coef": r.params[v], "se": r.std_errors[v],
                         "p_value": r.pvalues[v], "ci_low": r.conf_int().loc[v, "lower"],
                         "ci_high": r.conf_int().loc[v, "upper"], "n_obs": r.nobs,
                         "n_countries": r.entity_info["total"], "r2_within": r.rsquared_within})
    fe = pd.DataFrame(rows)
    fe.round(4).to_csv(TAB / "m2_fixed_effects.csv", index=False)
    print(res["full"].summary.tables[1])
    with open(TAB / "m2_fixed_effects_summary.txt", "w") as fh:
        fh.write(str(res["full"].summary))

    full = fe[fe.spec == "full"].set_index("variable")
    # standardise: effect of a 1-SD change (within-country SD) on completion
    sd_within = fd.groupby(level=0).transform(lambda s: s - s.mean()).std()
    full["effect_1sd_within"] = full.coef * sd_within.reindex(full.index)
    full["lo"] = full.ci_low * sd_within.reindex(full.index)
    full["hi"] = full.ci_high * sd_within.reindex(full.index)
    full = full.sort_values("effect_1sd_within")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    yy = np.arange(len(full))
    sig = full.p_value < 0.05
    ax.hlines(yy, full.lo, full.hi, color="#9c9c9c", lw=2)
    ax.scatter(full.effect_1sd_within, yy, s=60, color=np.where(sig, CAT[0], "#bdbdbd"), zorder=3)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(yy, [NICE.get(v.replace("L3_", ""), v) + " (t-3)" for v in full.index], fontsize=8.5)
    ax.set_xlabel("Change in completion (pp) for a 1 within-country SD rise, 95% CI")
    ax.grid(axis="y", visible=False)
    r = res["full"]
    ax.set_title(f"Within-country associations (two-way FE, {int(r.entity_info['total'])} countries, "
                 f"within R² = {r.rsquared_within:.2f})")
    save(fig, "m2_fixed_effects", "Two-way fixed effects (country + year), covariates lagged 3 years, SEs clustered by "
         "country. Blue = p < 0.05. Outcome: lower-sec completion (observed, else UIS modelled).")


if __name__ == "__main__":
    main()
