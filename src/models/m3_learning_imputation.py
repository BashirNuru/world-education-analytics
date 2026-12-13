"""Model 3 - Estimating learning outcomes where they are not measured.

Target: SDG 4.1.1(c) share of students reaching minimum proficiency in MATHS at
the end of lower secondary (UIS MATH.LOWERSEC; built from PISA, TIMSS, PASEC,
ERCE and other assessments). Only ~100 of 217 economies have a value since
2015, and the gap is concentrated in low-income countries (see EDA fig 2).

Method
  * One row per country: latest target since 2015; features = latest
    socio-economic and education values (no other learning-assessment data,
    to avoid circularity).
  * Model the logit of the share (keeps predictions inside 0-100).
  * Candidates: ridge, random forest, gradient boosting; selected by
    repeated 10-fold CV MAE.
  * Uncertainty: CV+ conformal prediction intervals (Barber et al., 2021) at 80%
    and 90%. Empirical coverage checked with a nested hold-out loop.
  * Distribution-shift caveat: countries without data are poorer than those
    with data, so intervals there are a lower bound on true uncertainty. A
    Mondrian (income-group-specific) residual quantile is reported alongside.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import PROCESSED, SEED, TAB
from s04_eda import latest
from viz import CAT, INCOME_COL, INCOME_ORDER, TEXT2, plt, save

TARGET = "mpl_math_lsec"
FEATURES = ["log_gdppc", "compl_lsec_best", "compl_prim_best", "compl_usec_best", "u5_mortality", "fertility",
            "urban_share", "internet_users", "electricity_access", "gov_effectiveness", "edu_exp_gdp", "ptr_prim",
            "preprim_participation", "ger_tert", "repeat_prim", "lit_youth"]
REGIONS = ["Sub-Saharan Africa", "South Asia", "Middle East & North Africa", "Latin America & Caribbean",
           "East Asia & Pacific", "Europe & Central Asia"]


def logit(p):
    p = np.clip(p / 100, 0.005, 0.995)
    return np.log(p / (1 - p))


def expit(z):
    return 100 / (1 + np.exp(-z))


def build(p, countries):
    X = pd.DataFrame({f: latest(p, f, 2012) for f in FEATURES})
    X = X.reindex(countries.index)
    for r in REGIONS:
        X[f"reg_{r[:12]}"] = (countries.region == r).astype(int)
    y = latest(p, TARGET, 2015).reindex(countries.index)
    keep = X[FEATURES].notna().mean(axis=1) >= 0.6
    return X[keep], y[keep]


def models():
    imp = SimpleImputer(strategy="median")
    return {
        "ridge": make_pipeline(imp, StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
        "random_forest": make_pipeline(imp, RandomForestRegressor(500, min_samples_leaf=3, max_features=0.5,
                                                                  random_state=SEED, n_jobs=-1)),
        "gbm": make_pipeline(imp, GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=2,
                                                            subsample=0.8, random_state=SEED)),
    }


def cv_plus(model, X, y, X_new, alphas=(0.2, 0.1), k=10, seed=SEED):
    """CV+ conformal intervals. Returns point predictions and {alpha: (lo, hi)} on the logit scale."""
    kf = KFold(k, shuffle=True, random_state=seed)
    n = len(X)
    fold_models, fold_of = [], np.empty(n, int)
    resid = np.empty(n)
    for f, (tr, te) in enumerate(kf.split(X)):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        fold_models.append(m)
        fold_of[te] = f
        resid[te] = np.abs(y.iloc[te].values - m.predict(X.iloc[te]))
    preds_new = np.stack([m.predict(X_new) for m in fold_models])  # (k, m)
    mu_i = preds_new[fold_of]  # (n, m) prediction from model that did not see i
    out = {}
    for a in alphas:
        lo = np.quantile(mu_i - resid[:, None], a, axis=0, method="lower")
        hi = np.quantile(mu_i + resid[:, None], 1 - a, axis=0, method="higher")
        out[a] = (lo, hi)
    point = clone(model).fit(X, y).predict(X_new)
    return point, out, resid


def main() -> None:
    p = pd.read_parquet(PROCESSED / "panel_country_year.parquet")
    countries = pd.read_csv(PROCESSED / "countries.csv").set_index("iso3")
    X, y = build(p, countries)
    obs = y.notna()
    Xo, yo = X[obs], logit(y[obs])
    print("countries with target:", obs.sum(), "| without (to impute):", (~obs).sum())

    # ---- model selection (repeated CV, MAE in percentage points)
    rkf = RepeatedKFold(n_splits=10, n_repeats=5, random_state=SEED)
    res = {name: [] for name in models()}
    for tr, te in rkf.split(Xo):
        for name, m in models().items():
            pr = clone(m).fit(Xo.iloc[tr], yo.iloc[tr]).predict(Xo.iloc[te])
            res[name].append(np.mean(np.abs(expit(pr) - y[obs].iloc[te].values)))
    base = np.mean(np.abs(y[obs] - y[obs].mean()))
    cvs = pd.DataFrame({k: {"MAE_pp": np.mean(v), "MAE_sd": np.std(v)} for k, v in res.items()}).T
    cvs.loc["mean_only_baseline"] = [base, np.nan]
    cvs.round(2).to_csv(TAB / "m3_cv_scores.csv")
    print(cvs.round(2).to_string())
    best = cvs.drop("mean_only_baseline").MAE_pp.idxmin()
    model = models()[best]

    # ---- coverage check: hold out 20% repeatedly, build CV+ on the rest, test coverage
    cover = {0.2: [], 0.1: []}
    widths = {0.2: [], 0.1: []}
    rng = np.random.default_rng(SEED)
    for rep in range(20):
        idx = rng.permutation(len(Xo))
        te, tr = idx[: len(idx) // 5], idx[len(idx) // 5:]
        _, iv, _ = cv_plus(model, Xo.iloc[tr], yo.iloc[tr], Xo.iloc[te], seed=rep)
        for a, (lo, hi) in iv.items():
            yt = yo.iloc[te].values
            cover[a].append(np.mean((yt >= lo) & (yt <= hi)))
            widths[a].append(np.median(expit(hi) - expit(lo)))
    cov = pd.DataFrame({f"{int((1 - a) * 100)}%": {"nominal": 1 - a, "empirical_coverage": np.mean(cover[a]),
                                                     "median_width_pp": np.mean(widths[a])} for a in cover}).T
    cov.round(3).to_csv(TAB / "m3_conformal_coverage.csv")
    print(cov.round(3).to_string())

    # ---- final: impute for all countries without data
    Xn = X[~obs]
    point, iv, resid = cv_plus(model, Xo, yo, Xn)
    point_obs, _, _ = cv_plus(model, Xo, yo, Xo)
    out = pd.DataFrame({
        "estimate": expit(point), "lo80": expit(iv[0.2][0]), "hi80": expit(iv[0.2][1]),
        "lo90": expit(iv[0.1][0]), "hi90": expit(iv[0.1][1]),
    }, index=Xn.index).join(countries[["name", "region", "income"]])
    # Mondrian check: residual spread by income group among observed countries
    oof_abs = pd.Series(resid, index=Xo.index)
    mondrian = oof_abs.groupby(countries.income.reindex(Xo.index)).quantile(0.9)
    out["status"] = "imputed"
    obs_df = pd.DataFrame({"estimate": y[obs]}).join(countries[["name", "region", "income"]]).assign(status="observed")
    allc = pd.concat([obs_df, out]).sort_values("estimate")
    allc.round(1).to_csv(PROCESSED / "m3_learning_estimates.csv")
    mondrian.round(3).rename("q90_abs_logit_residual").to_csv(TAB / "m3_mondrian_residuals.csv")

    # population-weighted share reaching min. proficiency: observed-only vs with imputation
    pop = latest(p, "population", 2020)
    young = latest(p, "pop_0_14_share", 2020)
    w = (pop * young / 100).reindex(allc.index)
    obs_mean = np.average(allc.loc[allc.status == "observed", "estimate"], weights=w[allc.status == "observed"].fillna(0) + 1e-9)
    full_mean = np.average(allc.estimate, weights=w.fillna(0) + 1e-9)
    summary = pd.Series({"best_model": best, "n_observed": int(obs.sum()), "n_imputed": len(out),
                         "cv_mae_pp": cvs.loc[best, "MAE_pp"], "baseline_mae_pp": base,
                         "coverage_90": cov.loc["90%", "empirical_coverage"],
                         "width_90_pp": cov.loc["90%", "median_width_pp"],
                         "weighted_mean_observed_only": obs_mean, "weighted_mean_with_imputed": full_mean,
                         "imputed_median": out.estimate.median()})
    summary.to_csv(TAB / "m3_summary.csv", header=["value"])
    print(summary.to_string())
    print(out.groupby("income").estimate.describe().round(1))

    # ---- figures
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    pr = expit(point_obs)
    for inc in INCOME_ORDER:
        m = (countries.income.reindex(Xo.index) == inc).values
        ax.scatter(y[obs].values[m], pr[m], s=34, color=INCOME_COL[inc], edgecolor="white", lw=0.8, label=inc)
    ax.plot([0, 100], [0, 100], color=TEXT2, lw=1, ls=":")
    ax.set_xlabel("Observed share at min. maths proficiency (%)")
    ax.set_ylabel("Out-of-fold prediction (%)")
    ax.set_title(f"{best.replace('_', ' ').title()}: CV error {cvs.loc[best, 'MAE_pp']:.1f} pp "
                 f"(vs {base:.1f} pp for the mean)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax = axes[1]
    show = out[out.income.isin(["Low income", "Lower middle income"])].assign(pop=pop.reindex(out.index))
    show = show.nlargest(30, "pop").sort_values("estimate")
    yy = np.arange(len(show))
    ax.hlines(yy, show.lo90, show.hi90, color="#cce3fd", lw=6)
    ax.hlines(yy, show.lo80, show.hi80, color="#6aabf1", lw=6)
    ax.scatter(show.estimate, yy, color="#0e3d7e", s=24, zorder=3)
    ax.set_yticks(yy, show.name, fontsize=7.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Estimated share at minimum maths proficiency (%), with 80% / 90% conformal intervals")
    ax.grid(axis="y", visible=False)
    ax.set_title("Imputed: the 30 most populous low & lower-middle income countries without data")
    fig.subplots_adjust(wspace=0.45)
    save(fig, "m3_learning_imputation", "Target: UIS MATH.LOWERSEC (latest since 2015). CV+ conformal intervals; "
         f"empirical 90% coverage on held-out countries = {cov.loc['90%', 'empirical_coverage']:.0%}.")


if __name__ == "__main__":
    main()
