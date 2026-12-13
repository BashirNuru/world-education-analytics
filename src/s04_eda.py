"""Step 4 - Exploratory data analysis.

Produces figures in reports/figures/ (prefix 'eda_') and tables in reports/tables/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from config import INTERIM, LABELS, PROCESSED, TAB
from viz import (CAT, INCOME_COL, INCOME_ORDER, REGION_COL, REGION_ORDER, SEQ_CMAP, DIV_CMAP, TEXT2,
                 direct_labels, plt, save)

KEY = ["compl_prim_best", "compl_lsec_best", "compl_usec_best", "oos_prim", "oos_lsec", "oos_usec",
       "mpl_read_prim", "mpl_math_prim", "mpl_read_lsec", "mpl_math_lsec", "edu_exp_gdp", "edu_exp_govshare",
       "exp_per_prim_gdppc", "ptr_prim", "qual_teach_prim", "preprim_participation", "repeat_prim",
       "ger_tert", "lit_youth", "compl_lsec_wealth_gap", "gdppc_ppp", "gov_effectiveness"]
SHORT = {
    "compl_prim_best": "Completion, primary", "compl_lsec_best": "Completion, lower-sec",
    "compl_usec_best": "Completion, upper-sec", "oos_prim": "Out-of-school, primary",
    "oos_lsec": "Out-of-school, lower-sec", "oos_usec": "Out-of-school, upper-sec",
    "mpl_read_prim": "Min. proficiency reading, primary", "mpl_math_prim": "Min. proficiency maths, primary",
    "mpl_read_lsec": "Min. proficiency reading, lower-sec", "mpl_math_lsec": "Min. proficiency maths, lower-sec",
    "edu_exp_gdp": "Education spending % GDP", "edu_exp_govshare": "Education % gov. budget",
    "exp_per_prim_gdppc": "Spending per primary pupil", "ptr_prim": "Pupil-teacher ratio, primary",
    "qual_teach_prim": "Qualified teachers, primary", "preprim_participation": "Pre-primary participation",
    "repeat_prim": "Repetition, primary", "ger_tert": "Tertiary enrolment", "lit_youth": "Youth literacy",
    "compl_lsec_wealth_gap": "Wealth gap, lower-sec completion", "gdppc_ppp": "GDP per capita (WDI)",
    "gov_effectiveness": "Government effectiveness (WGI)",
}


def latest(panel: pd.DataFrame, col: str, since: int = 2015) -> pd.Series:
    """Most recent non-missing value per country since `since`."""
    d = panel.loc[panel.year >= since, ["iso3", "year", col]].dropna().sort_values("year")
    return d.groupby("iso3")[col].last()


def weighted_region_trend(panel, col, weight="child_pop"):
    d = panel.dropna(subset=[col, weight])
    g = d.groupby(["region", "year"]).apply(lambda x: np.average(x[col], weights=x[weight]), include_groups=False)
    w = d.groupby("year").apply(lambda x: np.average(x[col], weights=x[weight]), include_groups=False)
    return g.unstack(0), w


def main() -> None:
    p = pd.read_parquet(PROCESSED / "panel_country_year.parquet")
    countries = pd.read_csv(PROCESSED / "countries.csv").set_index("iso3")
    p["child_pop"] = p.population * p.pop_0_14_share / 100  # school-age proxy for weighting
    out = {}

    # ---------- 1. Coverage heatmap: share of countries reporting, by indicator x year
    cov = p[p.year <= 2025].groupby("year")[KEY].apply(lambda x: x.notna().mean()).T
    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(cov.values, aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=1)
    ax.set_yticks(range(len(KEY)), [SHORT[k] for k in KEY], fontsize=8.5)
    ax.set_xticks(range(0, cov.shape[1], 5), cov.columns[::5])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Share of 217 economies with a value")
    ax.set_title("Data coverage is thin and lags: learning and spending data are the sparsest")
    save(fig, "eda_01_coverage_heatmap")
    cov.round(3).to_csv(TAB / "eda_coverage_by_year.csv")

    # ---------- 2. Coverage by income group (latest value since 2018)
    rows = []
    for k in KEY:
        s = latest(p, k, 2018)
        inc = countries.income.reindex(s.index)
        tot = countries.income.value_counts()
        rows.append((s.groupby(inc).size() / tot).rename(SHORT[k]))
    cg = pd.DataFrame(rows)[INCOME_ORDER].fillna(0)
    fig, ax = plt.subplots(figsize=(8, 7.5))
    im = ax.imshow(cg.values, aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(cg.shape[0]):
        for j in range(cg.shape[1]):
            v = cg.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else "#191919")
    ax.set_xticks(range(4), [s.replace(" income", "") for s in INCOME_ORDER])
    ax.set_yticks(range(len(cg)), cg.index, fontsize=8.5)
    ax.grid(False)
    ax.set_title("Who reports what (2018+)? Missingness is structured by income")
    save(fig, "eda_02_coverage_by_income")
    cg.round(3).to_csv(TAB / "eda_coverage_by_income.csv")

    # ---------- 3. Regional trends in lower-secondary completion (population-weighted, best available)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, lvl, ttl in zip(axes, ["prim", "lsec", "usec"], ["Primary", "Lower secondary", "Upper secondary"]):
        reg, world = weighted_region_trend(p[p.year <= 2025], f"compl_{lvl}_best")
        for r in REGION_ORDER:
            ax.plot(reg.index, reg[r], color=REGION_COL[r], lw=2)
        ax.plot(world.index, world.values, color="#191919", lw=2.5, ls="--")
        ends = {**{r: reg[r].dropna().iloc[-1] for r in REGION_ORDER}, "World": world.iloc[-1]}
        direct_labels(ax, ends, {**REGION_COL, "World": "#191919"}, 4.2, reg.index.max(), fontsize=7.5)
        ax.set_title(ttl)
        ax.set_ylim(0, 105)
        ax.set_xlim(2000, 2025)
        out[f"world_compl_{lvl}_2000"] = world.loc[2000]
        out[f"world_compl_{lvl}_latest"] = world.iloc[-1]
        out[f"ssa_compl_{lvl}_latest"] = reg["Sub-Saharan Africa"].dropna().iloc[-1]
    axes[0].set_ylabel("Completion rate (%), population-weighted")
    fig.suptitle("Completion has risen everywhere, but Sub-Saharan Africa remains decades behind", x=0.01, ha="left",
                 fontweight="bold", fontsize=13, y=1.02)
    fig.subplots_adjust(wspace=0.55)
    save(fig, "eda_03_completion_trends_by_region",
         "Source: UNESCO UIS Nov 2026 (observed completion, gaps filled with UIS modelled estimates); "
         "weights = population aged 0-14 (WDI). Dashed = world.")

    # ---------- 4. Out-of-school children, official world totals
    rg = pd.read_parquet(INTERIM / "uis_regional.parquet")
    w = rg[(rg.region_id == "SDG: World") & rg.indicator_id.str.startswith("OFST")]
    w = w.pivot(index="year", columns="indicator_id", values="value") / 1e6
    w = w[["OFST.1.CP", "OFST.2.CP", "OFST.3.CP"]].dropna()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["Primary age", "Lower-secondary age", "Upper-secondary age"]
    ax.stackplot(w.index, w.T.values, colors=CAT[:3], labels=labels, edgecolor="white", linewidth=1.5)
    tot = w.sum(axis=1)
    ax.annotate(f"{tot.iloc[-1]:.0f} million\nin {w.index[-1]}", (w.index[-1], tot.iloc[-1]), xytext=(-60, 18),
                textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="-", color=TEXT2))
    ax.set_ylabel("Children and youth out of school (millions)")
    ax.set_xlim(w.index.min(), w.index.max())
    ax.legend(loc="lower left", ncol=3)
    ax.set_title(f"Out-of-school numbers stalled after 2010: {tot.iloc[-1]:.0f}m in {w.index[-1]} vs {tot.loc[2010]:.0f}m in 2010")
    save(fig, "eda_04_out_of_school_world", "Source: UNESCO UIS Nov 2026, official SDG world aggregates.")
    out["oos_world_latest_m"] = tot.iloc[-1]
    out["oos_world_2000_m"] = tot.loc[2000]
    out["oos_world_2010_m"] = tot.loc[2010]
    out["oos_world_year"] = int(w.index[-1])

    # ---------- 5. Completion vs income (latest)
    lat = pd.DataFrame({"compl": latest(p, "compl_lsec_best", 2018), "gdp": latest(p, "gdppc_ppp", 2018),
                        "mpl": latest(p, "mpl_math_lsec", 2015)}).join(countries[["name", "income", "region"]])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    ax = axes[0]
    d = lat.dropna(subset=["compl", "gdp"])
    for inc in INCOME_ORDER:
        s = d[d.income == inc]
        ax.scatter(s.gdp, s.compl, s=34, color=INCOME_COL[inc], edgecolor="white", lw=0.8, label=inc)
    ax.set_xscale("log")
    r = np.corrcoef(np.log(d.gdp), d.compl)[0, 1]
    for iso in ["NER", "TCD", "VNM", "KGZ", "GNQ"]:
        if iso in d.index:
            ax.annotate(d.loc[iso, "name"], (d.loc[iso, "gdp"], d.loc[iso, "compl"]), xytext=(4, -10),
                        textcoords="offset points", fontsize=7.5, color=TEXT2)
    ax.set_xlabel("GDP per capita, PPP (constant 2021 $, log scale)")
    ax.set_ylabel("Lower-secondary completion rate (%)")
    ax.set_title(f"Income explains much of completion (r = {r:.2f} with log GDP)")
    ax.legend(loc="lower right", fontsize=8)
    out["r_compl_loggdp"] = r

    # ---------- 6. Schooling vs learning
    ax = axes[1]
    d = lat.dropna(subset=["compl", "mpl"])
    for inc in INCOME_ORDER:
        s = d[d.income == inc]
        ax.scatter(s.compl, s.mpl, s=34, color=INCOME_COL[inc], edgecolor="white", lw=0.8, label=inc)
    ax.plot([0, 100], [0, 100], color=TEXT2, lw=1, ls=":")
    ax.text(97, 92, "learning = schooling", fontsize=7.5, color=TEXT2, ha="right", rotation=0)
    for iso in ["ZMB", "BRA", "IDN", "SGP", "PHL", "JPN", "MAR"]:
        if iso in d.index:
            ax.annotate(d.loc[iso, "name"], (d.loc[iso, "compl"], d.loc[iso, "mpl"]), xytext=(4, 3),
                        textcoords="offset points", fontsize=7.5, color=TEXT2)
    ax.set_xlabel("Lower-secondary completion rate (%)")
    ax.set_ylabel("Students at min. maths proficiency, end lower-sec (%)")
    gap = (d.compl - d.mpl).median()
    ax.set_title(f"Schooling is not learning: median gap {gap:.0f} points")
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 102)
    out["median_schooling_learning_gap"] = gap
    out["n_schooling_learning"] = len(d)
    save(fig, "eda_05_income_schooling_learning")

    # ---------- 7. Wealth gaps by region (dot plot, latest)
    gapl = pd.DataFrame({"q1": latest(p, "compl_lsec_q1", 2012), "q5": latest(p, "compl_lsec_q5", 2012)}).dropna()
    gapl = gapl.join(countries[["name", "region"]])
    reg = gapl.groupby("region")[["q1", "q5"]].median().reindex([r for r in REGION_ORDER if r in gapl.region.unique()])
    reg = reg.sort_values("q1")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(reg))
    ax.hlines(y, reg.q1, reg.q5, color="#bdbdbd", lw=3)
    ax.scatter(reg.q1, y, s=80, color=CAT[1], zorder=3, label="Poorest 20%")
    ax.scatter(reg.q5, y, s=80, color=CAT[0], zorder=3, label="Richest 20%")
    for yi, (a, bq) in enumerate(zip(reg.q1, reg.q5)):
        ax.text((a + bq) / 2, yi + 0.18, f"{bq - a:.0f} pts", ha="center", fontsize=8, color=TEXT2)
    n = gapl.groupby("region").size()
    ax.set_yticks(y, [f"{r} (n={n[r]})" for r in reg.index])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Lower-secondary completion rate (%), median of countries, latest survey since 2012")
    ax.legend(loc="lower right")
    ax.set_title("The poorest fifth completes lower secondary far less often than the richest")
    save(fig, "eda_06_wealth_gap_by_region", "Source: UNESCO UIS Nov 2026 (household-survey based CR.2.Q1/Q5).")
    reg.assign(gap=reg.q5 - reg.q1).round(1).to_csv(TAB / "eda_wealth_gap_by_region.csv")
    out["median_wealth_gap_ssa"] = (reg.q5 - reg.q1).get("Sub-Saharan Africa", np.nan)

    # ---------- 8. Spending vs the 4-6% of GDP benchmark
    sp = pd.DataFrame({"gdp_share": latest(p, "edu_exp_gdp", 2018), "budget_share": latest(p, "edu_exp_govshare", 2018)})
    sp = sp.join(countries[["income"]])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for ax, col, lo, hi, lab in [(axes[0], "gdp_share", 4, 6, "Government education spending (% of GDP)"),
                                 (axes[1], "budget_share", 15, 20, "Education share of government spending (%)")]:
        ax.axvspan(lo, hi, color="#00b894", alpha=0.12, lw=0)
        ax.text((lo + hi) / 2, 3.42, "Incheon benchmark", ha="center", fontsize=7.5, color=TEXT2, va="bottom")
        for i, inc in enumerate(INCOME_ORDER):
            v = sp.loc[sp.income == inc, col].dropna()
            jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(v))
            ax.scatter(v, i + jitter, s=20, color=INCOME_COL[inc], alpha=0.85, edgecolor="white", lw=0.5)
            ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color="#191919", lw=2)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(4), INCOME_ORDER)
    below = (sp.gdp_share < 4).mean()
    out["share_below_4pct_gdp"] = below
    out["n_spending"] = sp.gdp_share.notna().sum()
    axes[0].set_title(f"{below:.0%} of countries spend below 4% of GDP on education (black bar = median)")
    save(fig, "eda_07_spending_benchmarks")

    # ---------- 9. Correlation matrix of latest values
    cols = ["compl_prim_best", "compl_lsec_best", "compl_usec_best", "oos_prim", "mpl_math_lsec", "mpl_read_prim",
            "edu_exp_gdp", "exp_per_prim_gdppc", "ptr_prim", "preprim_participation", "repeat_prim",
            "compl_lsec_wealth_gap", "gdppc_ppp", "gov_effectiveness"]
    snap = pd.DataFrame({c: latest(p, c, 2015) for c in cols})
    snap["gdppc_ppp"] = np.log(snap.gdppc_ppp)
    cm = snap.corr(method="spearman", min_periods=40)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm.values, cmap=DIV_CMAP.reversed(), vmin=-1, vmax=1)
    names = [SHORT.get(c, c) for c in cols]
    names[cols.index("gdppc_ppp")] = "log GDP per capita"
    ax.set_xticks(range(len(cols)), names, rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), names, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if not np.isnan(cm.values[i, j]):
                ax.text(j, i, f"{cm.values[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(cm.values[i, j]) > 0.6 else "#191919")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Spearman correlation (latest values since 2015)")
    ax.set_title("Most education outcomes move together with income and state capacity")
    save(fig, "eda_08_correlation_matrix")
    cm.round(3).to_csv(TAB / "eda_correlation_matrix.csv")

    # ---------- 10. Gender parity in completion
    gp = pd.DataFrame({"prim": latest(p, "compl_prim_gpia", 2015), "lsec": latest(p, "compl_lsec_gpia", 2015)}).join(countries[["region"]])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, r in enumerate(REGION_ORDER):
        v = gp.loc[gp.region == r, "lsec"].dropna()
        ax.scatter(v, i + np.random.default_rng(1).uniform(-0.2, 0.2, len(v)), s=22, color=REGION_COL[r],
                   edgecolor="white", lw=0.5)
    ax.axvspan(0.97, 1.03, color="#efefef", zorder=0)
    ax.axvline(1, color=TEXT2, lw=1)
    ax.set_yticks(range(len(REGION_ORDER)), REGION_ORDER)
    ax.set_xlabel("Gender parity index (adjusted), lower-secondary completion  (<1 girls behind, >1 boys behind)")
    ax.set_title("Gender gaps now run both ways: girls lag mostly in West & Central Africa, boys in many other places")
    ax.grid(axis="y", visible=False)
    save(fig, "eda_09_gender_parity")
    out["share_girls_behind_lsec"] = (gp.lsec < 0.97).mean()
    out["share_boys_behind_lsec"] = (gp.lsec > 1.03).mean()

    # ---------- summary stats table
    desc = p[p.year >= 2015][KEY].describe().T
    desc.index = [SHORT[k] for k in desc.index]
    desc.round(2).to_csv(TAB / "eda_summary_statistics_2015plus.csv")
    pd.Series(out).round(3).to_csv(TAB / "eda_key_numbers.csv", header=["value"])
    print(pd.Series(out).round(3).to_string())


if __name__ == "__main__":
    main()
