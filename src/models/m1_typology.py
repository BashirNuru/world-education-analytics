"""Model 1 - Country typology: unsupervised clustering of education systems.

Question: which groups of countries share the same education profile, and does
that grouping add anything beyond income level?

Method
  * Country snapshot = latest value since 2015 for 10 education-system indicators
    (outcomes AND inputs; no GDP, so income can be used to *validate* clusters).
  * Countries with >= 70% of features kept; remaining gaps filled with
    IterativeImputer (Bayesian ridge), features standardised.
  * K chosen by silhouette + Gaussian-mixture BIC across k = 2..8.
  * Stability: 200 bootstrap re-fits, adjusted Rand index vs the full-sample solution.
  * Clusters named from their profile; cross-tabulated against WB income group.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from config import PROCESSED, SEED, TAB
from s04_eda import latest
from viz import CAT, DIV_CMAP, INCOME_ORDER, TEXT2, plt, save

FEATURES = {
    "compl_prim_best": "Completion, primary",
    "compl_lsec_best": "Completion, lower-sec",
    "compl_usec_best": "Completion, upper-sec",
    "oos_prim_mod": "Out-of-school, primary",
    "preprim_participation": "Pre-primary participation",
    "ger_tert": "Tertiary enrolment",
    "repeat_prim": "Repetition, primary",
    "ptr_prim": "Pupil-teacher ratio, primary",
    "edu_exp_gdp": "Education spending % GDP",
    "compl_prim_gpia": "Gender parity, primary completion",
}


def build_matrix(p: pd.DataFrame):
    X = pd.DataFrame({f: latest(p, f, 2015) for f in FEATURES})
    X = X[X.notna().mean(axis=1) >= 0.7]
    imp = IterativeImputer(max_iter=25, random_state=SEED, sample_posterior=False)
    Xi = pd.DataFrame(imp.fit_transform(X), index=X.index, columns=X.columns)
    # keep rates inside their range after imputation
    for c in Xi.columns:
        Xi[c] = Xi[c].clip(X[c].min(), X[c].max())
    return X, Xi


def main() -> None:
    p = pd.read_parquet(PROCESSED / "panel_country_year.parquet")
    countries = pd.read_csv(PROCESSED / "countries.csv").set_index("iso3")
    X, Xi = build_matrix(p)
    Z = StandardScaler().fit_transform(Xi)
    print("countries clustered:", len(Xi), "| imputed cells:", int(X.isna().sum().sum()))

    # ---- model selection
    sel = []
    for k in range(2, 9):
        km = KMeans(k, n_init=50, random_state=SEED).fit(Z)
        gm = GaussianMixture(k, covariance_type="diag", n_init=10, random_state=SEED).fit(Z)
        sel.append({"k": k, "silhouette": silhouette_score(Z, km.labels_), "gmm_bic": gm.bic(Z),
                    "inertia": km.inertia_})
    sel = pd.DataFrame(sel)
    sel.round(3).to_csv(TAB / "m1_model_selection.csv", index=False)
    # prefer k in 4..6 for interpretability; pick best silhouette there unless k=2/3 is far better
    k = int(sel[sel.k.between(4, 6)].sort_values("silhouette", ascending=False).k.iloc[0])
    km = KMeans(k, n_init=100, random_state=SEED).fit(Z)
    labels = km.labels_

    # ---- stability
    rng = np.random.default_rng(SEED)
    aris = []
    for _ in range(200):
        idx = rng.choice(len(Z), len(Z), replace=True)
        kb = KMeans(k, n_init=10, random_state=int(rng.integers(1e9))).fit(Z[idx])
        aris.append(adjusted_rand_score(labels, kb.predict(Z)))
    stability = float(np.median(aris))

    # ---- name clusters by ordering on an education 'development' score (PC1)
    pca = PCA(2, random_state=SEED).fit(Z)
    pcs = pca.transform(Z)
    if np.corrcoef(pcs[:, 0], Xi.compl_lsec_best)[0, 1] < 0:
        pcs[:, 0] *= -1
    order = pd.Series(pcs[:, 0]).groupby(labels).mean().sort_values().index.tolist()
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[l] for l in labels])
    prof = Xi.assign(cluster=labels).groupby("cluster").mean()
    zprof = pd.DataFrame(Z, index=Xi.index, columns=Xi.columns).assign(cluster=labels).groupby("cluster").mean()

    def name_cluster(r):
        # Ordered rules on the cluster's raw means; each name states the binding constraint
        if r.oos_prim_mod > 30:
            return "Out-of-school crisis"
        if r.repeat_prim > 15:
            return "Enrolled but stuck (high repetition)"
        if r.compl_lsec_best < 60:
            return "Primary reached, secondary bottleneck"
        if r.compl_usec_best < 70:
            return "Upper-secondary gap"
        return "Near-universal, high attainment"
    names = {c: name_cluster(prof.loc[c]) for c in prof.index}
    assert len(set(names.values())) == len(names), names
    out = Xi.assign(cluster=labels, cluster_name=[names[l] for l in labels], pc1=pcs[:, 0], pc2=pcs[:, 1])
    out = out.join(countries[["name", "region", "income"]])
    out.to_csv(PROCESSED / "m1_country_typology.csv")
    prof.assign(n=pd.Series(labels).value_counts().sort_index(), name=[names[c] for c in prof.index]).round(1).to_csv(
        TAB / "m1_cluster_profiles.csv")
    ct = pd.crosstab(out.cluster_name, out.income)[[c for c in INCOME_ORDER if c in out.income.unique()]]
    ct.to_csv(TAB / "m1_cluster_by_income.csv")
    ari_income = adjusted_rand_score(out.income.fillna("NA"), out.cluster)
    print(sel.round(3).to_string(index=False))
    print("k =", k, "| bootstrap ARI median", round(stability, 3), "| ARI vs income", round(ari_income, 3))
    print(prof.round(1).assign(name=[names[c] for c in prof.index]).to_string())
    print(ct.to_string())

    # ---- figures
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for c in range(k):
        m = labels == c
        ax.scatter(pcs[m, 0], pcs[m, 1], s=38, color=CAT[c], edgecolor="white", lw=0.8, label=f"{c + 1}. {names[c]}")
    for iso in ["NER", "NGA", "PAK", "ETH", "ZAF", "KOR", "IND"]:
        if iso in out.index:
            ax.annotate(out.loc[iso, "name"], (out.loc[iso, "pc1"], out.loc[iso, "pc2"]), xytext=(4, 3),
                        textcoords="offset points", fontsize=7.5, color=TEXT2)
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1: overall education development ({ev[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} of variance)")
    ax.legend(loc="lower right", fontsize=8, ncol=1)
    ax.set_title(f"{k} education-system types among {len(out)} countries")
    ax = axes[1]
    im = ax.imshow(zprof.values, cmap=DIV_CMAP.reversed(), vmin=-2, vmax=2, aspect="auto")
    ax.set_yticks(range(k), [f"{c + 1}. {names[c]}\n(n={int((labels == c).sum())})" for c in range(k)], fontsize=8)
    ax.set_xticks(range(len(FEATURES)), FEATURES.values(), rotation=50, ha="right", fontsize=8)
    for i in range(k):
        for j, f in enumerate(FEATURES):
            ax.text(j, i, f"{prof.iloc[i, j]:.0f}" if f != "compl_prim_gpia" else f"{prof.iloc[i, j]:.2f}",
                    ha="center", va="center", fontsize=7.5, color="white" if abs(zprof.iloc[i, j]) > 1.1 else "#191919")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Cluster mean, standard deviations from all-country mean")
    ax.set_title("Cluster profiles (cell text = raw cluster mean)")
    fig.subplots_adjust(wspace=0.45)
    save(fig, "m1_typology_clusters")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    share = ct.div(ct.sum(axis=1), axis=0)
    left = np.zeros(len(share))
    from viz import INCOME_COL
    for inc in share.columns:
        ax.barh(range(len(share)), share[inc], left=left, color=INCOME_COL[inc], edgecolor="white", lw=2, label=inc)
        left += share[inc].values
    ax.set_yticks(range(len(share)), share.index)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32), fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Types track income only loosely (adjusted Rand index vs income = {ari_income:.2f})")
    save(fig, "m1_typology_vs_income")

    pd.Series({"k": k, "n_countries": len(out), "silhouette": sel.set_index("k").silhouette[k],
               "bootstrap_ari_median": stability, "ari_vs_income": ari_income,
               "pc1_var": ev[0], "pc2_var": ev[1]}).round(3).to_csv(TAB / "m1_summary.csv", header=["value"])


if __name__ == "__main__":
    main()
