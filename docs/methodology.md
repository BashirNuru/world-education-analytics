# Methodology

This document explains how the data were assembled and cleaned, how each model works, how it was validated, and where its limits are. Numbers quoted here come from `reports/tables/`.

## 1. Data sources and why

| Source | What it gives | Why this one |
|---|---|---|
| UNESCO UIS bulk release, Nov 2026 (SDG 4 + OPRI) | Completion, out-of-school, learning (SDG 4.1.1), spending, teachers, enrolment, literacy | UIS is the custodian of SDG 4 data. The World Bank's EdStats re-publishes UIS series with a lag (its data mostly stops at 2019-2020), so UIS gives five more years. |
| World Bank WDI (API, updated 2026-11-11) | GDP per capita (PPP), population, age structure, urbanisation, fertility, child mortality, electricity, internet, poverty, Harmonized Test Scores | Standard socio-economic covariates with near-complete coverage. |
| World Bank WGI (API, 2026-09-25) | Government effectiveness | Proxy for state capacity. |

PISA is not in the UIS release. The SDG 4.1.1 minimum-proficiency indicators used in Model 3 are UIS's harmonised series built from PISA, TIMSS, PIRLS, PASEC, ERCE, SEA-PLM and national assessments, so they cover more countries (about 105 for lower secondary) than PISA alone (about 80).

## 2. Data preparation (`src/s01` to `s03`)

1. **Ingest.** Read the national data files straight from the UIS zips. Keep 39 curated indicators (listed in `src/config.py`) and build a catalogue of **all 5,214** indicators with coverage statistics (`data/processed/indicator_catalogue.csv`), so anyone can pick further indicators.
2. **Covariates.** Pull 12 WDI indicators and 1 WGI indicator from the API. WGI returns empty ISO codes, so it is matched through country names (only small territories fail to match).
3. **Country frame.** 217 World Bank economies. Region and income group come from World Bank metadata (FY2027 classification), with UIS's WB groupings as a fallback. 26 territories with no World Bank classification are dropped. Note that the World Bank's 2025 regional change put Afghanistan and Pakistan in "Middle East, North Africa, Afghanistan & Pakistan" (labelled *Middle East & North Africa* here).
4. **Cleaning rules** (every one is logged with counts in `cleaning_log.csv`):
   - `MAGNITUDE = NA` ("not applicable") becomes missing. `MAGNITUDE = NIL` is kept as a true zero.
   - A zero in a strictly positive indicator (pupil-teacher ratio, spending, enrolment) becomes missing unless it is flagged NIL.
   - Values beyond plausibility bounds become missing: pupil-teacher ratio over 150, spending over 20% of GDP or over 50% of the budget, per-pupil spending over 200% of GDP per capita, enrolment ratios over 200% (tertiary over 150%). This removed 31 cells, such as a lower-secondary pupil-teacher ratio of 2,196.
   - Rates are clipped to 0-100.
   - The UIS `QUALIFIER` (national or UIS estimate) is kept, and the share of estimated values per indicator is in the data dictionary.
5. **Panel.** A balanced skeleton of 217 countries x 2000-2025 (5,642 rows, 66 columns). It is left-joined, so missing stays missing. Derived columns:
   - `compl_*_best` uses observed completion (CR.x) where it exists and the UIS modelled estimate (CR.MOD.x) otherwise.
   - `*_wealth_gap` is richest-quintile minus poorest-quintile completion.
   - `log_gdppc`.
   - `learning_adjusted_lsec` is completion x the share reaching minimum proficiency.
6. **Aggregation.** Regional and world averages are weighted by the **population aged 0-14** (WDI), as a proxy for school-age population. Weighting by total population overstates the world average by about 6 points, because the countries with the most children have the lowest completion.

## 3. Exploratory analysis (`src/s04_eda.py`)

The EDA produces nine figures: coverage by year and by income group, completion trends by region, world out-of-school totals (official UIS SDG aggregates), completion against income, schooling against learning, wealth gaps, spending against the Incheon benchmarks (4-6% of GDP, 15-20% of the budget), a Spearman correlation matrix, and gender parity. "Latest value" means the most recent non-missing year within a window (since 2015 or 2018, stated on each chart).

## 4. Models

### Model 1: Country typology (`m1_typology.py`)
- **Features:** 10 education-system indicators (completion at three levels, out-of-school rate, pre-primary participation, tertiary enrolment, repetition, pupil-teacher ratio, spending as % of GDP, gender parity). GDP is excluded on purpose, so income can be used to test whether the types add information beyond income.
- **Sample:** 176 countries with at least 70% of features observed. The remaining 79 cells (4.5%) were filled with IterativeImputer (Bayesian ridge) and then standardised.
- **Choice of k:** k-means for k = 2-8. Silhouette scores are highest at k = 2-3, but those splits only separate rich from poor. Among k = 4-6, k = 5 has the best silhouette (0.37) and the lowest Gaussian-mixture BIC across all k, so k = 5 was chosen.
- **Stability:** across 200 bootstrap re-fits, the median adjusted Rand index against the full-sample solution is 0.71, which is good stability.
- **Naming:** each cluster is named by ordered rules on its mean profile (the binding constraint). The ARI against income group is 0.31, so the types overlap with income but are not the same thing.

### Model 2: Drivers of lower-secondary completion (`m2_completion_drivers.py`)
- **A. Predictive.** The target is **observed** completion (CR.2), not the modelled series, to avoid fitting a model's output. There are 1,719 country-years from 167 countries and 15 features. Slow-moving inputs (spending, pupil-teacher ratio, pre-primary participation, repetition, poverty, WGI) are carried forward up to 3 years. LightGBM was trained with **GroupKFold by country**, so every score is for unseen countries.
  - LightGBM: MAE 7.8 pp, R² 0.80
  - Ridge: MAE 8.3 pp, R² 0.80
  - GDP only: MAE 12.5 pp, R² 0.65
  - SHAP TreeExplainer explains the full-data model.
- **B. Within-country.** A two-way fixed-effects model (PanelOLS, country and year effects) of completion (best available) on covariates lagged 3 years. It uses 1,889 observations from 146 countries, with standard errors clustered by country. A version without GDP is in `m2_fixed_effects.csv`.
- **Reading the results:** SHAP shows *what the model uses*. When features are correlated, credit is shared among them: young-population share, fertility, child mortality and GDP all proxy demographic and economic development. Fixed-effects coefficients are within-country associations that remove time-invariant confounders. They are **not causal**: reverse causality and time-varying confounders remain.

### Model 3: Learning-outcome imputation (`m3_learning_imputation.py`)
- **Target:** share of students reaching minimum maths proficiency at the end of lower secondary (UIS MATH.LOWERSEC), latest value since 2015. 105 countries have it, and 93 countries with enough covariates do not.
- **Features:** 16 socio-economic and education variables plus region dummies. Other learning-assessment data (such as the Harmonized Test Score) are excluded to keep the estimate independent of the same assessments.
- **Modelling:** the target is modelled on the logit scale, so estimates stay between 0 and 100. Ridge, random forest and gradient boosting were compared with 10-fold CV repeated 5 times. Ridge won: MAE 8.3 pp against 20.6 pp for predicting the mean.
- **Uncertainty:** **CV+ conformal intervals** (Barber, Candès, Ramdas & Tibshirani, 2021). Coverage was checked in 20 nested hold-out repeats: the 80% interval covered 84% and the 90% interval covered 92%. The median width of the 90% interval is 44 pp.
- **Caveat (distribution shift):** countries without data are poorer than countries with data, which is extrapolation. Conformal coverage is guaranteed only under exchangeability, so the intervals for the poorest countries are best read as *lower bounds* on uncertainty. Residual quantiles by income group (`m3_mondrian_residuals.csv`) show the model is least reliable for lower-middle-income countries.

### Model 4: Forecasts to 2030 (`m4_forecast_2030.py`)
- **Series:** UIS modelled completion (CR.MOD), annual for 2000-2025, about 160 countries per level.
- **Candidate methods,** all on the logit scale:
  - persistence
  - a per-country linear logit trend over the last 10 years
  - a damped logit trend (φ = 0.9)
  - a global LightGBM "convergence" model that predicts the 5-year change from the current level, the past 5- and 10-year changes, and covariates
- **Back-test:** forecasts from origins 2015 and 2020 were scored against the actual values 5 years later. Each model used only data available at its origin.
  - Primary: logit trend or convergence, MAE 0.72 pp
  - Lower secondary: convergence, MAE 1.06 pp
  - Upper secondary: damped trend, MAE 1.20 pp
  - Persistence: 2.3-3.3 pp
- **Intervals:** country intervals come from the 5th-95th percentiles of back-test errors on the logit scale. Regional intervals average the country bounds, which assumes errors are perfectly correlated, so they are conservative.
- **Caveat:** the back-test checks how well we forecast *the UIS model's own path*. The UIS series is itself smoothed, so real-world uncertainty is larger.

## 5. Reproducibility
- `python -I src/run_all.py` rebuilds everything. Add `--no-fetch` to reuse the cached World Bank files. A full run takes about 2 minutes on 4 CPU cores.
- All randomness is seeded (`SEED = 42` in `config.py`).
- Package versions used: pandas 3.0, scikit-learn 1.10, LightGBM 4.7, SHAP 0.54, linearmodels 7.1, matplotlib 3.11 (see `requirements.txt`).
