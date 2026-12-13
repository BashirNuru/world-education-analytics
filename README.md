# World Status of Education: a data analytics project

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Data: UNESCO UIS 2026](https://img.shields.io/badge/data-UNESCO%20UIS%20Nov%202026-success) ![Models: LightGBM · SHAP · conformal](https://img.shields.io/badge/models-LightGBM%20%C2%B7%20SHAP%20%C2%B7%20conformal-orange)

An end-to-end analysis of global education using the **latest UNESCO UIS data (November 2026 release)** together with World Bank socio-economic indicators. It covers 217 economies from 2000 to 2025: data engineering, exploratory analysis, four modelling tracks, and documented findings.

**Main questions**
1. Where does the world stand on school completion, out-of-school children, learning, equity and finance?
2. What types of education system exist, and do they differ from simple income groups?
3. What predicts completion across countries, and what is linked to change within a country?
4. What are learning levels in countries that do not measure them?
5. Where will completion be in 2030?

**Headline results** (details in [`docs/findings_report.md`](docs/findings_report.md))
- Lower-secondary completion rose from 58% (2000) to 76% (2025) worldwide, but it is 46% in Sub-Saharan Africa.
- 273 million children and youth are out of school. That number has not fallen since about 2010.
- The median gap between schooling and learning is 45 points. Counting the 93 countries without learning data drops the world share at minimum maths proficiency from 52% to 31%.
- Five distinct system types emerge, and they track income only loosely (ARI 0.31).
- On current trends, world lower-secondary completion reaches only about 79% by 2030 (80% interval 77-81%).

## Selected charts

| Completion trends by region | Out-of-school children |
|---|---|
| ![Completion trends](reports/figures/eda_03_completion_trends_by_region.png) | ![Out of school](reports/figures/eda_04_out_of_school_world.png) |
| **Education system typology (Model 1)** | **What drives completion: SHAP (Model 2)** |
| ![Typology](reports/figures/m1_typology_clusters.png) | ![SHAP drivers](reports/figures/m2_shap_drivers.png) |
| **Learning levels, observed and imputed (Model 3)** | **Completion forecast to 2030 (Model 4)** |
| ![Learning imputation](reports/figures/m3_learning_imputation.png) | ![Forecast 2030](reports/figures/m4_forecast_2030_regions.png) |

All 18 charts are in [`reports/figures/`](reports/figures/). The full narrative is in the [walkthrough notebook](notebooks/01_walkthrough.ipynb).

---

## Project structure

```
world-education-analytics/
├── README.md                  <- this file: overview, data dictionary, methods, findings
├── requirements.txt
├── data/
│   ├── raw/                   <- untouched source files (see data/raw/README.md)
│   │   ├── uis_2026_11/       <- UIS SDG.zip and OPRI.zip (Nov 2026 release; downloaded, not in git)
│   │   └── wdi/               <- World Bank WDI/WGI API pulls + country metadata
│   ├── interim/               <- curated UIS long table, regional aggregates, UIS region map
│   └── processed/             <- analysis-ready outputs
│       ├── panel_country_year.parquet / .csv   <- MAIN TABLE: 217 countries x 2000-2025 x 66 columns
│       ├── countries.csv                       <- region, income group, FCS flag
│       ├── data_dictionary.csv                 <- every column: source, code, label, coverage
│       ├── indicator_catalogue.csv             <- all 5,214 UIS indicators with coverage stats
│       ├── cleaning_log.csv                    <- every cleaning rule and the cells it touched
│       ├── m1_country_typology.csv             <- cluster membership per country
│       ├── m3_learning_estimates.csv           <- observed + imputed learning with intervals
│       └── m4_completion_forecast_2030.csv     <- country forecasts with intervals
├── src/
│   ├── config.py              <- paths, curated indicator list, labels
│   ├── s00_download_uis.py    <- download the UIS bulk zips (~100 MB)
│   ├── viz.py                 <- shared chart style (validated colour palette)
│   ├── s01_ingest_uis.py      <- read UIS zips -> interim
│   ├── s02_fetch_wdi.py       <- World Bank API -> data/raw/wdi
│   ├── s03_build_panel.py     <- clean + merge -> processed panel, dictionary, log
│   ├── s04_eda.py             <- exploratory figures and tables
│   ├── models/
│   │   ├── m1_typology.py              <- clustering
│   │   ├── m2_completion_drivers.py    <- LightGBM + SHAP, panel fixed effects
│   │   ├── m3_learning_imputation.py   <- ridge + CV+ conformal intervals
│   │   └── m4_forecast_2030.py         <- back-tested forecasts to 2030
│   └── run_all.py             <- runs the whole pipeline
├── notebooks/
│   └── 01_walkthrough.ipynb   <- narrative walkthrough with all results (executed)
├── reports/
│   ├── figures/               <- 18 PNG charts (eda_*, m1_* ... m4_*)
│   ├── tables/                <- CSV result tables for every step
│   └── walkthrough_notebook.html <- the notebook rendered to HTML
└── docs/
    ├── methodology.md         <- full methods, validation, assumptions, limitations
    └── findings_report.md     <- findings and recommendations
```

## How to reproduce

```bash
git clone https://github.com/BashirNuru/world-education-analytics.git
cd world-education-analytics
pip install -r requirements.txt
python -I src/run_all.py              # full pipeline, about 2 min plus downloads
python -I src/run_all.py --no-fetch   # reuse the cached World Bank files in data/raw/wdi
jupyter notebook notebooks/01_walkthrough.ipynb
```

The UNESCO UIS bulk files (about 100 MB) are not stored in the repository. `run_all.py` downloads them on the first run through [`src/s00_download_uis.py`](src/s00_download_uis.py); you can also run that script on its own. The World Bank indicator files are small and are committed in `data/raw/wdi/`, so `--no-fetch` reproduces the exact published results. All processed outputs, figures and tables are committed too, so you can browse the results without running anything.

Each step can also be run on its own, for example `python -I src/models/m3_learning_imputation.py`. Every step reads only from `data/` and writes only to `data/` and `reports/`. No API keys are needed.

## Data sources

| Source | Content | Licence |
|---|---|---|
| UNESCO Institute for Statistics, bulk release 2026-11 (SDG 4 + OPRI) | 5,214 education indicators, 240 countries, long format | CC BY-SA 3.0 IGO |
| World Bank World Development Indicators (API, updated 2026-11-11) | GDP, population, demography, infrastructure, poverty | CC BY 4.0 |
| World Bank Worldwide Governance Indicators (API, 2026-09-25) | Government effectiveness | CC BY 4.0 |

Why UIS rather than the World Bank's EdStats: EdStats re-publishes UIS data with a lag, and its June 2024 update mostly stops at 2019-2020. EdStats is still the place to get raw PISA scores (to 2018) if needed.

## Data dictionary (main panel)

Full version with coverage statistics: [`data/processed/data_dictionary.csv`](data/processed/data_dictionary.csv). Keys: `iso3` + `year`.

| Column | Description | Source code |
|---|---|---|
| `iso3`, `name`, `region`, `income`, `fragile` | Country identifiers, World Bank region and income group (FY2027), fragile/conflict-affected flag | WB metadata |
| `compl_prim`, `compl_lsec`, `compl_usec` | Completion rate, observed (%) | UIS CR.1 / CR.2 / CR.3 |
| `compl_*_mod` | Completion rate, UIS modelled annual estimate (%) | CR.MOD.1/2/3 |
| `compl_*_best` | Observed if available, else modelled | derived |
| `compl_*_q1`, `compl_*_q5`, `compl_*_wealth_gap` | Completion for poorest / richest quintile, and the gap (pp) | CR.x.Q1 / Q5 |
| `compl_prim_gpia`, `compl_lsec_gpia` | Adjusted gender parity index for completion | CR.x.GPIA |
| `oos_prim`, `oos_lsec`, `oos_usec` (+ `_mod`) | Out-of-school rate (%) | ROFST.x.CP / ROFST.MOD.x |
| `oos_count_1t3` | Out-of-school children, primary + secondary age (number) | OFST.1T3.CP |
| `mpl_math_prim`, `mpl_read_prim`, `mpl_math_lsec`, `mpl_read_lsec` | Share reaching minimum proficiency, SDG 4.1.1 (%) | MATH/READ.PRIMARY, .LOWERSEC |
| `edu_exp_gdp`, `edu_exp_govshare` | Government education spending, % of GDP and % of total government spending | XGDP.FSGOV, XGOVEXP.IMF |
| `exp_per_prim_gdppc`, `exp_per_prim_ppp` | Government spending per primary pupil (% of GDP per capita; constant PPP$) | XUNIT.* |
| `ptr_prim`, `ptr_lsec` | Pupil-teacher ratio (headcount) | PTRHC.1 / .2 |
| `qual_teach_prim` | Primary teachers with minimum required qualification (%) | QUTPIS6.1 |
| `preprim_participation` | Participation one year before primary entry age (%) | NERA.AGM1.CP |
| `ger_prim`, `ger_lsec`, `ger_usec`, `ger_tert` | Gross enrolment ratio (%) | GER.1/2/3, GER.5T8 |
| `repeat_prim` | Repetition rate, primary (%) | REPR.1.CP |
| `sle_1t3` | School life expectancy, primary + secondary (years) | SLE.1T3 |
| `lit_youth`, `lit_adult` | Literacy rate, 15-24 and 15+ (%) | LR.AG15T24 / LR.AG15T99 |
| `gdppc_ppp`, `log_gdppc` | GDP per capita, PPP constant 2021 $ (and its log) | NY.GDP.PCAP.PP.KD |
| `gdp_growth`, `population`, `log_pop`, `pop_0_14_share`, `urban_share`, `fertility`, `u5_mortality`, `life_exp`, `electricity_access`, `internet_users`, `poverty_215` | Socio-economic covariates | WDI (see `config.py`) |
| `harmonized_test_score` | Human Capital Index harmonized test score | HD.HCI.HLOS |
| `gov_effectiveness` | Government effectiveness estimate (-2.5 to 2.5) | WGI GOV_WGI_GE.EST |
| `learning_adjusted_lsec` | Lower-secondary completion x share at minimum maths proficiency | derived |

## Methodology (summary)

Full detail: [`docs/methodology.md`](docs/methodology.md).

- **Cleaning:** UIS magnitude flags handled (`NA` becomes missing, `NIL` stays a true zero). Implausible values removed with documented bounds. Rates clipped to 0-100. Territories without a World Bank classification dropped. Every rule is logged.
- **Aggregation:** regional and world averages are weighted by the population aged 0-14.
- **Model 1, typology:** k-means (k = 5, chosen by silhouette and GMM BIC) on 10 standardised system indicators. Bootstrap stability ARI 0.71.
- **Model 2, drivers:** LightGBM with country-grouped CV (R² 0.80, MAE 7.8 pp) explained with SHAP, plus a two-way fixed-effects panel model with 3-year lags and clustered standard errors.
- **Model 3, learning imputation:** ridge regression on the logit scale (CV MAE 8.3 pp against 20.6 pp for the baseline), with CV+ conformal intervals (90% interval covers 92% in nested tests).
- **Model 4, forecasts:** persistence, logit trend, damped trend and a global convergence model compared in back-tests from 2015 and 2020. The best method per level (MAE about 1 pp) is projected to 2030 with intervals from back-test errors.

## Findings (summary)

1. Completion is rising everywhere but slowly. Sub-Saharan Africa's lower-secondary completion today (46%) is below the world level of 2000.
2. Out-of-school numbers have plateaued at about 273 million.
3. Schooling is not learning: a median 45-point gap, and missing data makes learning look better than it is (31% against 52%).
4. Inequality is large: a 55-point wealth gap in lower-secondary completion in Sub-Saharan Africa. Gender gaps now run both ways.
5. 47% of countries spend less than 4% of GDP on education. Within countries, short-run spending increases are not clearly linked to later completion.
6. Repetition, demographic pressure and basic infrastructure (electricity) are the strongest predictors of completion across countries. Pupil-teacher ratio is the input most consistently linked to completion gains within countries.
7. The SDG 4 target of universal secondary completion by 2030 is out of reach on current trends: about 79% for lower secondary and 62% for upper secondary.

## Limitations

The analysis is observational, so no causal claims are made. Forecasts extend a smoothed UIS series. Learning imputation extrapolates to poorer countries than it was trained on. Latest-value snapshots mix years between countries. See the methodology document for details.

## Licence and attribution

Data: UNESCO Institute for Statistics (CC BY-SA 3.0 IGO) and the World Bank (CC BY 4.0). Derived data files in this repository carry the same terms. Please cite the original sources when reusing them.

Author: [Bashir Nuru](https://github.com/BashirNuru)
