# World Status of Education: findings

*Data: UNESCO UIS, November 2026 release, plus World Bank WDI/WGI. Coverage: 217 economies, 2000-2025. Figures are in `reports/figures/` and methods in `docs/methodology.md`.*

## Executive summary

1. **More children finish school, but progress is slow and uneven.** Since 2000, world completion rose from 76% to 87% in primary, 58% to 76% in lower secondary, and 33% to 57% in upper secondary. In Sub-Saharan Africa, 46% of young people complete lower secondary and 28% complete upper secondary.
2. **The number of children out of school has stopped falling.** There were 391 million out of school in 2000, 283 million in 2010, and **273 million in 2025**. The number has risen slightly since 2017, because population growth cancels out the falling rates.
3. **Schooling is not learning.** In the 97 countries with both measures, the median gap between lower-secondary completion and the share of students reaching minimum maths proficiency is **45 percentage points**.
4. **Missing data hides the problem.** Weighted by child population, countries that measure learning average 52% reaching minimum maths proficiency. When we add model estimates for the 93 countries that do not measure it, the average falls to **31%**.
5. **On current trends, the 2030 goal of universal completion will be missed by a wide margin.** Projected world completion for 2030 is 89% for primary, 79% for lower secondary and 62% for upper secondary. Only 66 of 160 countries are projected to reach 95% lower-secondary completion, and 29 will stay below 50%.

## 1. Data landscape

- Coverage is thin and arrives late (fig `eda_01`). Learning outcomes and per-pupil spending are the sparsest series.
- **Missing data depends on income** (fig `eda_02`). Only 4% of low-income countries have lower-secondary learning data since 2018, against 62% of high-income countries. The pattern reverses for household-survey equity data: only 12% of high-income countries have wealth-gap figures. Averages computed only from available data are biased, which is why Model 3 exists.

## 2. Access and completion

- Completion rose in every region (fig `eda_03`). South Asia gained the most in lower secondary, from about 52% to about 89% (child-weighted).
- **Sub-Saharan Africa is the largest gap.** Its lower-secondary completion today (46%) is below where the world was in 2000 (58%).
- **Out-of-school numbers stalled** (fig `eda_04`). Most of the 273 million are of upper-secondary age.

## 3. Equity

- **Wealth** (fig `eda_06`): in Sub-Saharan Africa, the median lower-secondary completion rate is 11% for the poorest fifth and 66% for the richest, a 55-point gap. The gap is 39 points in the Middle East & North Africa, 29 in East Asia & Pacific and 4 in Europe & Central Asia.
- **Gender** (fig `eda_09`): gaps now run both ways. In lower-secondary completion, girls are behind (adjusted parity index below 0.97) in 18% of countries, mostly in West and Central Africa, plus Afghanistan, Pakistan and Yemen. Boys are behind (index above 1.03) in 34%, especially in East Asia & Pacific, Latin America & the Caribbean, and Southern and Eastern Africa.

## 4. Finance

- **47% of countries** spend less than 4% of GDP on education (fig `eda_07`). The median for low-income countries is about 2.8% of GDP.
- Within countries, spending as a share of GDP has a weak link to later completion (Model 2B). This does not mean money doesn't matter. It means *more spending as a share of GDP* is not, on its own, followed by measurable completion gains within 3 years.

## 5. Model results

### Model 1: Five types of education system (figs `m1_typology_*`)
| Type | n | What it looks like | Examples |
|---|---|---|---|
| Out-of-school crisis | 8 | 36% of primary-age children out of school, 27% lower-secondary completion, pupil-teacher ratio of 66 | Afghanistan, Chad, Niger, Mali, South Sudan, CAR |
| Enrolled but stuck | 6 | Children enrol (11% out of school) but 19% repeat a grade and only 33% complete lower secondary | Burundi, Madagascar, Malawi, Rwanda, Uganda, Haiti |
| Primary reached, secondary bottleneck | 40 | 77% primary completion, 51% lower secondary | Nigeria, Pakistan, Ethiopia, Bangladesh, Kenya, Guatemala |
| Upper-secondary gap | 23 | 81% lower secondary but 55% upper secondary, despite the highest spending (6.5% of GDP) | Egypt, Morocco, South Africa, Nepal, Sri Lanka |
| Near-universal, high attainment | 99 | 95% or more complete lower secondary, 67% tertiary enrolment | Most upper-middle and high-income countries |

**Why this matters:** each type needs a different policy. Building schools and hiring teachers fits the first type. Reducing repetition and improving early-grade quality fits the second. Transition to secondary fits the third, and upper-secondary relevance and retention fits the fourth. The types match income only loosely (ARI 0.31). For example, 9 low-income countries are already in the "secondary bottleneck" group, and 13 lower-middle-income countries are in the "upper-secondary gap" group.

### Model 2: What predicts completion (figs `m2_*`)
- With 15 country-level inputs, we predict a new country's lower-secondary completion within **7.8 points** on average (R² 0.80). GDP alone gets within 12.5 points.
- The strongest predictors (SHAP) are **share of the population under 15** (demographic pressure), **primary repetition**, and **access to electricity**. Then come GDP, fertility and urbanisation. Repetition is the main lever that education policy controls directly. High repetition predicts much lower completion, which matches the "Enrolled but stuck" type.
- **Within countries** (fixed effects, 146 countries): a 3-year-lagged **lower pupil-teacher ratio** (-0.6 pp per within-country SD) and **urbanisation** (+1.4 pp) are the only significant associations. Year effects explain most of the change over time, meaning steady global progress. Spending, GDP and governance have no significant short-run link once country and year effects are removed. That is an honest null result, not evidence of no effect.

### Model 3: Learning in countries that do not measure it (fig `m3_learning_imputation`)
- Out-of-sample error is 8.3 points, and the conformal intervals hold their stated coverage (92% for the 90% interval).
- The estimates are low for the most populous countries without data: Nigeria about 2% (90% interval 1-7%), Pakistan about 4% (2-11%), Ethiopia about 5% (2-12%), DR Congo about 1%, Bangladesh about 17% (7-36%), India about 29% (13-54%).
- **Taken together:** with all countries included, fewer than one in three adolescents worldwide reaches minimum maths proficiency, compared with about half if we only count countries that measure it. Treat individual estimates with caution (see the distribution-shift caveat in the methodology). The direction and size of the bias are robust.

### Model 4: 2030 projections (figs `m4_*`)
| Level | World 2025 | World 2030 (80% interval) | Sub-Saharan Africa 2030 |
|---|---|---|---|
| Primary | 87% | 89% (88-90) | 72% |
| Lower secondary | 76% | 79% (77-81) | 50% |
| Upper secondary | 59% | 62% (61-64) | 30% |

- The forecasts are accurate in back-tests (5-year error about 1 point, against 2-3 points for "no change").
- Countries projected lowest for lower secondary in 2030 are the Central African Republic and South Sudan (about 15%), Guinea-Bissau (18%), and Chad, Mozambique, Liberia and Somalia (23-25%).

## 6. Recommendations

1. **Target repetition and early-grade quality** in the "Enrolled but stuck" and "secondary bottleneck" countries. Repetition is the strongest education-system predictor of low completion.
2. **Fund learning assessments in low-income countries.** Without them, the world's learning picture is overstated by about 20 points.
3. **Prioritise the 8 "Out-of-school crisis" countries** for access investments (classrooms, teachers, conflict-sensitive delivery). Pupil-teacher ratio is the input most consistently linked to gains within countries.
4. **Track equity, not just averages.** The 55-point wealth gap in Sub-Saharan Africa means national averages hide where the problem is.

## 7. Limitations
- All models describe associations. None of them identifies causal effects.
- Completion forecasts extend the UIS modelled series, which is smoothed, so real uncertainty is wider than shown.
- Model 3 extrapolates to poorer countries than it was trained on.
- Latest-value snapshots mix years (2015-2025) between countries.
- Region labels follow the World Bank's 2025 classification, so Pakistan and Afghanistan are in the Middle East & North Africa group.
