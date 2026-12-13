"""Step 3 - Clean the data and build the analysis panel.

Outputs (data/processed/):
  countries.csv              one row per economy: ISO3, name, WB region, income group, lending, FCS flag
  panel_country_year.parquet country x year (2000-2025) wide panel, UIS + WDI
  panel_country_year.csv     same, CSV for spreadsheet users
  data_dictionary.csv        every panel column: source code, label, unit, coverage
  cleaning_log.csv           every rule applied and how many cells it touched
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from config import (INTERIM, PROCESSED, RAW_WDI, UIS_INDICATORS, WDI_INDICATORS, WGI_INDICATORS,
                    YEAR_MAX, YEAR_MIN, LABELS)

log = []


def note(rule: str, var: str, n: int) -> None:
    log.append({"rule": rule, "variable": var, "cells_affected": int(n)})


PCT_VARS = [v for v in UIS_INDICATORS.values()
            if v.startswith(("compl_", "oos_", "mpl_", "lit_", "qual_", "preprim", "repeat"))
            and not v.endswith("gpia") and v != "oos_count_1t3"]


def clean_uis(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    # 1. MAGNITUDE 'NA' = category not applicable -> missing; 'NIL' = a true zero -> keep 0.
    m = d.magnitude.eq("NA")
    note("MAGNITUDE=NA (not applicable) set to missing", "all", m.sum())
    d.loc[m, "value"] = np.nan
    # 2. Structural zeros that cannot be real (ratio/spending/enrolment == 0 without NIL flag)
    nonzero_vars = ["ptr_prim", "ptr_lsec", "edu_exp_gdp", "edu_exp_govshare", "exp_per_prim_gdppc",
                    "exp_per_prim_ppp", "ger_prim", "ger_lsec", "ger_usec", "sle_1t3"]
    m = d["var"].isin(nonzero_vars) & d.value.eq(0) & d.magnitude.ne("NIL")
    note("Zero in strictly-positive indicator set to missing", ",".join(nonzero_vars), m.sum())
    d.loc[m, "value"] = np.nan
    # 3. Implausible magnitudes (data-entry / unit errors)
    bounds = {"ptr_prim": 150, "ptr_lsec": 150, "edu_exp_gdp": 20, "edu_exp_govshare": 50,
              "exp_per_prim_gdppc": 200, "ger_prim": 200, "ger_lsec": 200, "ger_usec": 200, "ger_tert": 150}
    for v, ub in bounds.items():
        m = d["var"].eq(v) & (d.value > ub)
        note(f"Value above plausibility bound {ub} set to missing", v, m.sum())
        d.loc[m, "value"] = np.nan
    # 4. Percentages clipped to [0, 100]
    m = d["var"].isin(PCT_VARS) & ((d.value < 0) | (d.value > 100))
    note("Percentage outside [0,100] clipped", "rate indicators", m.sum())
    d.loc[d["var"].isin(PCT_VARS), "value"] = d.loc[d["var"].isin(PCT_VARS), "value"].clip(0, 100)
    d["estimated"] = d.qualifier.isin(["NAT_EST", "UIS_EST"])
    return d.dropna(subset=["value"])


def load_wdi() -> pd.DataFrame:
    frames = []
    for code, name in {**WDI_INDICATORS, **WGI_INDICATORS}.items():
        f = RAW_WDI / f"{code}.csv"
        w = pd.read_csv(f, usecols=["iso3", "year", "value"]).dropna()
        frames.append(w.assign(var=name))
    w = pd.concat(frames).pivot_table(index=["iso3", "year"], columns="var", values="value").reset_index()
    return w


def main() -> None:
    raw = pd.read_parquet(INTERIM / "uis_long.parquet")
    uis = clean_uis(raw)
    est_share = uis.groupby("var").estimated.mean().rename("share_estimated")
    wide = uis.pivot_table(index=["country_id", "year"], columns="var", values="value").reset_index()
    wide = wide.rename(columns={"country_id": "iso3"})

    # ---- country table: WDI metadata preferred, UIS regions as fallback
    cm = pd.read_csv(RAW_WDI / "country_metadata.csv")
    cm = cm[cm.wb_region.ne("Aggregates")]
    ur = pd.read_csv(INTERIM / "uis_regions.csv").rename(
        columns={"COUNTRY_ID": "iso3", "COUNTRY_NAME_EN": "uis_name", "region": "uis_region", "income": "uis_income"})
    c = ur.merge(cm, on="iso3", how="outer")
    c["name"] = c.name.fillna(c.uis_name)
    c["region"] = c.wb_region.str.strip().fillna(c.uis_region).replace(
        {"Middle East, North Africa, Afghanistan & Pakistan": "Middle East & North Africa"})
    c["income"] = c.wb_income.str.strip().where(c.wb_income.ne("Not classified")).fillna(c.uis_income)
    c["fragile"] = c.fragile.fillna(False).astype(bool)
    c = c[["iso3", "name", "region", "income", "lending", "fragile", "lat", "lon"]]
    c = c[c.region.notna()]  # drop territories with no WB classification
    c.to_csv(PROCESSED / "countries.csv", index=False)
    note("Territories without World Bank region dropped", "country", len(ur) - ur.iso3.isin(c.iso3).sum())

    # ---- panel skeleton = every country x every year
    idx = pd.MultiIndex.from_product([c.iso3, range(YEAR_MIN, YEAR_MAX + 1)], names=["iso3", "year"])
    panel = pd.DataFrame(index=idx).reset_index()
    panel = panel.merge(wide, on=["iso3", "year"], how="left").merge(load_wdi(), on=["iso3", "year"], how="left")
    panel = panel.merge(c[["iso3", "name", "region", "income", "fragile"]], on="iso3", how="left")

    # ---- derived variables
    panel["log_gdppc"] = np.log(panel.gdppc_ppp)
    panel["log_pop"] = np.log(panel.population)
    # Wealth gap in completion (richest - poorest quintile), percentage points
    panel["compl_lsec_wealth_gap"] = panel.compl_lsec_q5 - panel.compl_lsec_q1
    panel["compl_prim_wealth_gap"] = panel.compl_prim_q5 - panel.compl_prim_q1
    # Best-available completion: survey/admin value if present, else UIS modelled estimate
    for lvl in ("prim", "lsec", "usec"):
        panel[f"compl_{lvl}_best"] = panel[f"compl_{lvl}"].fillna(panel[f"compl_{lvl}_mod"])
    # Learning-poverty style composite: share NOT reaching min. proficiency x completion
    panel["learning_adjusted_lsec"] = panel.compl_lsec_best * panel.mpl_math_lsec / 100

    front = ["iso3", "name", "region", "income", "fragile", "year"]
    panel = panel[front + sorted(c for c in panel.columns if c not in front)]
    panel.to_parquet(PROCESSED / "panel_country_year.parquet", index=False)
    panel.to_csv(PROCESSED / "panel_country_year.csv", index=False)

    # ---- data dictionary
    rev = {**{v: ("UIS", k) for k, v in UIS_INDICATORS.items()},
           **{v: ("WDI", k) for k, v in WDI_INDICATORS.items()},
           **{v: ("WGI", k) for k, v in WGI_INDICATORS.items()}}
    lab = pd.read_csv(PROCESSED / "indicator_catalogue.csv").set_index("INDICATOR_ID").INDICATOR_LABEL_EN
    derived = {
        "log_gdppc": "Natural log of GDP per capita, PPP", "log_pop": "Natural log of population",
        "compl_lsec_wealth_gap": "Lower-sec completion, richest minus poorest quintile (pp)",
        "compl_prim_wealth_gap": "Primary completion, richest minus poorest quintile (pp)",
        "compl_prim_best": "Primary completion: observed (CR.1) else UIS modelled (CR.MOD.1)",
        "compl_lsec_best": "Lower-sec completion: observed (CR.2) else UIS modelled (CR.MOD.2)",
        "compl_usec_best": "Upper-sec completion: observed (CR.3) else UIS modelled (CR.MOD.3)",
        "learning_adjusted_lsec": "Completion (lower-sec) x share reaching min. maths proficiency",
    }
    rows = []
    recent = panel[panel.year >= 2018]
    for col in panel.columns:
        src, code = rev.get(col, ("derived" if col in derived else "metadata", ""))
        label = lab.get(code, LABELS.get(col, derived.get(col, col))) if src == "UIS" else LABELS.get(col, derived.get(col, col))
        is_num = pd.api.types.is_numeric_dtype(panel[col]) and col not in ("year",)
        rows.append({
            "column": col, "source": src, "source_code": code, "description": label,
            "dtype": str(panel[col].dtype),
            "fill_rate_2000_2025": round(panel[col].notna().mean(), 3),
            "countries_with_data_2018plus": int(recent.loc[recent[col].notna(), "iso3"].nunique()),
            "share_estimated": round(est_share.get(col, np.nan), 3) if src == "UIS" else np.nan,
            "min": panel[col].min() if is_num else None, "max": panel[col].max() if is_num else None,
        })
    pd.DataFrame(rows).to_csv(PROCESSED / "data_dictionary.csv", index=False)
    pd.DataFrame(log).to_csv(PROCESSED / "cleaning_log.csv", index=False)
    print(panel.shape, "countries", panel.iso3.nunique())
    print(pd.DataFrame(log).to_string())


if __name__ == "__main__":
    main()
