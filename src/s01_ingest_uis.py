"""Step 1 - Ingest the UNESCO UIS bulk release (Nov 2026).

Reads the SDG4 and OPRI archives straight from the zip files (no extraction),
and writes:
  data/interim/uis_long.parquet        curated indicators, long format, with
                                       MAGNITUDE / QUALIFIER quality flags
  data/interim/uis_regional.parquet    official UIS world/regional aggregates (out-of-school, learning)
  data/interim/uis_countries.csv       country codes and names
  data/interim/uis_regions.csv         country -> World Bank region & income group
  data/processed/indicator_catalogue.csv  ALL indicators with coverage stats
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

from config import INTERIM, PROCESSED, RAW_UIS, UIS_INDICATORS, YEAR_MIN


def read_member(zf: zipfile.ZipFile, suffix: str, **kw) -> pd.DataFrame:
    name = next(n for n in zf.namelist() if n.endswith(suffix))
    with zf.open(name) as fh:
        return pd.read_csv(fh, encoding="utf-8-sig", **kw)


def main() -> None:
    frames, labels, catalogue = [], [], []
    countries = regions = None
    regional = []
    for ds in ("SDG", "OPRI"):
        zf = zipfile.ZipFile(RAW_UIS / f"{ds}.zip")
        lab = read_member(zf, f"{ds}_LABEL.csv")
        lab["INDICATOR_LABEL_EN"] = lab["INDICATOR_LABEL_EN"].str.strip()
        lab["dataset"] = ds
        labels.append(lab)
        data = read_member(
            zf,
            f"{ds}_DATA_NATIONAL.csv",
            dtype={"INDICATOR_ID": str, "COUNTRY_ID": str, "MAGNITUDE": str, "QUALIFIER": str},
            keep_default_na=False,
            na_values={"VALUE": [""]},
        )
        data["dataset"] = ds
        # coverage catalogue across all indicators
        cov = (
            data.groupby("INDICATOR_ID")
            .agg(n_obs=("VALUE", "size"), n_countries=("COUNTRY_ID", "nunique"),
                 first_year=("YEAR", "min"), last_year=("YEAR", "max"))
            .reset_index()
        )
        recent = data[data.YEAR >= 2018].groupby("INDICATOR_ID").COUNTRY_ID.nunique()
        cov["n_countries_2018plus"] = cov.INDICATOR_ID.map(recent).fillna(0).astype(int)
        cov["dataset"] = ds
        catalogue.append(cov)
        frames.append(data[data.INDICATOR_ID.isin(UIS_INDICATORS)])
        # Official UIS regional aggregates for a few headline series (world / WB regions)
        reg_codes = {"OFST.1.CP", "OFST.2.CP", "OFST.3.CP", "MATH.LOWERSEC", "READ.LOWERSEC"}
        name = next(n for n in zf.namelist() if n.endswith(f"{ds}_DATA_REGIONAL.csv"))
        with zf.open(name) as fh:
            rg = pd.read_csv(fh, usecols=[0, 1, 2, 3], dtype={0: str})
        rg.columns = [c.lower() for c in rg.columns]
        rg = rg[rg.indicator_id.isin(reg_codes) & rg.region_id.str.match(r"^(SDG: World|WB: )")]
        regional.append(rg)
        if countries is None:
            countries = read_member(zf, f"{ds}_COUNTRY.csv")
            regions = read_member(zf, f"{ds}_REGION.csv")
        print(ds, "rows", len(data), "indicators", data.INDICATOR_ID.nunique())

    labels = pd.concat(labels).drop_duplicates("INDICATOR_ID")
    cat = pd.concat(catalogue).merge(labels[["INDICATOR_ID", "INDICATOR_LABEL_EN"]], on="INDICATOR_ID", how="left")
    cat["selected_as"] = cat.INDICATOR_ID.map(UIS_INDICATORS)
    cat = cat.sort_values(["dataset", "n_countries_2018plus"], ascending=[True, False])
    cat.to_csv(PROCESSED / "indicator_catalogue.csv", index=False)

    long = pd.concat(frames, ignore_index=True)
    # Same indicator can appear in both archives: keep SDG copy.
    long = long.sort_values("dataset", ascending=False).drop_duplicates(["INDICATOR_ID", "COUNTRY_ID", "YEAR"])
    long["var"] = long.INDICATOR_ID.map(UIS_INDICATORS)
    long = long[long.YEAR >= YEAR_MIN - 5]
    long = long.rename(columns=str.lower)
    long.to_parquet(INTERIM / "uis_long.parquet", index=False)
    missing = set(UIS_INDICATORS) - set(long.indicator_id)
    print("curated rows", len(long), "| indicators missing from release:", missing or "none")

    pd.concat(regional).drop_duplicates().to_parquet(INTERIM / "uis_regional.parquet", index=False)
    countries.to_csv(INTERIM / "uis_countries.csv", index=False)
    wb = regions[regions.REGION_ID.str.startswith("WB: ")].copy()
    wb["REGION_ID"] = wb.REGION_ID.str.replace("WB: ", "", regex=False)
    # The seven World Bank geographic regions (MENA's label changed in 2025, so match by prefix)
    region_prefixes = (
        "East Asia & Pacific", "Europe & Central Asia", "Latin America & Caribbean",
        "Middle East & North Africa", "North America", "South Asia", "Sub-Saharan Africa",
    )
    is_region = wb.REGION_ID.str.startswith(region_prefixes) & ~wb.REGION_ID.str.contains(r"\(")
    reg = wb[is_region].copy()
    reg.loc[reg.REGION_ID.str.startswith("Middle East"), "REGION_ID"] = "Middle East & North Africa"
    inc = wb[wb.REGION_ID.str.contains(r"^(?:Low|Lower middle|Upper middle|High) income")]
    inc = inc.assign(income=inc.REGION_ID.str.replace(r" \(.*\)", "", regex=True))
    out = (countries.merge(reg[["COUNTRY_ID", "REGION_ID"]].rename(columns={"REGION_ID": "region"}), on="COUNTRY_ID", how="left")
           .merge(inc[["COUNTRY_ID", "income"]], on="COUNTRY_ID", how="left"))
    fcs = wb[wb.REGION_ID.str.startswith("Fragile and conflict")].COUNTRY_ID
    out["fragile"] = out.COUNTRY_ID.isin(fcs)
    out.to_csv(INTERIM / "uis_regions.csv", index=False)
    print(out.region.value_counts(dropna=False).to_string())
    print(out.income.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
