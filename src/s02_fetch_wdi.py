"""Step 2 - Pull socio-economic covariates from the World Bank API.

Writes one raw JSON-derived CSV per indicator to data/raw/wdi/ (kept as the
untouched download, with the API's lastupdated date) and a country metadata
file. Re-running overwrites with the latest API values.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

from config import RAW_WDI, WDI_INDICATORS, WGI_INDICATORS, YEAR_MIN, YEAR_MAX

API = "https://api.worldbank.org/v2"


def get(url: str):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            print("retry", attempt, e)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(url)


def fetch(code: str, source: int | None = None) -> pd.DataFrame:
    src = f"&source={source}" if source else ""
    url = f"{API}/country/all/indicator/{code}?format=json&per_page=20000&date={YEAR_MIN - 5}:{YEAR_MAX}{src}"
    meta, rows = get(url)
    df = pd.DataFrame(
        {"iso3": r["countryiso3code"], "country_name": r["country"]["value"], "year": int(r["date"]), "value": r["value"]} for r in rows or []
    )
    df["indicator"] = code
    df["lastupdated"] = meta.get("lastupdated")
    return df


def main() -> None:
    skip_wdi = "--wgi-only" in sys.argv
    for code in ([] if skip_wdi else WDI_INDICATORS):
        df = fetch(code)
        df.to_csv(RAW_WDI / f"{code}.csv", index=False)
        print(code, len(df), df.value.notna().sum())
    for code in WGI_INDICATORS:
        df = fetch(code, source=3)
        # The WGI source returns empty ISO codes: map them through country names.
        cm = pd.DataFrame(
            {"iso3": r["id"], "name": r["name"]} for r in get(f"{API}/country?format=json&per_page=400")[1]
        )
        name2iso = dict(zip(cm.name, cm.iso3))
        df["iso3"] = df.iso3.where(df.iso3.astype(bool), df.country_name.map(name2iso))
        print("WGI rows without ISO match:", df.iso3.isna().sum(), sorted(df[df.iso3.isna()].country_name.unique())[:15])
        df.to_csv(RAW_WDI / f"{code}.csv", index=False)
        print(code, len(df), df.value.notna().sum())
    meta, rows = get(f"{API}/country?format=json&per_page=400")
    cm = pd.DataFrame(
        {
            "iso3": r["id"],
            "name": r["name"],
            "wb_region": r["region"]["value"],
            "wb_income": r["incomeLevel"]["value"],
            "lending": r["lendingType"]["value"],
            "lon": r["longitude"],
            "lat": r["latitude"],
        }
        for r in rows
    )
    cm.to_csv(RAW_WDI / "country_metadata.csv", index=False)
    print("countries", len(cm), (cm.wb_region != "Aggregates").sum())


if __name__ == "__main__":
    main()
