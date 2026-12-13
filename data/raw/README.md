# Raw data (do not edit)

| Folder | Source | Retrieved | Notes |
|---|---|---|---|
| `uis_2026_11/SDG.zip` (downloaded, not in git) | UNESCO Institute for Statistics bulk download, SDG 4 dataset, release 2026-11 (extracted 2026-10-22) | 13 Dec 2026 | 3,184 indicators, 240 countries, long format `INDICATOR_ID, COUNTRY_ID, YEAR, VALUE, MAGNITUDE, QUALIFIER` |
| `uis_2026_11/OPRI.zip` (downloaded, not in git) | UIS bulk download, Other Policy Relevant Indicators, release 2026-11 | 13 Dec 2026 | 2,030 indicators (enrolment, teachers, repetition, school life expectancy) |
| `wdi/*.csv` | World Bank API v2 (`api.worldbank.org/v2`), WDI source 2 and WGI source 3 | 13 Dec 2026 (WDI last updated 2026-11-11; WGI 2026-09-25) | One file per indicator, columns `iso3, year, value, indicator, lastupdated`; `country_metadata.csv` = region, income group, lending type |

The UIS zips are **not stored in git** (37 MB and 62 MB). Run `python -I src/s00_download_uis.py` (or `src/run_all.py`, which calls it) to fetch them from `https://download.uis.unesco.org/bdds/202611/`. They are read in place by `src/s01_ingest_uis.py` (no extraction needed). `src/s02_fetch_wdi.py` re-downloads the WDI files.

Licence: UIS data are CC BY-SA 3.0 IGO; World Bank data are CC BY 4.0.
