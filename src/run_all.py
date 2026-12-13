"""Run the whole pipeline end to end (about 2 minutes on 4 cores).

    python -I src/run_all.py            # everything (downloads UIS zips if missing)
    python -I src/run_all.py --no-fetch # skip the World Bank API download (use cached data/raw/wdi)
"""
import runpy
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["s00_download_uis.py", "s01_ingest_uis.py", "s02_fetch_wdi.py", "s03_build_panel.py", "s04_eda.py",
         "models/m1_typology.py", "models/m2_completion_drivers.py",
         "models/m3_learning_imputation.py", "models/m4_forecast_2030.py"]

if __name__ == "__main__":
    no_fetch = "--no-fetch" in sys.argv
    for step in STEPS:
        if no_fetch and step.startswith("s02"):
            continue
        t = time.time()
        print(f"\n=== {step} ===")
        sys.argv = [str(SRC / step)]
        runpy.run_path(str(SRC / step), run_name="__main__")
        print(f"--- done in {time.time() - t:.0f}s")
