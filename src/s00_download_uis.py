"""Download the UNESCO UIS bulk data (November 2026 release) into data/raw/uis_2026_11.

The two zips (~37 MB and ~62 MB) are too large to keep in git, so they are
fetched from the UIS Bulk Data Download Service instead. Files that are already
present with the expected size are skipped.

    python -I src/s00_download_uis.py
"""
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_UIS  # noqa: E402

BASE_URL = "https://download.uis.unesco.org/bdds/202611"
FILES = {"SDG.zip": 37_025_136, "OPRI.zip": 61_577_052}


def download(name: str, size: int) -> None:
    dest = RAW_UIS / name
    if dest.exists() and dest.stat().st_size == size:
        print(f"{name}: already present")
        return
    url = f"{BASE_URL}/{name}"
    print(f"{name}: downloading {url}")
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    if tmp.stat().st_size != size:
        print(f"  warning: got {tmp.stat().st_size:,} bytes, expected {size:,} "
              "(UIS may have replaced the release; results can differ slightly)")
    tmp.replace(dest)


if __name__ == "__main__":
    RAW_UIS.mkdir(parents=True, exist_ok=True)
    for name, size in FILES.items():
        download(name, size)
