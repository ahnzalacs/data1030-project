import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"

COMPLAINTS_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
COMPLAINTS_FILE = RAW_DIR / "complaints_311.csv.gz"
COMPLAINT_TYPES = ["Food Establishment", "Food Poisoning", "Rodent"]
COMPLAINT_COLUMNS = ["unique_key", "created_date", "complaint_type", "descriptor",
                     "incident_zip", "incident_address", "bbl", "latitude", "longitude"]
START, END = "2022-01-01", "2026-10-24"   # day after the inspection pull
PAGE_SIZE = 50000

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FILE = RAW_DIR / "weather_nyc_daily.csv"
CENTRAL_PARK = (40.7789, -73.9692)

META_FILE = RAW_DIR / "external_metadata.json"


def get(url, params, headers=None):
    for attempt in range(5):  # apis are finicky, retry with backoff
        response = requests.get(url, params=params, headers=headers, timeout=300)
        if response.status_code == 200:
            return response.json()
        print(f"  status {response.status_code}, retrying ({attempt + 1}/5)")
        time.sleep(10 * (attempt + 1))
    response.raise_for_status()


def collect_complaints(headers):
    pages = []
    types = ", ".join(f"'{t}'" for t in COMPLAINT_TYPES)
    for year in range(int(START[:4]), int(END[:4]) + 1):  # a year at a time, big queries time out
        lo, hi = max(START, f"{year}-01-01"), min(END, f"{year + 1}-01-01")
        offset = 0
        while True:
            page = get(COMPLAINTS_URL, {
                "$select": ",".join(COMPLAINT_COLUMNS),
                "$where": f"complaint_type in ({types}) AND created_date >= '{lo}T00:00:00' "
                          f"AND created_date < '{hi}T00:00:00'",
                "$order": "unique_key",
                "$limit": PAGE_SIZE,
                "$offset": offset,
            }, headers)
            print(f"{year} offset {offset:>7}: {len(page)} rows")
            if page:
                pages.append(pd.DataFrame(page))
            if len(page) < PAGE_SIZE:
                break
            offset += PAGE_SIZE
    df = pd.concat(pages, ignore_index=True).reindex(columns=COMPLAINT_COLUMNS)
    df.to_csv(COMPLAINTS_FILE, index=False)
    print(f"saved {len(df):,} complaints to {COMPLAINTS_FILE}")
    print(df["complaint_type"].value_counts().to_string())
    return len(df)


def collect_weather():
    data = get(WEATHER_URL, {
        "latitude": CENTRAL_PARK[0], "longitude": CENTRAL_PARK[1],
        "start_date": START, "end_date": END,
        "daily": "temperature_2m_max,precipitation_sum",
        "timezone": "America/New_York",
    })
    df = pd.DataFrame(data["daily"]).rename(columns={"time": "date"})
    df.to_csv(WEATHER_FILE, index=False)
    print(f"saved {len(df):,} days of weather to {WEATHER_FILE}")
    return len(df)


def main():
    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("NYC_OPENDATA_APP_TOKEN")
    headers = {"X-App-Token": token} if token else {}
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    pulled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    n_complaints = collect_complaints(headers)
    n_days = collect_weather()
    META_FILE.write_text(json.dumps({
        "pulled_at_utc": pulled_at,
        "complaints_311": {"source": COMPLAINTS_URL, "dataset_id": "erm2-nwe9",
                           "complaint_types": COMPLAINT_TYPES, "start": START, "end": END,
                           "n_rows": n_complaints},
        "weather": {"source": WEATHER_URL, "location": "Central Park", "coords": CENTRAL_PARK,
                    "start": START, "end": END, "n_days": n_days},
    }, indent=2))


if __name__ == "__main__":
    main()
