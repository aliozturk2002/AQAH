# -*- coding: utf-8 -*-
"""Download historical hourly weather for the Izmir stations.

Request timestamps in the Europe/Istanbul time zone. Save one worksheet per
station in a single Excel workbook.
"""

from pathlib import Path

import pandas as pd
import requests


API_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEZONE = "Europe/Istanbul"
OUTPUT_FILE = Path("Izmir_Hourly_Weather.xlsx")

# The date range for each station matches the period of its air-quality data.
STATIONS = {
    "Menemen": {
        "latitude": 38.610,
        "longitude": 27.070,
        "start_date": "2022-01-24",
        "end_date": "2026-06-16",
    },
    "Aliaga": {
        "latitude": 38.799,
        "longitude": 26.972,
        "start_date": "2022-01-24",
        "end_date": "2026-06-16",
    },
    "Bornova": {
        "latitude": 38.470,
        "longitude": 27.220,
        "start_date": "2022-01-24",
        "end_date": "2026-06-16",
    },
}

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "shortwave_radiation",
]


def download_station(station_name, station):
    """Download and validate one station's hourly weather in local time."""
    params = {
        "latitude": station["latitude"],
        "longitude": station["longitude"],
        "start_date": station["start_date"],
        "end_date": station["end_date"],
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": TIMEZONE,
        "timeformat": "iso8601",
    }

    response = requests.get(API_URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()

    if payload.get("error"):
        raise RuntimeError(
            f"{station_name}: Open-Meteo error. "
            f"{payload.get('reason', 'Unknown error')}"
        )
    if "hourly" not in payload or "time" not in payload["hourly"]:
        raise RuntimeError(f"{station_name}: No hourly weather data were returned.")

    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"], errors="raise")
    df = df.rename(columns={"time": "Timestamp"})
    df = df.sort_values("Timestamp", kind="mergesort")

    if df["Timestamp"].duplicated().any():
        duplicate_count = int(df["Timestamp"].duplicated().sum())
        raise ValueError(
            f"{station_name}: Found {duplicate_count} duplicate hourly timestamps."
        )

    # Keep missing weather hours as NaN so the air-quality join aligns by timestamp.
    expected_hours = pd.date_range(
        start=f"{station['start_date']} 00:00:00",
        end=f"{station['end_date']} 23:00:00",
        freq="h",
    )
    df = (
        df.set_index("Timestamp")
        .reindex(expected_hours)
        .rename_axis("Timestamp")
        .reset_index()
    )

    # Store local timestamps without a timezone and record the zone separately for Excel.
    df.insert(1, "Timezone", TIMEZONE)
    df.insert(2, "Station", station_name)
    return df


def main():
    station_frames = {}

    for station_name, station in STATIONS.items():
        print(f"Downloading weather for {station_name}...")
        station_frames[station_name] = download_station(station_name, station)
        print(f"  Prepared {len(station_frames[station_name]):,} hourly rows.")

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        for station_name in ("Menemen", "Aliaga", "Bornova"):
            station_frames[station_name].to_excel(
                writer,
                sheet_name=station_name,
                index=False,
            )

    print(f"Weather workbook saved to {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
