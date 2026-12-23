"""Fetch modeled ERA5 race-day weather as a separate local source layer."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_FIELDS = (
    "temperature_2m", "relative_humidity_2m", "precipitation", "rain",
    "wind_speed_10m", "wind_direction_10m", "cloud_cover",
)


def read_table(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with archive.open(f"formula_one_{name}.csv") as source:
        return pd.read_csv(source, low_memory=False)


def list_races(dump_path: Path, start_year: int, end_year: int) -> list[dict[str, Any]]:
    with zipfile.ZipFile(dump_path) as archive:
        seasons, rounds, sessions, circuits = (
            read_table(archive, "season"), read_table(archive, "round"),
            read_table(archive, "session"), read_table(archive, "circuit"),
        )
    selected = seasons.loc[seasons["year"].between(start_year, end_year), ["id", "year"]]
    race_rows = rounds.merge(selected, left_on="season_id", right_on="id", how="inner", suffixes=("_round", "_season"))
    race_rows = race_rows.merge(sessions, left_on="id_round", right_on="round_id", how="left", suffixes=("", "_session"))
    race_rows = race_rows.loc[race_rows["type"].eq("R") & race_rows["number"].notna()]
    race_rows = race_rows.merge(circuits[["id", "latitude", "longitude"]], left_on="circuit_id", right_on="id", how="left", suffixes=("", "_circuit"))
    return [
        {
            "season": int(row["year"]), "round": int(row["number"]),
            "event_id": f"{int(row['year'])}-{int(row['number']):02d}",
            "event_name": str(row["name"]), "event_date": str(row["date"]),
            "latitude": float(row["latitude"]), "longitude": float(row["longitude"]),
        }
        for row in race_rows.to_dict("records")
        if pd.notna(row.get("latitude")) and pd.notna(row.get("longitude")) and pd.notna(row.get("date"))
    ]


def fetch_weather(race: dict[str, Any], *, delay: float = 0.5, get: Any = requests.get, sleep: Any = time.sleep) -> dict[str, Any]:
    sleep(delay)
    response = get(ARCHIVE_URL, params={
        "latitude": race["latitude"], "longitude": race["longitude"],
        "start_date": race["event_date"], "end_date": race["event_date"],
        "hourly": ",".join(HOURLY_FIELDS), "timezone": "auto", "models": "era5",
    }, timeout=90)
    response.raise_for_status()
    payload = response.json()
    hourly = payload.get("hourly", {})
    if not hourly.get("time"):
        raise ValueError(f"Open-Meteo returned no hourly data for {race['event_id']}")
    count = len(hourly["time"])
    if any(len(hourly.get(field, [])) != count for field in HOURLY_FIELDS):
        raise ValueError(f"Open-Meteo returned inconsistent hourly arrays for {race['event_id']}")
    return {
        "source": "Open-Meteo Historical Weather API / ERA5 reanalysis",
        "source_url": ARCHIVE_URL,
        "weather_source_type": "modeled_reanalysis",
        "model": "ERA5",
        "race": race,
        "grid": {"latitude": payload.get("latitude"), "longitude": payload.get("longitude"), "elevation_m": payload.get("elevation")},
        "timezone": payload.get("timezone"),
        "hourly_units": payload.get("hourly_units", {}),
        "hourly": hourly,
    }


def ingest(dump_path: Path, output_root: Path, start_year: int, end_year: int, delay: float = 0.5) -> dict[str, Any]:
    races = list_races(dump_path, start_year, end_year)
    dump_hash = hashlib.sha256(dump_path.read_bytes()).hexdigest()
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for race in races:
        target = output_root / f"season={race['season']}" / f"round={race['round']:02d}.json"
        if not target.exists():
            document = fetch_weather(race, delay=delay)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")
            temporary.replace(target)
        document = json.loads(target.read_text())
        records.append({
            "event_id": race["event_id"], "season": race["season"], "round": race["round"],
            "rows": len(document["hourly"]["time"]), "grid_latitude": document["grid"]["latitude"],
            "grid_longitude": document["grid"]["longitude"], "source_type": document["weather_source_type"],
            "source_path": str(target.relative_to(output_root)),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        })
        print(f"{race['event_id']} {race['event_name']}: hourly={records[-1]['rows']} source=ERA5-reanalysis", flush=True)
    manifest = {
        "dataset_version": "openmeteo-era5-race-weather-v1-" + hashlib.sha256(
            "".join(row["sha256"] for row in records).encode()
        ).hexdigest()[:16],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Open-Meteo Historical Weather API / ERA5 reanalysis",
        "source_type": "modeled_reanalysis, not observed track sensor data",
        "source_dump_sha256": dump_hash,
        "hourly_fields": list(HOURLY_FIELDS), "event_count": len(records),
        "hourly_rows": sum(row["rows"] for row in records), "coverage": records,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-path", type=Path, default=Path("data/raw/jolpica-f1-delayed.csv.zip"))
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/openmeteo_era5_weather"))
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2020)
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()
    if args.start_year > args.end_year or args.delay < 0:
        parser.error("year range must be ordered and delay cannot be negative")
    result = ingest(args.dump_path, args.output_root, args.start_year, args.end_year, args.delay)
    print(f"events={result['event_count']} hourly_rows={result['hourly_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
