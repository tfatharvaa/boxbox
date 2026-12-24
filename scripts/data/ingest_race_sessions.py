"""Resumable ingestion of full F1 race results and lap timing records.

Raw outputs are local CSV partitions under ``data/raw/race_sessions``. They are
kept separate from feature snapshots and can be converted to versioned
analytical formats in the next data stage.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import fastf1
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "raw-race-v1"
JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"
JOLPICA_REQUEST_INTERVAL_S = 0.3
RESULT_COLUMNS = [
    "season", "round", "event_name", "driver_id", "driver_number",
    "position", "classified_position", "grid_position", "status", "points",
    "race_time", "source_schema_version",
]
LAP_COLUMNS = [
    "season", "round", "event_name", "driver_id", "driver_number",
    "lap_number", "position", "lap_time", "pit_in_time", "pit_out_time",
    "sector1_time", "sector2_time", "sector3_time", "compound", "tyre_life",
    "stint", "track_status", "deleted", "personal_best", "session_time",
    "source_schema_version",
]


def safe_name(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip()).strip("-").lower()
    return value or "unknown-event"


def seconds(value: Any) -> float | None:
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timedelta):
        return value.total_seconds()
    try:
        if isinstance(value, str) and ":" in value:
            pieces = value.split(":")
            total = 0.0
            for piece in pieces:
                total = total * 60 + float(piece)
            return total
        return pd.to_timedelta(value).total_seconds()
    except (TypeError, ValueError):
        return None


def scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return value


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def session_frames(session: Any, season: int, round_number: int, event_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    results = session.results.copy()
    laps = session.laps.copy()
    if results.empty:
        raise ValueError("race session returned no classified result records")
    if laps.empty:
        raise ValueError("race session returned no lap records")

    result_frame = pd.DataFrame({
        "season": season,
        "round": round_number,
        "event_name": event_name,
        "driver_id": results.get("Abbreviation"),
        "driver_number": results.get("DriverNumber"),
        "position": results.get("Position"),
        "classified_position": results.get("ClassifiedPosition"),
        "grid_position": results.get("GridPosition"),
        "status": results.get("Status"),
        "points": results.get("Points"),
        "race_time": results.get("Time"),
        "source_schema_version": SCHEMA_VERSION,
    })
    if result_frame["driver_id"].isna().any():
        raise ValueError("result records contain rows without driver abbreviations")
    if result_frame["driver_id"].duplicated().any():
        raise ValueError("result records contain duplicate driver abbreviations")

    lap_frame = pd.DataFrame({
        "season": season,
        "round": round_number,
        "event_name": event_name,
        "driver_id": laps.get("Driver"),
        "driver_number": laps.get("DriverNumber"),
        "lap_number": pd.to_numeric(laps.get("LapNumber"), errors="coerce"),
        "position": pd.to_numeric(laps.get("Position"), errors="coerce"),
        "lap_time": laps.get("LapTime").map(seconds),
        "pit_in_time": laps.get("PitInTime").map(seconds),
        "pit_out_time": laps.get("PitOutTime").map(seconds),
        "sector1_time": laps.get("Sector1Time").map(seconds),
        "sector2_time": laps.get("Sector2Time").map(seconds),
        "sector3_time": laps.get("Sector3Time").map(seconds),
        "compound": laps.get("Compound"),
        "tyre_life": pd.to_numeric(laps.get("TyreLife"), errors="coerce"),
        "stint": pd.to_numeric(laps.get("Stint"), errors="coerce"),
        "track_status": laps.get("TrackStatus"),
        "deleted": laps.get("Deleted"),
        "personal_best": laps.get("IsPersonalBest"),
        "session_time": laps.get("Time").map(seconds),
        "source_schema_version": SCHEMA_VERSION,
    })
    lap_frame = lap_frame.dropna(subset=["driver_id", "lap_number"])
    lap_frame["lap_number"] = lap_frame["lap_number"].astype(int)
    key_columns = ["season", "round", "driver_id", "lap_number"]
    duplicates = lap_frame.duplicated(key_columns, keep=False)
    if duplicates.any():
        sample = lap_frame.loc[duplicates, key_columns].head(5).to_dict("records")
        raise ValueError(f"duplicate event/driver/lap keys, examples: {sample}")
    return result_frame[RESULT_COLUMNS], lap_frame[LAP_COLUMNS]


def flatten_jolpica_laps(
    race: dict[str, Any], season: int, round_number: int, event_name: str,
    driver_numbers: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for lap in race.get("Laps", []):
        lap_number = int(lap["number"])
        for timing in lap.get("Timings", []):
            driver_id = str(timing["driverId"])
            rows.append({
                "season": season,
                "round": round_number,
                "event_name": event_name,
                "driver_id": driver_id,
                "driver_number": driver_numbers.get(driver_id),
                "lap_number": lap_number,
                "position": pd.to_numeric(timing.get("position"), errors="coerce"),
                "lap_time": round(seconds(timing.get("time")), 3) if seconds(timing.get("time")) is not None else None,
                "pit_in_time": pd.NA,
                "pit_out_time": pd.NA,
                "sector1_time": pd.NA,
                "sector2_time": pd.NA,
                "sector3_time": pd.NA,
                "compound": pd.NA,
                "tyre_life": pd.NA,
                "stint": pd.NA,
                "track_status": pd.NA,
                "deleted": pd.NA,
                "personal_best": pd.NA,
                "session_time": pd.NA,
                "source_schema_version": "jolpica-ergast-v1",
            })
    frame = pd.DataFrame(rows, columns=LAP_COLUMNS)
    if frame.empty:
        raise ValueError("Jolpica returned no lap timing records")
    if frame.duplicated(["season", "round", "driver_id", "lap_number"]).any():
        raise ValueError("Jolpica returned duplicate event/driver/lap keys")
    return frame


def fetch_json(url: str) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, 6):
        try:
            time.sleep(JOLPICA_REQUEST_INTERVAL_S)
            response = requests.get(url, timeout=30, headers={"User-Agent": "boxbox-stage-b-ingester/1.0"})
            if response.status_code == 429 or response.status_code >= 500:
                wait = response.headers.get("Retry-After")
                time.sleep(min(float(wait), 30) if wait and wait.replace(".", "", 1).isdigit() else min(2**attempt, 15))
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            last_error = error
            if attempt < 5:
                time.sleep(min(2**attempt, 15))
    if last_error:
        raise last_error
    raise RuntimeError(f"Jolpica API remained unavailable after retries: {url}")


def ingest_jolpica(year: int, round_number: int, event_name: str, target: Path) -> dict[str, Any]:
    result_url = f"{JOLPICA_BASE}/{year}/{round_number}/results.json?limit=100"
    payload = fetch_json(result_url)
    races = payload.get("MRData", {}).get("RaceTable", {}).get("Races", [])
    if not races:
        raise ValueError("Jolpica returned no race result record")
    race = races[0]
    result_rows = []
    driver_numbers: dict[str, str] = {}
    for item in race.get("Results", []):
        driver = item.get("Driver", {})
        driver_id = str(driver.get("driverId", ""))
        if not driver_id:
            continue
        number = driver.get("permanentNumber", item.get("number"))
        driver_numbers[driver_id] = str(number) if number is not None else ""
        result_rows.append({
            "season": year,
            "round": round_number,
            "event_name": event_name,
            "driver_id": driver_id,
            "driver_number": number,
            "position": pd.to_numeric(item.get("position"), errors="coerce"),
            "classified_position": item.get("positionText"),
            "grid_position": pd.to_numeric(item.get("grid"), errors="coerce"),
            "status": item.get("status"),
            "points": pd.to_numeric(item.get("points"), errors="coerce"),
            "race_time": item.get("Time", {}).get("time"),
            "source_schema_version": "jolpica-ergast-v1",
        })
    results = pd.DataFrame(result_rows, columns=RESULT_COLUMNS)
    if results.empty or results["driver_id"].duplicated().any():
        raise ValueError("Jolpica returned empty or duplicate driver result records")

    lap_url = f"{JOLPICA_BASE}/{year}/{round_number}/laps.json"
    first_page = fetch_json(f"{lap_url}?limit=100&offset=0")
    mr_data = first_page.get("MRData", {})
    total = int(mr_data.get("total", 0))
    limit = max(1, int(mr_data.get("limit", 100)))
    lap_records: list[dict[str, Any]] = []
    pages = 0
    for offset in range(0, total, limit):
        page = first_page if offset == 0 else fetch_json(f"{lap_url}?limit={limit}&offset={offset}")
        page_races = page.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not page_races:
            raise ValueError(f"Jolpica lap page at offset {offset} had no race data")
        lap_records.extend(page_races[0].get("Laps", []))
        pages += 1
    laps = flatten_jolpica_laps({"Laps": lap_records}, year, round_number, event_name, driver_numbers)
    atomic_csv(results, target / "results.csv")
    atomic_csv(laps, target / "laps.csv")
    metadata = {
        "season": year,
        "round": round_number,
        "event_name": event_name,
        "event_date": race.get("date"),
        "status": "complete",
        "schema_version": "jolpica-ergast-v1",
        "source": "Jolpica Ergast-compatible API",
        "result_url": result_url,
        "lap_url": lap_url,
        "result_rows": len(results),
        "result_driver_count": int(results["driver_id"].nunique()),
        "classified_driver_count": int(results["classified_position"].notna().sum()),
        "lap_rows": len(laps),
        "lap_driver_count": int(laps["driver_id"].nunique()),
        "lap_min": int(laps["lap_number"].min()),
        "lap_max": int(laps["lap_number"].max()),
        "lap_api_total": total,
        "lap_api_pages": pages,
        "resumed": False,
        "known_limitations": ["pit, sector, tyre and race-control fields are unavailable from this source"],
    }
    atomic_json(metadata, target / "event.json")
    return metadata


def event_output(root: Path, season: int, round_number: int, event_name: str) -> Path:
    return root / f"season={season}" / f"round={round_number:02d}-{safe_name(event_name)}"


def load_existing_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        return pd.read_csv(path).to_dict("records")
    except (OSError, pd.errors.ParserError):
        return []


def ingest_event(year: int, row: pd.Series, output_root: Path, retries: int, delay: float) -> dict[str, Any]:
    event_name = str(row["EventName"])
    round_number = int(row["RoundNumber"])
    target = event_output(output_root, year, round_number, event_name)
    results_path = target / "results.csv"
    laps_path = target / "laps.csv"
    metadata_path = target / "event.json"

    if results_path.exists() and laps_path.exists() and metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
            results = pd.read_csv(results_path)
            laps = pd.read_csv(laps_path)
            if metadata.get("status") == "complete" and not results.empty and not laps.empty:
                metadata["status"] = "complete"
                metadata["resumed"] = True
                return metadata
        except (OSError, ValueError, json.JSONDecodeError, pd.errors.ParserError):
            pass

    jolpica_error = ""
    try:
        return ingest_jolpica(year, round_number, event_name, target)
    except Exception as error:
        jolpica_error = f"{type(error).__name__}: {error}"
        print(f"[WARN] Jolpica fallback failed for {year} R{round_number:02d}: {jolpica_error}", flush=True)

    last_error = "unknown error"
    for attempt in range(1, retries + 1):
        try:
            session = fastf1.get_session(year, event_name, "R")
            session.load()
            results, laps = session_frames(session, year, round_number, event_name)
            atomic_csv(results, results_path)
            atomic_csv(laps, laps_path)
            metadata = {
                "season": year,
                "round": round_number,
                "event_name": event_name,
                "event_date": str(row.get("EventDate", "")),
                "country": str(row.get("Country", "")),
                "location": str(row.get("Location", "")),
                "status": "complete",
                "schema_version": SCHEMA_VERSION,
                "result_rows": len(results),
                "result_driver_count": int(results["driver_id"].nunique()),
                "classified_driver_count": int(results["classified_position"].notna().sum()),
                "lap_rows": len(laps),
                "lap_driver_count": int(laps["driver_id"].nunique()),
                "lap_min": int(laps["lap_number"].min()),
                "lap_max": int(laps["lap_number"].max()),
                "source": "FastF1 race session",
                "resumed": False,
            }
            atomic_json(metadata, metadata_path)
            return metadata
        except Exception as error:  # capture event failures and continue the season
            last_error = f"{type(error).__name__}: {error}"
            print(f"[WARN] {year} round {round_number} {event_name}: attempt {attempt}/{retries}: {last_error}", flush=True)
            if attempt < retries:
                time.sleep(delay)

    failure = {
        "season": year,
        "round": round_number,
        "event_name": event_name,
        "status": "failed",
        "schema_version": SCHEMA_VERSION,
        "error": f"Jolpica: {jolpica_error}; FastF1: {last_error}",
        "resumed": False,
    }
    atomic_json(failure, metadata_path)
    return failure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/raw/race_sessions")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/raw/fastf1_cache")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--max-events", type=int, help="Stop after this many scheduled events (useful for a bounded first run).")
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year must be <= --end-year")
    if args.retries < 1 or args.delay < 0:
        parser.error("--retries must be positive and --delay cannot be negative")
    if args.max_events is not None and args.max_events < 1:
        parser.error("--max-events must be positive")

    args.output_dir = args.output_dir.resolve()
    args.cache_dir = args.cache_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(args.cache_dir))
    manifest_path = args.output_dir / "coverage_manifest.csv"
    manifest = load_existing_manifest(manifest_path)
    by_key = {(int(x["season"]), int(x["round"])): x for x in manifest if pd.notna(x.get("season")) and pd.notna(x.get("round"))}

    processed_events = 0
    season_counts: dict[int, int] = {}
    for year in range(args.start_year, args.end_year + 1):
        try:
            schedule = fastf1.get_event_schedule(year, include_testing=False)
        except Exception as error:
            key = (year, 0)
            by_key[key] = {
                "season": year, "round": 0, "event_name": "season-schedule",
                "status": "schedule_failed", "error": f"{type(error).__name__}: {error}",
            }
            atomic_csv(pd.DataFrame(by_key.values()), manifest_path)
            print(f"[WARN] {year} schedule unavailable: {error}", flush=True)
            continue
        by_key.pop((year, 0), None)
        schedule = schedule.loc[pd.to_numeric(schedule["RoundNumber"], errors="coerce") > 0]
        season_counts[year] = len(schedule)
        print(f"[INFO] {year}: {len(schedule)} scheduled race events", flush=True)
        for _, event in schedule.iterrows():
            record = ingest_event(year, event, args.output_dir, args.retries, args.delay)
            by_key[(year, int(event["RoundNumber"]))] = record
            atomic_csv(pd.DataFrame(by_key.values()), manifest_path)
            print(
                f"[{record['status'].upper()}] {year} R{int(event['RoundNumber']):02d} "
                f"{event['EventName']} results={record.get('result_rows', 0)} laps={record.get('lap_rows', 0)}",
                flush=True,
            )
            processed_events += 1
            if args.max_events is not None and processed_events >= args.max_events:
                print(f"[INFO] stopped after --max-events={args.max_events}", flush=True)
                break
        if args.max_events is not None and processed_events >= args.max_events:
            break

    report_rows = []
    for year, scheduled in season_counts.items():
        records = [record for record in by_key.values() if int(record.get("season", -1)) == year and int(record.get("round", 0)) > 0]
        completed = [record for record in records if record.get("status") == "complete"]
        report_rows.append({
            "season": year,
            "scheduled_races_in_current_run": scheduled,
            "manifest_race_rows": len(records),
            "completed_races": len(completed),
            "failed_races": len(records) - len(completed),
            "result_rows": sum(int(record.get("result_rows", 0) or 0) for record in completed),
            "lap_rows": sum(int(record.get("lap_rows", 0) or 0) for record in completed),
            "result_driver_records": sum(int(record.get("result_driver_count", 0) or 0) for record in completed),
            "lap_driver_records": sum(int(record.get("lap_driver_count", 0) or 0) for record in completed),
        })
    if report_rows:
        atomic_csv(pd.DataFrame(report_rows), args.output_dir / "coverage_by_season.csv")
    atomic_csv(pd.DataFrame(by_key.values()), manifest_path)
    return 1 if any(record.get("status") != "complete" for record in by_key.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
