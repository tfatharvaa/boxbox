"""Ingest pre-2023 FastF1 race session timing, tyre, weather and control data."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fastf1
import pandas as pd

SOURCE = "FastF1"
SOURCE_VERSION = fastf1.__version__


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Serialize session-relative timedeltas as numeric seconds for stable joins."""
    result = frame.copy()
    for column in list(result.columns):
        if pd.api.types.is_timedelta64_dtype(result[column].dtype):
            result[f"{column}_s"] = result[column].dt.total_seconds()
            result = result.drop(columns=[column])
    return result


def save_session(session: Any, output_root: Path, force: bool = False) -> Path:
    year = int(session.event.year)
    round_number = int(session.event.get("RoundNumber", 0))
    event_id = f"{year}-{round_number:02d}"
    target = output_root / f"season={year}" / f"round={round_number:02d}"
    metadata_path = target / "event.json"
    if metadata_path.exists() and not force:
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") == "complete":
            return target
    target.mkdir(parents=True, exist_ok=True)
    frames = {
        "laps": session._laps,
        "weather": session._weather_data,
        "track_status": session._track_status,
        "session_status": session._session_status,
        "race_control": session._race_control_messages,
    }
    files: dict[str, str] = {}
    row_counts: dict[str, int] = {}
    for name, frame in frames.items():
        normalized = normalize_frame(frame if frame is not None else pd.DataFrame())
        path = target / f"{name}.csv"
        normalized.to_csv(path, index=False)
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        row_counts[name] = len(normalized)
    metadata = {
        "status": "complete" if row_counts["laps"] else "no_lap_data",
        "source": SOURCE,
        "source_version": SOURCE_VERSION,
        "season": year,
        "round": round_number,
        "event_id": event_id,
        "event_name": str(session.event.get("EventName", "")),
        "event_date": str(session.event.get("EventDate", "")),
        "session_name": "Race",
        "rows": row_counts,
        "field_status": {name: ("available" if count else "empty_or_unavailable") for name, count in row_counts.items()},
        "files": files,
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return target


def ingest_year(year: int, output_root: Path, cache_dir: Path, force: bool = False, delay: float = 0.2) -> int:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    count = 0
    for _, event in schedule.iterrows():
        round_number = int(event["RoundNumber"])
        if round_number <= 0:
            continue
        target = output_root / f"season={year}" / f"round={round_number:02d}" / "event.json"
        if target.exists() and not force and json.loads(target.read_text()).get("status") == "complete":
            count += 1
            continue
        try:
            session = fastf1.get_session(year, round_number, "R")
            session.load(laps=True, telemetry=False, weather=True, messages=True)
            path = save_session(session, output_root, force=force)
            metadata = json.loads((path / "event.json").read_text())
            print(f"{year}-{round_number:02d}: status={metadata['status']} laps={metadata['rows']['laps']} weather={metadata['rows']['weather']} control={metadata['rows']['race_control']}", flush=True)
            if metadata["status"] == "complete":
                count += 1
        except Exception as error:
            print(f"{year}-{round_number:02d}: failed={type(error).__name__}: {error}", flush=True)
        time.sleep(delay)
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2022)
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/fastf1_races"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/fastf1"))
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.start_year > args.end_year or args.delay < 0:
        parser.error("year range must be ordered and delay cannot be negative")
    for year in range(args.start_year, args.end_year + 1):
        count = ingest_year(year, args.output_root, args.cache_dir, force=args.force, delay=args.delay)
        print(f"{year}: completed_events={count}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
