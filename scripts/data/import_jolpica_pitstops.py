"""Import historical pit-stop records already present in the Jolpica CSV dump."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.import_jolpica_dump import driver_join_tables, read_table
from scripts.data.ingest_race_sessions import atomic_csv, atomic_json, seconds

PITSTOP_COLUMNS = [
    "season", "round", "event_name", "driver_id", "driver_number", "stop_number",
    "lap_number", "stop_duration_s", "local_timestamp", "source_schema_version",
]


def build_pitstop_frame(
    season: int,
    round_number: int,
    event_name: str,
    session_id: int,
    session_entries: pd.DataFrame,
    round_entries: pd.DataFrame,
    team_drivers: pd.DataFrame,
    drivers: pd.DataFrame,
    laps: pd.DataFrame,
    pitstops: pd.DataFrame,
) -> pd.DataFrame:
    entries = session_entries.loc[session_entries["session_id"] == session_id].copy()
    identity = driver_join_tables(entries, round_entries, team_drivers, drivers)
    identity = identity[["id", "driver_id", "driver_number"]].rename(columns={"id": "session_entry_id"})
    event_pits = pitstops.loc[pitstops["session_entry_id"].isin(identity["session_entry_id"])].copy()
    lap_identity = laps[["id", "number"]].rename(columns={"id": "lap_id", "number": "lap_number"})
    if event_pits.empty:
        return pd.DataFrame(columns=PITSTOP_COLUMNS)
    event_pits = event_pits.merge(identity, on="session_entry_id", how="left", validate="many_to_one")
    event_pits = event_pits.merge(lap_identity, on="lap_id", how="left", validate="many_to_one")
    result = pd.DataFrame({
        "season": season,
        "round": round_number,
        "event_name": event_name,
        "driver_id": event_pits["driver_id"],
        "driver_number": event_pits["driver_number"],
        "stop_number": pd.to_numeric(event_pits["number"], errors="coerce"),
        "lap_number": pd.to_numeric(event_pits["lap_number"], errors="coerce"),
        "stop_duration_s": event_pits["duration"].map(seconds),
        "local_timestamp": event_pits["local_timestamp"],
        "source_schema_version": "jolpica-pitstop-v1",
    }, columns=PITSTOP_COLUMNS)
    if result["driver_id"].isna().any():
        raise ValueError(f"pit-stop rows have no driver mapping for {season}-{round_number:02d}")
    if result.duplicated(["season", "round", "driver_id", "stop_number"]).any():
        raise ValueError(f"duplicate driver/stop number in {season}-{round_number:02d}")
    return result.sort_values(["driver_id", "stop_number"], kind="stable").reset_index(drop=True)


def import_pitstops(dump_path: Path, output_root: Path, start_year: int, end_year: int) -> dict[str, Any]:
    source_hash = hashlib.sha256(dump_path.read_bytes()).hexdigest()
    with zipfile.ZipFile(dump_path) as archive:
        seasons = read_table(archive, "season")
        rounds = read_table(archive, "round")
        sessions = read_table(archive, "session")
        session_entries = read_table(archive, "sessionentry")
        round_entries = read_table(archive, "roundentry")
        team_drivers = read_table(archive, "teamdriver")
        drivers = read_table(archive, "driver")
        laps = read_table(archive, "lap")
        pitstops = read_table(archive, "pitstop")
    selected = seasons.loc[seasons["year"].between(start_year, end_year), ["id", "year"]]
    event_rows = rounds.merge(selected, left_on="season_id", right_on="id", how="inner", suffixes=("_round", "_season"))
    event_rows = event_rows.merge(sessions, left_on="id_round", right_on="round_id", how="left", suffixes=("", "_session"))
    event_rows = event_rows.loc[event_rows["type"].eq("R")].sort_values(["year", "number"])
    output_root.mkdir(parents=True, exist_ok=True)
    coverage: list[dict[str, Any]] = []
    for event in event_rows.to_dict("records"):
        if pd.isna(event["number"]):
            continue
        year, round_number = int(event["year"]), int(event["number"])
        event_id = f"{year}-{round_number:02d}"
        frame = build_pitstop_frame(
            year, round_number, str(event["name"]), int(event["id"]), session_entries,
            round_entries, team_drivers, drivers, laps, pitstops,
        )
        target = output_root / f"season={year}" / f"round={round_number:02d}" / "pitstops.csv"
        atomic_csv(frame, target)
        coverage.append({
            "event_id": event_id, "event_name": str(event["name"]), "season": year,
            "round": round_number, "pitstop_rows": len(frame),
            "driver_count": int(frame["driver_id"].nunique()) if not frame.empty else 0,
            "source_schema_version": "jolpica-pitstop-v1",
        })
    manifest = {
        "dataset_version": "jolpica-pitstops-v1",
        "source": "Jolpica delayed CSV database dump",
        "source_sha256": source_hash,
        "start_year": start_year,
        "end_year": end_year,
        "event_count": len(coverage),
        "events_with_pitstops": sum(row["pitstop_rows"] > 0 for row in coverage),
        "pitstop_rows": sum(row["pitstop_rows"] for row in coverage),
        "measurement_semantics": "Pit-stop duration reported by Jolpica. Not pit-lane transit duration.",
        "coverage": coverage,
    }
    atomic_json(manifest, output_root / "manifest.json")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-path", type=Path, default=Path("data/raw/jolpica-f1-delayed.csv.zip"))
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/jolpica_pitstops"))
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2026)
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("year range must be ordered")
    result = import_pitstops(args.dump_path, args.output_root, args.start_year, args.end_year)
    print(f"events={result['event_count']} with_pitstops={result['events_with_pitstops']} pitstops={result['pitstop_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
