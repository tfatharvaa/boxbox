"""Import a Jolpica CSV database dump into resumable local race partitions."""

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

from scripts.data.ingest_race_sessions import atomic_csv, atomic_json, event_output, seconds


RESULT_COLUMNS = [
    "season", "round", "event_name", "driver_id", "driver_number", "position",
    "classified_position", "grid_position", "status", "points", "race_time",
    "laps_completed", "source_schema_version",
]
LAP_COLUMNS = [
    "season", "round", "event_name", "driver_id", "driver_number", "lap_number",
    "position", "lap_time", "pit_in_time", "pit_out_time", "sector1_time",
    "sector2_time", "sector3_time", "compound", "tyre_life", "stint",
    "track_status", "deleted", "personal_best", "session_time", "average_speed",
    "source_schema_version",
]


def flag(value: Any) -> bool:
    return str(value).lower() in {"t", "true", "1", "yes"}


def driver_join_tables(
    session_entries: pd.DataFrame,
    round_entries: pd.DataFrame,
    team_drivers: pd.DataFrame,
    drivers: pd.DataFrame,
) -> pd.DataFrame:
    driver_columns = [
        column for column in ("id", "reference", "abbreviation", "permanent_car_number")
        if column in drivers.columns
    ]
    entry = session_entries.merge(
        round_entries[["id", "car_number", "team_driver_id"]],
        left_on="round_entry_id", right_on="id", how="left", suffixes=("", "_round_entry"),
    )
    entry = entry.merge(
        team_drivers[["id", "driver_id"]],
        left_on="team_driver_id", right_on="id", how="left", suffixes=("", "_team_driver"),
    )
    entry = entry.merge(
        drivers[driver_columns],
        left_on="driver_id", right_on="id", how="left", suffixes=("", "_driver"),
    )
    reference = entry["reference"] if "reference" in entry else pd.Series(pd.NA, index=entry.index)
    abbreviation = entry["abbreviation"] if "abbreviation" in entry else pd.Series(pd.NA, index=entry.index)
    permanent_number = entry["permanent_car_number"] if "permanent_car_number" in entry else pd.Series(pd.NA, index=entry.index)
    entry["driver_id"] = reference.fillna(abbreviation)
    entry["driver_number"] = entry["car_number"].fillna(permanent_number)
    return entry


def build_event_frames(
    season: int,
    round_number: int,
    event_name: str,
    session: dict[str, Any],
    session_entries: pd.DataFrame,
    round_entries: pd.DataFrame,
    team_drivers: pd.DataFrame,
    drivers: pd.DataFrame,
    laps: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    session_id = session["id"]
    source_entries = session_entries.loc[session_entries["session_id"] == session_id].copy()
    joined = driver_join_tables(source_entries, round_entries, team_drivers, drivers)
    if not joined.empty and joined["driver_id"].isna().any():
        raise ValueError("session entries contain drivers without a stable driver reference")
    if joined.get("driver_id", pd.Series(dtype=str)).duplicated().any():
        raise ValueError("race results contain duplicate driver references")

    result_frame = pd.DataFrame({
        "season": season,
        "round": round_number,
        "event_name": event_name,
        "driver_id": joined.get("driver_id"),
        "driver_number": joined.get("driver_number"),
        "position": pd.to_numeric(joined.get("position"), errors="coerce"),
        "classified_position": joined.get("is_classified"),
        "grid_position": pd.to_numeric(joined.get("grid"), errors="coerce"),
        "status": joined.get("status"),
        "points": pd.to_numeric(joined.get("points"), errors="coerce"),
        "race_time": joined.get("time"),
        "laps_completed": pd.to_numeric(joined.get("laps_completed"), errors="coerce"),
        "source_schema_version": "jolpica-dump-v1",
    }, columns=RESULT_COLUMNS)

    identity = joined[["id", "driver_id", "driver_number"]].rename(columns={"id": "session_entry_id"})
    event_laps = laps.loc[laps["session_entry_id"].isin(identity["session_entry_id"])].copy()
    event_laps = event_laps.merge(identity, on="session_entry_id", how="left", validate="many_to_one")
    lap_frame = pd.DataFrame({
        "season": season,
        "round": round_number,
        "event_name": event_name,
        "driver_id": event_laps.get("driver_id"),
        "driver_number": event_laps.get("driver_number"),
        "lap_number": pd.to_numeric(event_laps.get("number"), errors="coerce"),
        "position": pd.to_numeric(event_laps.get("position"), errors="coerce"),
        "lap_time": event_laps.get("time").map(seconds),
        "pit_in_time": pd.NA,
        "pit_out_time": pd.NA,
        "sector1_time": pd.NA,
        "sector2_time": pd.NA,
        "sector3_time": pd.NA,
        "compound": pd.NA,
        "tyre_life": pd.NA,
        "stint": pd.NA,
        "track_status": pd.NA,
        "deleted": event_laps.get("is_deleted"),
        "personal_best": event_laps.get("is_entry_fastest_lap"),
        "session_time": pd.NA,
        "average_speed": pd.to_numeric(event_laps.get("average_speed"), errors="coerce"),
        "source_schema_version": "jolpica-dump-v1",
    }, columns=LAP_COLUMNS)
    lap_frame = lap_frame.dropna(subset=["driver_id", "lap_number"])
    if not lap_frame.empty:
        lap_frame["lap_number"] = lap_frame["lap_number"].astype(int)
        key = ["season", "round", "driver_id", "lap_number"]
        if lap_frame.duplicated(key).any():
            raise ValueError("duplicate event/driver/lap keys in Jolpica dump")
    return result_frame, lap_frame


def read_table(archive: zipfile.ZipFile, table: str) -> pd.DataFrame:
    filename = f"formula_one_{table}.csv"
    try:
        with archive.open(filename) as source:
            return pd.read_csv(source, low_memory=False)
    except KeyError as error:
        raise ValueError(f"Jolpica dump is missing {filename}") from error


def import_dump(dump_path: Path, output_dir: Path, start_year: int, end_year: int) -> pd.DataFrame:
    dump_path = dump_path.resolve()
    output_dir = output_dir.resolve()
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

    selected_seasons = seasons.loc[seasons["year"].between(start_year, end_year), ["id", "year"]]
    race_rounds = rounds.merge(selected_seasons, left_on="season_id", right_on="id", how="inner", suffixes=("", "_season"))
    race_sessions = race_rounds.merge(sessions, left_on="id", right_on="round_id", how="left", suffixes=("_round", "_session"))
    race_sessions = race_sessions.loc[race_sessions["type"] == "R"].copy()
    race_sessions = race_sessions.sort_values(["year", "date", "race_number"], na_position="last")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    driver_coverage_rows = []
    for _, event in race_sessions.iterrows():
        season = int(event["year"])
        round_value = pd.to_numeric(event.get("number_round", event.get("number")), errors="coerce")
        round_number = int(round_value) if pd.notna(round_value) else 0
        event_name = str(event["name"])
        event_id = int(event["id_round"])
        session_id = int(event["id_session"])
        target = event_output(output_dir, season, round_number, event_name)
        cancelled = flag(event.get("is_cancelled")) or flag(event.get("is_cancelled_session"))
        try:
            if cancelled:
                results = pd.DataFrame(columns=RESULT_COLUMNS)
                lap_frame = pd.DataFrame(columns=LAP_COLUMNS)
                status = "cancelled"
            else:
                results, lap_frame = build_event_frames(
                    season=season,
                    round_number=round_number,
                    event_name=event_name,
                    session={"id": session_id},
                    session_entries=session_entries,
                    round_entries=round_entries,
                    team_drivers=team_drivers,
                    drivers=drivers,
                    laps=laps,
                )
                status = "complete" if not results.empty and not lap_frame.empty else "missing_data"
            if status == "complete":
                atomic_csv(results, target / "results.csv")
                atomic_csv(lap_frame, target / "laps.csv")
                for _, driver in results.iterrows():
                    records = lap_frame.loc[lap_frame["driver_id"] == driver["driver_id"], "lap_number"]
                    observed = int(records.nunique())
                    last_lap = int(records.max()) if observed else 0
                    internal_missing = max(0, last_lap - int(records.min()) + 1 - observed) if observed else 0
                    driver_coverage_rows.append({
                        "season": season,
                        "round": round_number,
                        "event_name": event_name,
                        "driver_id": driver["driver_id"],
                        "driver_number": driver["driver_number"],
                        "result_laps_completed": driver["laps_completed"],
                        "observed_lap_rows": observed,
                        "first_lap": int(records.min()) if observed else None,
                        "last_lap": last_lap or None,
                        "internal_missing_laps": internal_missing,
                        "lap_count_matches_result": bool(pd.notna(driver["laps_completed"]) and observed == int(driver["laps_completed"])),
                        "status": driver["status"],
                    })
            record = {
                "season": season,
                "round": round_number,
                "event_id": event_id,
                "event_name": event_name,
                "event_date": event.get("date"),
                "status": status,
                "source": "Jolpica delayed CSV database dump",
                "source_schema_version": "jolpica-dump-v1",
                "dump_sha256": source_hash,
                "scheduled_laps": event.get("scheduled_laps"),
                "reported_completed_laps": event.get("completed_laps"),
                "has_time_data": event.get("has_time_data"),
                "result_rows": len(results),
                "result_driver_count": int(results["driver_id"].nunique()) if not results.empty else 0,
                "lap_rows": len(lap_frame),
                "lap_driver_count": int(lap_frame["driver_id"].nunique()) if not lap_frame.empty else 0,
                "lap_min": int(lap_frame["lap_number"].min()) if not lap_frame.empty else None,
                "lap_max": int(lap_frame["lap_number"].max()) if not lap_frame.empty else None,
            }
            atomic_json(record, target / "event.json")
            manifest_rows.append(record)
        except Exception as error:
            record = {
                "season": season,
                "round": round_number,
                "event_id": event_id,
                "event_name": event_name,
                "event_date": event.get("date"),
                "status": "failed",
                "source": "Jolpica delayed CSV database dump",
                "source_schema_version": "jolpica-dump-v1",
                "dump_sha256": source_hash,
                "error": f"{type(error).__name__}: {error}",
            }
            atomic_json(record, target / "event.json")
            manifest_rows.append(record)

    manifest = pd.DataFrame(manifest_rows)
    atomic_csv(manifest, output_dir / "coverage_manifest.csv")
    if driver_coverage_rows:
        atomic_csv(pd.DataFrame(driver_coverage_rows), output_dir / "driver_coverage.csv")
    season_summary = manifest.groupby("season", as_index=False).agg(
        scheduled_race_events=("event_id", "count"),
        completed_races=("status", lambda values: int((values == "complete").sum())),
        cancelled_races=("status", lambda values: int((values == "cancelled").sum())),
        failed_or_missing_races=("status", lambda values: int((values.isin(["failed", "missing_data"])).sum())),
        result_rows=("result_rows", "sum"),
        lap_rows=("lap_rows", "sum"),
    )
    atomic_csv(season_summary, output_dir / "coverage_by_season.csv")
    atomic_json({
        "source": "Jolpica delayed CSV database dump",
        "source_url": "https://api.jolpi.ca/data/dumps/download/delayed/?dump_type=csv",
        "dump_path": str(dump_path),
        "sha256": source_hash,
        "start_year": start_year,
        "end_year": end_year,
        "schema_version": "jolpica-dump-v1",
        "known_limitations": ["pit, tyre, sector and race-control data are not in this source export"],
    }, output_dir / "source_manifest.json")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-path", type=Path, default=PROJECT_ROOT / "data/raw/jolpica-f1-delayed.csv.zip")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/raw/race_sessions")
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2026)
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year must be <= --end-year")
    manifest = import_dump(args.dump_path, args.output_dir, args.start_year, args.end_year)
    print(manifest.groupby(["season", "status"]).size().to_string())
    return 1 if (manifest["status"] == "failed").any() or (manifest["status"] == "missing_data").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
