"""Read cutoff-bounded historical race snapshots for the replay UI."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


class ReplayNotFoundError(ValueError):
    """The requested race or lap is absent from the installed dataset."""


class ReplayDataUnavailable(RuntimeError):
    """The local replay dataset is missing or cannot be selected safely."""


def _dataset_dir(
    *,
    exact_env: str,
    root_env: str,
    version_prefix: str,
    required: bool,
) -> tuple[Path | None, str | None]:
    exact = os.getenv(exact_env)
    if exact:
        directory = Path(exact).expanduser().resolve()
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            if required:
                raise ReplayDataUnavailable(f"{version_prefix} manifest is unavailable")
            return None, None
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            if not required:
                return None, None
            raise ReplayDataUnavailable(f"{version_prefix} manifest is unreadable") from error
        version = manifest.get("dataset_version")
        if not isinstance(version, str) or not version.startswith(version_prefix):
            if not required:
                return None, None
            raise ReplayDataUnavailable(f"selected dataset is not compatible with {version_prefix}")
        return directory, version

    versions_root = Path(os.getenv(root_env, str(ROOT / "data" / "versions"))).expanduser()
    candidates = sorted(
        path.parent for path in versions_root.glob(f"{version_prefix}*/manifest.json")
    )
    if not candidates:
        if required:
            raise ReplayDataUnavailable(f"no {version_prefix} dataset is installed")
        return None, None
    if len(candidates) > 1:
        if required:
            raise ReplayDataUnavailable(
                f"multiple {version_prefix} datasets are installed; select a dataset version"
            )
        return None, None
    try:
        manifest = json.loads((candidates[0] / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        if not required:
            return None, None
        raise ReplayDataUnavailable(f"{version_prefix} manifest is unreadable") from error
    version = manifest.get("dataset_version")
    if not isinstance(version, str) or not version.startswith(version_prefix):
        if not required:
            return None, None
        raise ReplayDataUnavailable(f"installed dataset is not compatible with {version_prefix}")
    return candidates[0], version


def _lap_dataset() -> tuple[Path, str]:
    directory, version = _dataset_dir(
        exact_env="F1_RACE_LAP_STATE_DIR",
        root_env="F1_RACE_LAP_STATE_ROOT",
        version_prefix="race-lap-state-v9-",
        required=True,
    )
    assert directory is not None and version is not None
    if not (directory / "lap_state.parquet").is_file():
        raise ReplayDataUnavailable("installed lap-state table is unavailable")
    return directory, version


def _temporal_dataset() -> tuple[Path | None, str | None]:
    return _dataset_dir(
        exact_env="F1_RACE_TEMPORAL_DIR",
        root_env="F1_RACE_TEMPORAL_ROOT",
        version_prefix="race-temporal-data-v7-",
        required=False,
    )


def _safe_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError, ValueError:
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def get_replay_races() -> list[dict[str, Any]]:
    directory, version = _lap_dataset()
    path = directory / "lap_state.parquet"
    try:
        stat = path.stat()
    except OSError as error:
        raise ReplayDataUnavailable("installed lap-state table could not be read") from error
    rows = _race_index(path, version, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    return [row.copy() for row in rows]


@lru_cache(maxsize=2)
def _race_index(path: Path, version: str, inode: int, modified: int, changed: int, size: int):
    try:
        with duckdb.connect(database=":memory:") as connection:
            rows = connection.execute(
                """
                SELECT season, round, event_name, event_id,
                       max(lap_number) AS max_lap,
                       count(DISTINCT driver_id) AS driver_count
                FROM read_parquet(?)
                GROUP BY season, round, event_name, event_id
                ORDER BY season, round
                """,
                [str(path)],
            ).fetchdf()
            supported = connection.execute(
                """
                WITH laps AS (
                    SELECT season, round, event_name, event_id, driver_id,
                           try_cast(lap_number AS INTEGER) AS lap_number,
                           try_cast(position AS DOUBLE) AS position,
                           try_cast(f1archive_end_ns AS BIGINT) AS end_ns
                    FROM read_parquet(?)
                ), leaders AS (
                    SELECT season, round, event_name, event_id, lap_number,
                           min(end_ns) AS cutoff_ns
                    FROM laps
                    WHERE position = 1 AND end_ns IS NOT NULL AND lap_number BETWEEN 1 AND 10
                    GROUP BY season, round, event_name, event_id, lap_number
                ), coverage AS (
                    SELECT leaders.season, leaders.round, leaders.event_id,
                           leaders.lap_number,
                           count(DISTINCT laps.driver_id) FILTER (
                               WHERE laps.lap_number <= leaders.lap_number
                           ) AS expected_drivers,
                           count(DISTINCT laps.driver_id) FILTER (
                               WHERE laps.lap_number <= leaders.lap_number
                                 AND laps.end_ns IS NOT NULL
                                 AND laps.end_ns <= leaders.cutoff_ns
                           ) AS aligned_drivers
                    FROM leaders
                    JOIN laps USING (season, round, event_id)
                    GROUP BY leaders.season, leaders.round, leaders.event_id,
                             leaders.lap_number
                )
                SELECT season, round, event_id,
                       max(lap_number) FILTER (
                           WHERE expected_drivers > 0
                             AND expected_drivers = aligned_drivers
                             AND lap_number BETWEEN 1 AND 10 -- prefer opening-phase strategy snapshots
                       ) AS default_lap
                FROM coverage
                GROUP BY season, round, event_id
                """,
                [str(path)],
            ).fetchdf()
    except (duckdb.Error, OSError) as error:
        raise ReplayDataUnavailable("installed lap-state table could not be read") from error
    defaults = {
        str(row.event_id): int(row.default_lap)
        for row in supported.itertuples(index=False)
        if pd.notna(row.default_lap)
    }
    return [
        {
            "year": int(row.season),
            "round": int(row.round),
            "event": str(row.event_name),
            "event_id": str(row.event_id),
            "max_lap": int(row.max_lap),
            "driver_count": int(row.driver_count),
            "default_lap": defaults.get(str(row.event_id)),
            "dataset_version": version,
        }
        for row in rows.itertuples(index=False)
    ]


def _cutoff_events(
    temporal_dir: Path | None,
    year: int,
    event_id: str,
    cutoff_lap: int,
) -> tuple[list[dict[str, Any]], bool]:
    if temporal_dir is None:
        return [], False
    collected: list[dict[str, Any]] = []
    event_rows_available = False
    for table, kind in (("race_control_events", "race_control"), ("track_status", "track_status")):
        paths = sorted((temporal_dir / table / f"season={year}").glob("part.parquet"))
        if not paths:
            continue
        try:
            frame = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
        except (OSError, ValueError) as error:
            raise ReplayDataUnavailable(f"installed {table} data could not be read") from error
        columns = {str(column).lower(): column for column in frame.columns}
        event_id_column = columns.get("event_id")
        lap_column = columns.get("lap") or columns.get("lap_number")
        if event_id_column is None or lap_column is None:
            continue
        event_rows = frame.loc[frame[event_id_column].astype("string").eq(event_id)].copy()
        event_rows_available = event_rows_available or not event_rows.empty
        event_rows["_reported_lap"] = pd.to_numeric(event_rows[lap_column], errors="coerce")
        source_type_column = columns.get("source_type")
        if source_type_column is None:
            modeled_rows = pd.Series(False, index=event_rows.index)
        else:
            modeled_rows = event_rows[source_type_column].astype("string").eq("modeled_reanalysis")
        event_rows = event_rows.loc[
            event_rows["_reported_lap"].notna()
            & event_rows["_reported_lap"].le(cutoff_lap)
            & ~modeled_rows
        ]
        for row in event_rows.to_dict(orient="records"):
            row_columns = {str(column).lower(): column for column in row}

            def value(name: str) -> Any:
                return row.get(row_columns.get(name, name))

            message = _safe_value(value("message"))
            if message is None:
                message = _safe_value(value("category"))
            driver_number = value("driver_number")
            if driver_number is None:
                driver_number = value("racingnumber")
            number = pd.to_numeric(pd.Series([driver_number]), errors="coerce").iloc[0]
            timestamp = _safe_value(value("source_timestamp"))
            if timestamp is None:
                timestamp = _safe_value(value("date"))
            collected.append(
                {
                    "lap": int(row["_reported_lap"]),
                    "kind": kind,
                    "message": message,
                    "status": _safe_value(value("status")),
                    "flag": _safe_value(value("flag")),
                    "source": _safe_value(value("source")),
                    "source_time_kind": _safe_value(value("source_time_kind")),
                    "source_timestamp": timestamp,
                    "driver_number": int(number)
                    if pd.notna(number) and float(number).is_integer()
                    else None,
                    "source_type": _safe_value(value("source_type")),
                }
            )
    collected.sort(key=lambda event: (event["lap"], event["kind"], event["message"] or ""))
    return collected, event_rows_available


def get_replay_state(
    year: int,
    event: str,
    lap: int,
    round_number: int | None = None,
) -> dict[str, Any]:
    if lap < 1:
        raise ReplayNotFoundError("lap number must be positive")
    directory, version = _lap_dataset()
    table = directory / "lap_state.parquet"
    try:
        with duckdb.connect(database=":memory:") as connection:
            matches = connection.execute(
                """
                SELECT event_id, round, max(lap_number) AS max_lap
                FROM read_parquet(?)
                WHERE season = ? AND event_name = ?
                  AND (? IS NULL OR round = ?)
                GROUP BY event_id, round
                ORDER BY round
                """,
                [str(table), year, event, round_number, round_number],
            ).fetchall()
            if not matches:
                raise ReplayNotFoundError(f"race not found: {year} {event}")
            if len(matches) != 1:
                raise ReplayNotFoundError(f"race selection is ambiguous: {year} {event}")
            event_id, resolved_round, max_lap = matches[0]
            if lap > int(max_lap):
                raise ReplayNotFoundError(f"lap {lap} is outside the available race distance")
            frame = connection.execute(
                """
                SELECT * FROM read_parquet(?)
                WHERE event_id = ? AND lap_number <= ?
                """,
                [str(table), event_id, lap],
            ).fetchdf()
    except ReplayNotFoundError:
        raise
    except (duckdb.Error, OSError) as error:
        raise ReplayDataUnavailable("installed lap-state table could not be read") from error

    if frame.empty:
        raise ReplayNotFoundError(f"no driver state is available at lap {lap}")
    cutoff_time_ns = None
    snapshot_alignment = "lap_number_fallback"
    if {"f1archive_end_ns", "position"} <= set(frame.columns):
        lap_numbers = pd.to_numeric(frame["lap_number"], errors="coerce")
        positions = pd.to_numeric(frame["position"], errors="coerce")
        end_times = pd.to_numeric(frame["f1archive_end_ns"], errors="coerce")
        leaders = frame.loc[lap_numbers.eq(lap) & positions.eq(1) & end_times.notna()]
        if leaders.empty:
            raise ReplayDataUnavailable(
                "timestamped leader crossing is unavailable at the requested lap"
            )
        cutoff_time_ns = int(pd.to_numeric(leaders["f1archive_end_ns"]).min())
        timed = frame.loc[end_times.notna() & end_times.le(cutoff_time_ns)].copy()
        if timed.empty:
            raise ReplayDataUnavailable("no timestamped driver state exists at the race cutoff")
        expected_drivers = set(frame["driver_id"].astype(str))
        aligned_drivers = set(timed["driver_id"].astype(str))
        if expected_drivers != aligned_drivers:
            raise ReplayDataUnavailable(
                "timestamped cutoff state is incomplete for one or more drivers"
            )
        timed["_end_ns_sort"] = pd.to_numeric(timed["f1archive_end_ns"], errors="coerce")
        timed = timed.sort_values(["_end_ns_sort", "lap_number"])
        frame = (
            timed.groupby("driver_id", as_index=False, sort=False)
            .tail(1)
            .drop(columns="_end_ns_sort")
        )
        snapshot_alignment = "f1archive_common_cutoff"
    frame["_position_sort"] = pd.to_numeric(frame.get("position"), errors="coerce")
    frame = frame.sort_values(["_position_sort", "driver_id"], na_position="last")
    columns = {
        "driver_id": "driver_id",
        "driver_number": "driver_number",
        "lap_number": "completed_lap",
        "position": "position",
        "lap_time": "lap_time_s",
        "sector1_time_s": "sector1_time_s",
        "sector2_time_s": "sector2_time_s",
        "sector3_time_s": "sector3_time_s",
        "compound": "compound",
        "tyre_age": "tyre_age",
        "stint_number": "stint_number",
        "pit_stops_to_lap": "pit_stops_to_lap",
        "lap_line_gap_to_leader_s": "gap_to_leader_s",
        "lap_line_interval_to_ahead_s": "interval_to_ahead_s",
        "leader_laps_ahead_at_line": "laps_behind_leader",
        "track_status_code": "track_status",
    }
    drivers = [
        {target: _safe_value(row.get(source)) for source, target in columns.items()}
        for row in frame.to_dict(orient="records")
    ]
    if cutoff_time_ns is not None:
        for driver, end_ns in zip(drivers, frame["f1archive_end_ns"], strict=True):
            driver["elapsed_since_line_s"] = (cutoff_time_ns - int(end_ns)) / 1e9
            driver["reported_deficit_at_line"] = driver["laps_behind_leader"]
            driver["laps_behind_leader"] = lap - int(driver["completed_lap"])
    try:
        temporal_dir, temporal_version = _temporal_dataset()
        events, event_data_available = _cutoff_events(
            temporal_dir,
            year,
            str(event_id),
            lap,
        )
    except ReplayDataUnavailable:
        temporal_version = None
        events, event_data_available = [], False
    return {
        "year": year,
        "round": int(resolved_round),
        "event": event,
        "event_id": str(event_id),
        "lap": lap,
        "cutoff_time_ns": cutoff_time_ns,
        "snapshot_alignment": snapshot_alignment,
        "max_lap": int(max_lap),
        "dataset_version": version,
        "temporal_dataset_version": temporal_version,
        "drivers": drivers,
        "events": events,
        "event_data_available": event_data_available,
    }
