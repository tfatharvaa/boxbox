"""Normalize timestamped intervals, positions, weather and race-control sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

TRANSFORMATION_VERSION = "race-temporal-data-v2"
TABLES = ("openf1_intervals", "position_samples", "weather_observations", "race_control_events", "track_status", "session_status")


def normalize_gap_value(value: Any) -> tuple[str | None, float | None, float | None]:
    if value is None or pd.isna(value):
        return None, None, None
    raw = str(value)
    try:
        return raw, float(value), None
    except (TypeError, ValueError):
        match = re.fullmatch(r"\+?(\d+)\s+LAP(?:S)?", raw.strip(), re.IGNORECASE)
        return raw, None, float(match.group(1)) if match else None


def observations_as_of(
    frame: pd.DataFrame,
    cutoff: str | float,
    *,
    time_kind: str,
    local_timezone: str | None = None,
) -> pd.DataFrame:
    """Return only observations at or before a cutoff in the source's own time basis."""
    if frame.empty:
        return frame.copy()
    if "source_time_kind" in frame and not frame["source_time_kind"].dropna().eq(time_kind).all():
        raise ValueError("as-of query must select one consistent source time kind")
    if time_kind == "session_elapsed_seconds":
        if "session_elapsed_s" not in frame:
            raise ValueError("session elapsed time is unavailable")
        values = pd.to_numeric(frame["session_elapsed_s"], errors="coerce")
        mask = values <= float(cutoff)
    elif time_kind in {"utc_timestamp", "local_hour"}:
        if "source_timestamp" not in frame:
            raise ValueError("source timestamp is unavailable")
        cutoff_time = pd.Timestamp(cutoff)
        if cutoff_time.tzinfo is None:
            raise ValueError("cutoff timestamp must include a timezone")
        cutoff_utc = cutoff_time.tz_convert("UTC")
        timestamps = pd.to_datetime(frame["source_timestamp"], errors="coerce")
        if time_kind == "utc_timestamp":
            timestamps = pd.to_datetime(frame["source_timestamp"], errors="coerce", utc=True)
        else:
            if not local_timezone:
                raise ValueError("local reanalysis time requires its event timezone")
            zone = ZoneInfo(local_timezone)
            timestamps = timestamps.map(lambda value: value.tz_localize(zone).tz_convert("UTC") if pd.notna(value) and value.tzinfo is None else value.tz_convert("UTC") if pd.notna(value) else pd.NaT)
        mask = timestamps <= cutoff_utc
    else:
        raise ValueError(f"unsupported source time kind: {time_kind}")
    return frame.loc[mask.fillna(False)].copy()


def add_context(rows: list[dict[str, Any]], values: list[dict[str, Any]], session: dict[str, Any], source: str, source_type: str) -> None:
    for row in values:
        date_value = row.get("date", row.get("source_timestamp"))
        elapsed = row.get("Time_s", row.get("SessionTime_s"))
        time_kind = "utc_timestamp" if row.get("date") is not None else (
            "local_hour" if source_type == "modeled_reanalysis" and date_value is not None else (
                "session_elapsed_seconds" if elapsed is not None else "unknown"
            )
        )
        normalized = {**row}
        for field in ("interval", "gap_to_leader"):
            if field in normalized:
                raw, seconds, laps = normalize_gap_value(normalized[field])
                normalized[field] = raw
                normalized[f"{field}_s"] = seconds
                normalized[f"{field}_laps"] = laps
        rows.append({
            **normalized,
            "event_id": session["event_id"], "season": session["season"], "round": session["round"],
            "session_key": session.get("session_key"), "source": source,
            "source_type": source_type, "source_timestamp": date_value,
            "session_elapsed_s": elapsed,
            "source_time_kind": time_kind,
        })


def load_openf1_year(detail_root: Path, stint_path: Path, year: int) -> dict[str, list[dict[str, Any]]]:
    stints = pd.read_parquet(stint_path)
    lookup = stints[["session_key", "event_id", "season", "round"]].drop_duplicates()
    if lookup["session_key"].duplicated().any():
        raise ValueError("OpenF1 session key maps to multiple race events")
    sessions = lookup.set_index("session_key").to_dict("index")
    result = {table: [] for table in TABLES}
    for path in sorted((detail_root / str(year)).glob("*.json")):
        document = json.loads(path.read_text())
        key = int(document["session"]["session_key"])
        if key not in sessions:
            raise ValueError(f"OpenF1 session {key} has no event map")
        session = {**sessions[key], "session_key": key}
        endpoints = document.get("endpoints", {})
        for endpoint, table in (("intervals", "openf1_intervals"), ("position", "position_samples"), ("weather", "weather_observations"), ("race_control", "race_control_events")):
            add_context(result[table], endpoints.get(endpoint, {}).get("records", []), session, f"OpenF1 /v1/{endpoint}", "observed_session")
    return result


def load_fastf1_year(fastf1_root: Path, year: int) -> dict[str, list[dict[str, Any]]]:
    result = {table: [] for table in TABLES}
    for metadata_path in sorted((fastf1_root / f"season={year}").glob("round=*/event.json")):
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") != "complete":
            continue
        session = {"event_id": metadata["event_id"], "season": year, "round": metadata["round"], "session_key": None}
        for filename, table in (("weather.csv", "weather_observations"), ("race_control.csv", "race_control_events"), ("track_status.csv", "track_status"), ("session_status.csv", "session_status")):
            frame = pd.read_csv(metadata_path.parent / filename)
            add_context(result[table], frame.to_dict("records"), session, f"FastF1 {metadata.get('source_version', '')} / {filename}", "observed_session")
    return result


def load_openmeteo_year(weather_root: Path, year: int) -> dict[str, list[dict[str, Any]]]:
    result = {table: [] for table in TABLES}
    for path in sorted((weather_root / f"season={year}").glob("round=*.json")):
        document = json.loads(path.read_text())
        race = document["race"]
        hourly = document["hourly"]
        values = []
        for index, timestamp in enumerate(hourly["time"]):
            values.append({
                "source_timestamp": timestamp,
                "source_timezone": document.get("timezone"),
                **{field: hourly[field][index] for field in hourly if field != "time"},
            })
        session = {"event_id": race["event_id"], "season": year, "round": race["round"], "session_key": None}
        add_context(result["weather_observations"], values, session, "Open-Meteo ERA5 historical reanalysis", "modeled_reanalysis")
    return result


def build_dataset(detail_root: Path, fastf1_root: Path, weather_root: Path, stint_path: Path, output_root: Path) -> Path:
    input_paths = (
        [(f"openf1/{path.relative_to(detail_root)}", path) for path in sorted(detail_root.glob("*/*.json"))]
        + [(f"fastf1/{path.relative_to(fastf1_root)}", path) for path in sorted(fastf1_root.glob("season=*/round=*/event.json"))]
        + [(f"openmeteo/{path.relative_to(weather_root)}", path) for path in sorted(weather_root.glob("season=*/round=*.json"))]
        + [("openf1_stints/stints.parquet", stint_path)]
    )
    source_hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in input_paths}
    version_hash = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()[:16]
    dataset_version = f"{TRANSFORMATION_VERSION}-{version_hash}"
    output_root.mkdir(parents=True, exist_ok=True)
    target = output_root / dataset_version
    if target.exists():
        return target
    with tempfile.TemporaryDirectory(prefix=f".{dataset_version}-", dir=output_root) as temp:
        temporary = Path(temp)
        file_hashes: dict[str, str] = {}
        coverage: dict[str, dict[str, int]] = {table: {} for table in TABLES}
        field_nonnull: dict[str, dict[str, int]] = {}
        for year in range(2019, 2027):
            if year in {2019, 2020}:
                loaded = load_openmeteo_year(weather_root, year)
            elif year in {2021, 2022}:
                loaded = load_fastf1_year(fastf1_root, year)
            else:
                loaded = load_openf1_year(detail_root, stint_path, year)
            for table, rows in loaded.items():
                if not rows:
                    continue
                frame = pd.DataFrame(rows)
                relative = Path(table) / f"season={year}" / "part.parquet"
                data_path = temporary / relative
                data_path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(data_path, index=False)
                file_hashes[str(relative)] = hashlib.sha256(data_path.read_bytes()).hexdigest()
                coverage[table][str(year)] = len(frame)
                for field in ("interval", "gap_to_leader", "air_temperature", "track_temperature", "temperature_2m", "rainfall", "rain", "message", "flag", "position"):
                    if field in frame:
                        field_nonnull.setdefault(field, {})[str(year)] = int(frame[field].notna().sum())
        manifest = {
            "dataset_version": dataset_version,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "transformation_version": TRANSFORMATION_VERSION,
            "source_hashes": source_hashes,
            "row_count_by_table_and_season": coverage,
            "field_nonnull_by_season": field_nonnull,
            "source_time_rule": "Rows retain their source timestamp or session elapsed seconds. Consumers must filter at the prediction cutoff before joining; unknown source time is not eligible as a time-varying feature.",
            "weather_source_rule": "observed_session and modeled_reanalysis remain distinct; modeled reanalysis is not an observed track reading.",
            "files": file_hashes,
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temporary.rename(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail-root", type=Path, default=Path("data/raw/openf1_race_detail"))
    parser.add_argument("--fastf1-root", type=Path, default=Path("data/raw/fastf1_races"))
    parser.add_argument("--weather-root", type=Path, default=Path("data/raw/openmeteo_era5_weather"))
    parser.add_argument("--stint-path", type=Path, default=Path("data/versions/openf1-tyre-v1-e8147be3c2df36bc/stints.parquet"))
    parser.add_argument("--output-root", type=Path, default=Path("data/versions"))
    args = parser.parse_args()
    target = build_dataset(args.detail_root, args.fastf1_root, args.weather_root, args.stint_path, args.output_root)
    print(f"dataset={target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
