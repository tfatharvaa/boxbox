"""Join observed weather and race-control data at completed-lap cutoffs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

WEATHER_FEATURES = [
    "weather_air_temperature_c", "weather_track_temperature_c",
    "weather_humidity_pct", "weather_pressure_hpa", "weather_rainfall",
    "weather_wind_speed_mps", "weather_wind_direction_deg", "weather_age_s",
]
CONTROL_FEATURES = [
    "control_messages_so_far", "control_yellow_messages_so_far",
    "control_safety_car_messages_so_far", "control_vsc_messages_so_far",
    "control_red_flag_messages_so_far",
]
KEY = ["event_id", "driver_id", "cutoff_lap"]


def _read_parquet_parts(root: Path, table: str) -> pd.DataFrame:
    paths = [
        path for path in sorted((root / table).glob("season=*/part.parquet"))
        if int(path.parent.name.split("=")[1]) <= 2024
    ]
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True) if paths else pd.DataFrame()


def _stream_starts(intervals_root: Path) -> dict[str, pd.Timestamp]:
    manifest = json.loads((intervals_root / "manifest.json").read_text())
    return {
        f"{row['season']}-{int(row['round']):02d}": pd.Timestamp(row["stream_start_utc"]).tz_convert("UTC")
        for row in manifest.get("sessions", []) if row.get("stream_start_utc")
    }


def validate_historical_clock_bridges(lap_root: Path, intervals_root: Path,
                                     historical_root: Path, fastf1_root: Path) -> dict[str, dict[str, float]]:
    """Check elapsed-time weather feeds against their matched lap clocks."""
    starts = _stream_starts(intervals_root)
    evidence: dict[str, dict[str, float]] = {}
    for path in sorted(lap_root.glob("season=*/round=*/laps.json")):
        year = int(path.parts[-3].split("=")[1])
        rnd = int(path.parts[-2].split("=")[1])
        if year not in {2019, 2020, 2021, 2022}:
            continue
        event = f"{year}-{rnd:02d}"
        archive = pd.DataFrame(json.loads(path.read_text()))
        archive["driver_number"] = pd.to_numeric(archive["driver"], errors="coerce")
        archive["lap_number"] = pd.to_numeric(archive["lap"], errors="coerce")
        if year in {2019, 2020}:
            info_path = historical_root / f"season={year}" / f"round={rnd:02d}" / "session_info.json"
            if not info_path.is_file():
                raise ValueError(f"TracingInsights session clock missing for {event}")
            info = json.loads(info_path.read_text())
            lap_one = archive.loc[archive.lap_number.eq(1), "start_ns"].dropna().astype(float) / 1e9
            delta = (lap_one - float(info["session_start_time"])).abs()
            if delta.empty or float(delta.max()) > 0.01:
                raise ValueError(f"TracingInsights weather clock failed lap-start alignment for {event}")
            evidence[event] = {"lap1_start_abs_error_s": float(delta.max()), "matched_laps": int(len(lap_one))}
        else:
            fastf1_path = fastf1_root / f"season={year}" / f"round={rnd:02d}" / "laps.csv"
            if not fastf1_path.is_file() or event not in starts:
                raise ValueError(f"FastF1 lap clock or F1Archive stream origin missing for {event}")
            fastf1 = pd.read_csv(fastf1_path)
            fastf1["driver_number"] = pd.to_numeric(fastf1["DriverNumber"], errors="coerce")
            fastf1["lap_number"] = pd.to_numeric(fastf1["LapNumber"], errors="coerce")
            matched = archive.merge(fastf1[["driver_number", "lap_number", "Time_s"]], on=["driver_number", "lap_number"], how="inner")
            residual = pd.to_numeric(matched["Time_s"], errors="coerce") - pd.to_numeric(matched["end_ns"], errors="coerce") / 1e9
            residual = residual.dropna()
            med = float(residual.median()) if len(residual) else float("inf")
            spread = float((residual - med).abs().quantile(.95)) if len(residual) else float("inf")
            if len(residual) < 50 or abs(med) > 0.2 or spread > 0.2:
                raise ValueError(f"FastF1 weather clock failed F1Archive lap-end alignment for {event}: median={med:.3f}s p95={spread:.3f}s")
            evidence[event] = {"lap_end_median_error_s": med, "lap_end_abs_residual_p95_s": spread, "matched_laps": int(len(residual))}
    return evidence


def _archive_cutoff_rows(lap_root: Path, starts: dict[str, pd.Timestamp], driver_map: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for path in sorted(lap_root.glob("season=*/round=*/laps.json")):
        season = int(path.parts[-3].split("=")[1])
        round_number = int(path.parts[-2].split("=")[1])
        if season > 2022:
            continue
        event_id = f"{season}-{round_number:02d}"
        if event_id not in starts:
            raise ValueError(f"F1Archive UTC stream start missing for {event_id}")
        for row in json.loads(path.read_text()):
            if row.get("end_ns") is None or int(row.get("lap", 0)) < 1:
                continue
            rows.append({
                "event_id": event_id,
                "driver_number": pd.to_numeric(pd.Series([row.get("driver")]), errors="coerce").iloc[0],
                "cutoff_lap": int(row["lap"]),
                "cutoff_session_elapsed_s": int(row["end_ns"]) / 1e9,
                "cutoff_utc": starts[event_id] + pd.to_timedelta(int(row["end_ns"]), unit="ns"),
                "cutoff_clock_source": "F1Archive lap end_ns + stream_start_utc",
            })
    archive = pd.DataFrame(rows)
    if archive.empty:
        return archive
    archive = archive.merge(driver_map, on=["event_id", "driver_number"], how="inner", validate="many_to_one")
    archive = archive.drop(columns="driver_number")
    if archive.duplicated(KEY).any():
        raise ValueError("F1Archive cutoff times contain duplicate event/driver/lap keys")
    return archive


def _openf1_cutoff_rows(detail_root: Path, stints_path: Path, lap_root: Path,
                        driver_map: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    stints = pd.read_parquet(stints_path)
    sessions = stints[["session_key", "event_id"]].drop_duplicates()
    if sessions["session_key"].duplicated().any():
        raise ValueError("OpenF1 session key maps to multiple race events")
    event_by_session = sessions.set_index("session_key")["event_id"].to_dict()
    rows = []
    alignment: dict[str, float] = {}
    for path in sorted(detail_root.glob("*/*.json")):
        if int(path.parent.name) > 2024:
            continue
        document = json.loads(path.read_text())
        session_key = int(document["session"]["session_key"])
        event_id = event_by_session.get(session_key)
        if event_id is None:
            raise ValueError(f"OpenF1 session {session_key} has no event mapping")
        if int(event_id[:4]) > 2024:
            continue  # Keep the 2025–2026 test seasons unopened.
        records = document.get("endpoints", {}).get("laps", {}).get("records", [])
        for row in records:
            if row.get("date_start") is None or row.get("lap_duration") is None:
                continue
            start = pd.Timestamp(row["date_start"])
            if start.tzinfo is None:
                raise ValueError("OpenF1 lap date_start must include a timezone")
            rows.append({
                "event_id": event_id,
                "driver_number": pd.to_numeric(pd.Series([row.get("driver_number")]), errors="coerce").iloc[0],
                "cutoff_lap": int(row["lap_number"]),
                "lap_start_utc": start.tz_convert("UTC"),
                "cutoff_utc": start.tz_convert("UTC") + pd.to_timedelta(float(row["lap_duration"]), unit="s"),
                "cutoff_clock_source": "OpenF1 lap date_start + lap_duration",
            })
    openf1 = pd.DataFrame(rows)
    if openf1.empty:
        return openf1, alignment
    # OpenF1 documents date_start as approximate. Compare its lap starts with
    # F1Archive's independent nanosecond stream clock and reject event clocks
    # whose per-event residual is too large to support a safe as-of join.
    fa_rows = []
    for path in sorted(lap_root.glob("season=*/round=*/laps.json")):
        season = int(path.parts[-3].split("=")[1])
        if season < 2023:
            continue
        rnd = int(path.parts[-2].split("=")[1])
        event_id = f"{season}-{rnd:02d}"
        for row in json.loads(path.read_text()):
            if row.get("start_ns") is not None:
                fa_rows.append({"event_id": event_id, "driver_number": pd.to_numeric(pd.Series([row.get("driver")]), errors="coerce").iloc[0], "cutoff_lap": row.get("lap"), "archive_start_s": int(row["start_ns"]) / 1e9})
    if fa_rows:
        archive = pd.DataFrame(fa_rows)
        paired = openf1[["event_id", "driver_number", "cutoff_lap", "lap_start_utc"]].merge(
            archive, on=["event_id", "driver_number", "cutoff_lap"], how="inner", validate="one_to_one",
        )
        paired["start_residual_s"] = (
            pd.to_datetime(paired.lap_start_utc, utc=True, format="mixed").astype("int64") / 1e9
            - pd.to_numeric(paired.archive_start_s, errors="coerce")
        )
        paired = paired.loc[np.isfinite(paired.start_residual_s)]
        invalid_events: set[str] = set()
        accepted_keys: set[tuple[str, float, int]] = set()
        for event, group in paired.groupby("event_id"):
            offset = group.start_residual_s.median()
            centered = group.start_residual_s - offset
            p95 = float(centered.abs().quantile(.95))
            alignment[event] = p95
            if len(group) < 50 or p95 > 1.0:
                invalid_events.add(event)
                if len(group) < 50:
                    alignment[event] = float("inf")
                continue
            accepted = group.loc[centered.abs() <= 1.0, ["event_id", "driver_number", "cutoff_lap"]]
            accepted_keys.update((e, float(d), int(l)) for e, d, l in accepted.itertuples(index=False, name=None))
        expected_events = set(openf1.event_id)
        for event in expected_events - set(alignment):
            alignment[event] = float("inf")
            invalid_events.add(event)
        invalid_rows = []
        for row in openf1[["event_id", "driver_number", "cutoff_lap"]].itertuples(index=False, name=None):
            event, driver, lap = row
            invalid_rows.append(event in invalid_events or (event, float(driver), int(lap)) not in accepted_keys)
        openf1.loc[invalid_rows, "cutoff_utc"] = pd.NaT
        openf1.loc[openf1.event_id.isin(invalid_events), "cutoff_clock_source"] = "excluded: OpenF1/F1Archive clock residual exceeds 1s"
    openf1 = openf1.merge(driver_map, on=["event_id", "driver_number"], how="inner", validate="many_to_one")
    openf1 = openf1.drop(columns=["driver_number", "lap_start_utc"])
    if openf1.duplicated(KEY).any():
        raise ValueError("OpenF1 cutoff times contain duplicate event/driver/lap keys")
    openf1["cutoff_session_elapsed_s"] = np.nan
    valid_clock = openf1.cutoff_utc.notna()
    openf1.loc[valid_clock, "cutoff_clock_source"] = "OpenF1 lap date_start + lap_duration (cross-checked against F1Archive)"
    return openf1, alignment


def build_cutoff_times(lap_state: pd.DataFrame, f1archive_laps_root: Path, intervals_root: Path,
                       openf1_detail_root: Path, stints_path: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    driver_map = lap_state[["event_id", "driver_number", "driver_id"]].drop_duplicates()
    if driver_map.duplicated(["event_id", "driver_number"]).any():
        raise ValueError("lap state maps a driver number to multiple driver IDs in an event")
    starts = _stream_starts(intervals_root)
    archive = _archive_cutoff_rows(f1archive_laps_root, starts, driver_map)
    openf1, alignment = _openf1_cutoff_rows(openf1_detail_root, stints_path, f1archive_laps_root, driver_map)
    result = pd.concat([archive, openf1], ignore_index=True, sort=False)
    if result.duplicated(KEY).any():
        raise ValueError("cutoff clock sources overlap or contain duplicate keys")
    return result, alignment


def _normalise_observation_time(frame: pd.DataFrame, starts: dict[str, pd.Timestamp]) -> pd.DataFrame:
    data = frame.loc[frame.source_type.eq("observed_session")].copy()
    data["observation_utc"] = pd.Series(pd.NaT, index=data.index, dtype="datetime64[ns, UTC]")
    utc = data.source_time_kind.eq("utc_timestamp")
    data.loc[utc, "observation_utc"] = pd.to_datetime(data.loc[utc, "source_timestamp"], errors="coerce", utc=True, format="mixed")
    elapsed = data.source_time_kind.isin(["session_elapsed_seconds", "session_stream_elapsed_seconds"])
    for event, indices in data.loc[elapsed].groupby("event_id").groups.items():
        if event not in starts:
            continue
        seconds = pd.to_numeric(data.loc[indices, "session_elapsed_s"], errors="coerce")
        data.loc[indices, "observation_utc"] = starts[event] + pd.to_timedelta(seconds, unit="s")
    return data.loc[data.observation_utc.notna()].copy()


def _weather_values(row: pd.Series | None) -> dict[str, float]:
    aliases = {
        "weather_air_temperature_c": ("air_temperature", "AirTemp", "temperature_2m"),
        "weather_track_temperature_c": ("track_temperature", "TrackTemp"),
        "weather_humidity_pct": ("humidity", "Humidity", "relative_humidity_2m"),
        "weather_pressure_hpa": ("pressure", "Pressure"),
        "weather_rainfall": ("rainfall", "Rainfall", "rain", "precipitation"),
        "weather_wind_speed_mps": ("wind_speed", "WindSpeed", "wind_speed_10m"),
        "weather_wind_direction_deg": ("wind_direction", "WindDirection", "wind_direction_10m"),
    }
    values = {}
    for target, fields in aliases.items():
        value = next((row.get(field) for field in fields if row is not None and pd.notna(row.get(field))), np.nan)
        values[target] = float(pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0])
    return values


def _control_values(events: pd.DataFrame) -> dict[str, int]:
    fields = [c for c in ("message", "flag", "status", "category") if c in events]
    text = events[fields].fillna("").astype(str).agg(" ".join, axis=1).str.upper() if fields else pd.Series("", index=events.index)
    return {
        "control_messages_so_far": int(len(events)),
        "control_yellow_messages_so_far": int(text.str.contains(r"YELLOW", regex=True).sum()),
        "control_safety_car_messages_so_far": int(text.str.contains(r"SAFETY CAR|SC DEPLOYED", regex=True).sum()),
        "control_vsc_messages_so_far": int(text.str.contains(r"VIRTUAL SAFETY|VSC", regex=True).sum()),
        "control_red_flag_messages_so_far": int(text.str.contains(r"RED FLAG", regex=True).sum()),
    }


def attach_temporal_features(cutoffs: pd.DataFrame, weather: pd.DataFrame, race_control: pd.DataFrame,
                             stream_starts: dict[str, pd.Timestamp]) -> pd.DataFrame:
    """Attach only observed temporal data at or before each lap's UTC end."""
    required = {*KEY, "cutoff_utc"}
    if not required <= set(cutoffs):
        raise ValueError(f"cutoff table missing columns: {sorted(required - set(cutoffs))}")
    normalized_weather = _normalise_observation_time(weather, stream_starts)
    normalized_control = race_control.loc[
        race_control.source_type.eq("observed_session") & race_control.source_time_kind.eq("utc_timestamp")
    ].copy()
    normalized_control["observation_utc"] = pd.to_datetime(normalized_control.source_timestamp, errors="coerce", utc=True, format="mixed")
    normalized_control = normalized_control.loc[normalized_control.observation_utc.notna()]
    weather_groups = {event: group.sort_values("observation_utc") for event, group in normalized_weather.groupby("event_id", sort=False)}
    control_groups = {event: group.sort_values("observation_utc") for event, group in normalized_control.groupby("event_id", sort=False)}
    rows = []
    for cutoff in cutoffs.itertuples(index=False):
        when = pd.Timestamp(cutoff.cutoff_utc) if pd.notna(cutoff.cutoff_utc) else pd.NaT
        weather_rows = weather_groups.get(cutoff.event_id)
        selected_weather = None
        if weather_rows is not None and pd.notna(when):
            idx = weather_rows.observation_utc.searchsorted(when, side="right") - 1
            if idx >= 0:
                selected_weather = weather_rows.iloc[idx]
        if selected_weather is None:
            values = {name: np.nan for name in WEATHER_FEATURES}
        else:
            values = _weather_values(selected_weather)
            values["weather_age_s"] = max(0.0, (when - selected_weather.observation_utc).total_seconds())
        control_rows = control_groups.get(cutoff.event_id)
        if control_rows is None or pd.isna(when):
            selected_control = pd.DataFrame()
        else:
            count = control_rows.observation_utc.searchsorted(when, side="right")
            selected_control = control_rows.iloc[:count]
        if control_rows is None or pd.isna(when):
            control_values = {name: np.nan for name in CONTROL_FEATURES}
        else:
            control_values = _control_values(selected_control)
        rows.append({**dict(zip(KEY, (cutoff.event_id, cutoff.driver_id, cutoff.cutoff_lap))), **values, **control_values})
    features = pd.DataFrame(rows)
    if features.duplicated(KEY).any():
        raise ValueError("temporal features contain duplicate cutoff keys")
    return cutoffs.merge(features, on=KEY, how="left", validate="one_to_one")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/experiments/b004/features.parquet"))
    parser.add_argument("--lap-state", type=Path, default=Path("data/versions/race-lap-state-v6-35a8f63cef1f8b03/lap_state.parquet"))
    parser.add_argument("--temporal-root", type=Path, default=Path("data/versions/race-temporal-data-v7-81100449e538b460"))
    parser.add_argument("--f1archive-laps-root", type=Path, default=Path("data/raw/f1archive_laps/f1archive-laps-v1-fab8139cf3d3ae15"))
    parser.add_argument("--intervals-root", type=Path, default=Path("data/raw/f1archive_intervals/f1archive-intervals-v1-04d4aed7479b79e3"))
    parser.add_argument("--historical-root", type=Path, default=Path("data/raw/tracinginsights_race_tables/tracinginsights-race-tables-v1-15d832bbe1cdd53d"))
    parser.add_argument("--fastf1-root", type=Path, default=Path("data/raw/fastf1_races"))
    parser.add_argument("--openf1-detail-root", type=Path, default=Path("data/raw/openf1_race_detail"))
    parser.add_argument("--stints", type=Path, default=Path("data/versions/openf1-tyre-v1-e8147be3c2df36bc/stints.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/experiments/b004/features_with_temporal.parquet"))
    args = parser.parse_args()
    # Keep final test seasons out of this validation artifact entirely.
    base = pd.read_parquet(args.features, filters=[("season", "<=", 2024)])
    lap_state = pd.read_parquet(args.lap_state, columns=["event_id", "driver_number", "driver_id"])
    lap_state = lap_state.loc[lap_state.event_id.str[:4].astype(int) <= 2024]
    historical_alignment = validate_historical_clock_bridges(args.f1archive_laps_root, args.intervals_root, args.historical_root, args.fastf1_root)
    cutoffs, alignment = build_cutoff_times(lap_state, args.f1archive_laps_root, args.intervals_root, args.openf1_detail_root, args.stints)
    cutoffs = cutoffs.merge(base[KEY], on=KEY, how="inner", validate="one_to_one")
    weather = _read_parquet_parts(args.temporal_root, "weather_observations")
    control = _read_parquet_parts(args.temporal_root, "race_control_events")
    stream_starts = _stream_starts(args.intervals_root)
    joined = attach_temporal_features(cutoffs, weather, control, stream_starts)
    result = base.merge(joined.drop(columns="cutoff_clock_source"), on=KEY, how="left", validate="one_to_one")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    manifest = {
        "experiment_id": "B-004-temporal-clock-alignment-v1",
        "clock_rule": "2019–2022 cutoffs use F1Archive lap end_ns plus per-session stream_start_utc. 2023–2024 cutoffs use OpenF1 lap date_start plus lap_duration; because date_start is approximate, lap starts are checked against independent F1Archive nanosecond starts, and any event p95 residual or individual row residual above 1 second is excluded. The 2025–2026 test seasons are not read.",
        "weather_rule": "Observed session weather only. Session-elapsed weather is converted using F1Archive stream_start_utc after cross-source lap-clock validation. ERA5 modeled weather is excluded.",
        "race_control_rule": "Only observed race-control events with verified UTC timestamps are counted. Rows with unknown time origin are excluded.",
        "openf1_alignment_p95_abs_residual_s_by_event": alignment,
        "openf1_clock_excluded_events": [event for event, value in alignment.items() if not np.isfinite(value) or value > 1.0],
        "cutoff_rows_without_valid_clock": int(cutoffs.cutoff_utc.isna().sum()),
        "historical_clock_alignment_by_event": historical_alignment,
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.features, args.lap_state)},
        "temporal_dataset_version": json.loads((args.temporal_root / "manifest.json").read_text())["dataset_version"],
        "rows": len(result), "feature_columns": WEATHER_FEATURES + CONTROL_FEATURES,
        "unknown_race_control_rows_excluded": int((control.source_type.eq("observed_session") & ~control.source_time_kind.eq("utc_timestamp")).sum()),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"rows={len(result)} weather_available={result.weather_air_temperature_c.notna().sum()} control_available={(result.control_messages_so_far > 0).sum()} output={args.output}")
    valid_alignment = [value for value in alignment.values() if np.isfinite(value) and value <= 1.0]
    print(f"openf1_events_clock_checked={len(alignment)} excluded={sum(not np.isfinite(value) or value > 1.0 for value in alignment.values())} alignment_p95_max_s={max(valid_alignment, default=0):.3f} invalid_cutoffs={cutoffs.cutoff_utc.isna().sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
