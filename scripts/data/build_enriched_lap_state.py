"""Build a versioned lap-state table from the completed local source layers."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

TRANSFORMATION_VERSION = "race-lap-state-v2"
KEY = ["event_id", "driver_id", "lap_number"]
NUMBER_KEY = ["event_id", "driver_number", "lap_number"]


def event_id(season: int, round_number: int) -> str:
    return f"{int(season)}-{int(round_number):02d}"


def load_openf1_lap_supplements(detail_root: Path, stint_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    stints = pd.read_parquet(stint_path)
    lookup = stints[["session_key", "event_id", "season", "round"]].drop_duplicates()
    if lookup["session_key"].duplicated().any():
        raise ValueError("OpenF1 session key maps to multiple race events")
    mapping = lookup.set_index("session_key").to_dict("index")
    lap_rows, pit_rows = [], []
    for path in sorted(detail_root.glob("*/*.json")):
        document = json.loads(path.read_text())
        session_key = int(document["session"]["session_key"])
        if session_key not in mapping:
            raise ValueError(f"OpenF1 session {session_key} has no event map from stint inventory")
        context = mapping[session_key]
        for row in document.get("endpoints", {}).get("laps", {}).get("records", []):
            lap_rows.append({
                "event_id": context["event_id"],
                "driver_number": row.get("driver_number"), "lap_number": row.get("lap_number"),
                "openf1_sector1_s": row.get("duration_sector_1"),
                "openf1_sector2_s": row.get("duration_sector_2"),
                "openf1_sector3_s": row.get("duration_sector_3"),
            })
        for row in document.get("endpoints", {}).get("pit", {}).get("records", []):
            if row.get("lap_number") is None:
                continue
            pit_rows.append({
                "event_id": context["event_id"], "driver_number": row.get("driver_number"),
                "lap_number": row.get("lap_number"), "openf1_lane_duration_s": row.get("lane_duration"),
                "openf1_stop_duration_s": row.get("stop_duration"),
            })
    laps = pd.DataFrame(lap_rows)
    pits = pd.DataFrame(pit_rows)
    if not laps.empty:
        laps["driver_number"] = pd.to_numeric(laps["driver_number"], errors="coerce")
        laps["lap_number"] = pd.to_numeric(laps["lap_number"], errors="coerce")
        laps = laps.dropna(subset=["driver_number", "lap_number"])
        if laps.duplicated(NUMBER_KEY).any():
            raise ValueError("OpenF1 laps contain duplicate event/driver/lap keys")
    if not pits.empty:
        pits["driver_number"] = pd.to_numeric(pits["driver_number"], errors="coerce")
        pits["lap_number"] = pd.to_numeric(pits["lap_number"], errors="coerce")
        pits = pits.dropna(subset=["driver_number", "lap_number"])
        pits = pits.groupby(NUMBER_KEY, as_index=False).agg({
            "openf1_lane_duration_s": "max", "openf1_stop_duration_s": "max",
        })
    return laps, pits


def load_fastf1_laps(fastf1_root: Path) -> pd.DataFrame:
    rows = []
    for metadata_path in sorted(fastf1_root.glob("season=*/round=*/event.json")):
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") != "complete":
            continue
        frame = pd.read_csv(metadata_path.parent / "laps.csv")
        if frame.empty:
            continue
        frame["event_id"] = event_id(metadata["season"], metadata["round"])
        frame["driver_number"] = pd.to_numeric(frame["DriverNumber"], errors="coerce")
        frame["lap_number"] = pd.to_numeric(frame["LapNumber"], errors="coerce")
        for source, target in (
            ("Sector1Time_s", "fastf1_sector1_s"), ("Sector2Time_s", "fastf1_sector2_s"),
            ("Sector3Time_s", "fastf1_sector3_s"), ("Compound", "fastf1_compound"),
            ("TyreLife", "fastf1_tyre_age"), ("Stint", "fastf1_stint_number"),
        ):
            frame[target] = frame[source] if source in frame else pd.NA
        rows.append(frame[["event_id", "driver_number", "lap_number", "fastf1_sector1_s", "fastf1_sector2_s", "fastf1_sector3_s", "fastf1_compound", "fastf1_tyre_age", "fastf1_stint_number"]])
    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not result.empty:
        result = result.dropna(subset=["driver_number", "lap_number"])
        if result.duplicated(NUMBER_KEY).any():
            raise ValueError("FastF1 laps contain duplicate event/driver/lap keys")
    return result


def load_jolpica_pits(pit_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(pit_root.glob("season=*/round=*/pitstops.csv")):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["event_id"] = [event_id(y, r) for y, r in zip(frame["season"], frame["round"])]
        frame["lap_number"] = pd.to_numeric(frame["lap_number"], errors="coerce")
        rows.append(frame)
    if not rows:
        return pd.DataFrame(columns=KEY + ["pit_stop_count_on_lap", "jolpica_stop_duration_s"])
    frame = pd.concat(rows, ignore_index=True).dropna(subset=["lap_number"])
    return frame.groupby(KEY, as_index=False).agg(
        pit_stop_count_on_lap=("stop_number", "count"),
        jolpica_stop_duration_s=("stop_duration_s", "first"),
    )


def load_tracinginsights_laps(source_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(source_root.glob("season=20[12][09]/round=*/session_laptimes.json")):
        season = int(path.parts[-3].split("=")[1])
        round_number = int(path.parts[-2].split("=")[1])
        columns = json.loads(path.read_text())
        lengths = {len(value) for value in columns.values() if isinstance(value, list)}
        if len(lengths) != 1:
            raise ValueError(f"unaligned TracingInsights columns in {path}")
        count = next(iter(lengths), 0)
        for index in range(count):
            rows.append({
                "event_id": event_id(season, round_number),
                "driver_number": columns.get("dNum", [None] * count)[index],
                "lap_number": columns.get("lap", [None] * count)[index],
                "tracinginsights_sector1_s": columns.get("s1", [None] * count)[index],
                "tracinginsights_sector2_s": columns.get("s2", [None] * count)[index],
                "tracinginsights_sector3_s": columns.get("s3", [None] * count)[index],
                "tracinginsights_compound": columns.get("compound", [None] * count)[index],
                "tracinginsights_tyre_age": columns.get("life", [None] * count)[index],
                "tracinginsights_stint_number": columns.get("stint", [None] * count)[index],
                "tracinginsights_position": columns.get("pos", [None] * count)[index],
                "tracinginsights_track_status": columns.get("status", [None] * count)[index],
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["driver_number"] = pd.to_numeric(result["driver_number"], errors="coerce")
        result["lap_number"] = pd.to_numeric(result["lap_number"], errors="coerce")
        for column in ("tracinginsights_sector1_s", "tracinginsights_sector2_s", "tracinginsights_sector3_s", "tracinginsights_tyre_age", "tracinginsights_stint_number", "tracinginsights_position"):
            result[column] = pd.to_numeric(result[column], errors="coerce")
        result["tracinginsights_track_status"] = result["tracinginsights_track_status"].astype("string")
        result = result.dropna(subset=["driver_number", "lap_number"])
        if result.duplicated(NUMBER_KEY).any():
            raise ValueError("TracingInsights laps contain duplicate event/driver/lap keys")
    return result


def build_lap_state(
    base_laps: pd.DataFrame,
    gaps: pd.DataFrame,
    openf1_laps: pd.DataFrame,
    openf1_pits: pd.DataFrame,
    fastf1_laps: pd.DataFrame,
    jolpica_pits: pd.DataFrame,
    tyre_laps: pd.DataFrame,
    tracinginsights_laps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    base = base_laps.copy()
    base["event_id"] = [event_id(y, r) for y, r in zip(base["season"], base["round"])]
    gaps = gaps.copy()
    gaps["event_id"] = [event_id(y, r) for y, r in zip(gaps["season"], gaps["round"])]
    base["driver_number"] = pd.to_numeric(base["driver_number"], errors="coerce")
    base["lap_number"] = pd.to_numeric(base["lap_number"], errors="coerce")
    if base.duplicated(KEY).any():
        raise ValueError("base lap data contains duplicate keys")
    result = base.merge(
        gaps.drop(columns=["event_id", "position", "gap_semantics", "source_schema_version"], errors="ignore"),
        on=["season", "round", "driver_id", "lap_number"], how="left", validate="one_to_one",
    )
    for supplement, name in ((fastf1_laps, "FastF1"), (openf1_laps, "OpenF1")):
        if supplement.empty:
            continue
        result = result.merge(supplement, on=NUMBER_KEY, how="left", validate="one_to_one")
    if tracinginsights_laps is not None and not tracinginsights_laps.empty:
        result = result.merge(tracinginsights_laps, on=NUMBER_KEY, how="left", validate="one_to_one")
    def coalesce_numeric(*names: str) -> pd.Series:
        combined = pd.Series(float("nan"), index=result.index, dtype="float64")
        for name in names:
            if name in result:
                combined = combined.fillna(pd.to_numeric(result[name], errors="coerce"))
        return combined

    def coalesce_values(*names: str) -> pd.Series:
        combined = pd.Series(pd.NA, index=result.index, dtype="object")
        for name in names:
            if name in result:
                combined = combined.fillna(result[name])
        return combined

    result["sector1_time_s"] = coalesce_numeric("openf1_sector1_s", "fastf1_sector1_s", "tracinginsights_sector1_s")
    result["sector2_time_s"] = coalesce_numeric("openf1_sector2_s", "fastf1_sector2_s", "tracinginsights_sector2_s")
    result["sector3_time_s"] = coalesce_numeric("openf1_sector3_s", "fastf1_sector3_s", "tracinginsights_sector3_s")
    result["sector_source"] = result.apply(
        lambda row: "OpenF1" if pd.notna(row.get("openf1_sector1_s")) or pd.notna(row.get("openf1_sector2_s")) or pd.notna(row.get("openf1_sector3_s")) else (
            "FastF1" if pd.notna(row.get("fastf1_sector1_s")) or pd.notna(row.get("fastf1_sector2_s")) or pd.notna(row.get("fastf1_sector3_s")) else (
                "TracingInsights/FastF1" if pd.notna(row.get("tracinginsights_sector1_s")) or pd.notna(row.get("tracinginsights_sector2_s")) or pd.notna(row.get("tracinginsights_sector3_s")) else "unavailable"
            )
        ), axis=1,
    )
    result = result.merge(tyre_laps[["season", "round", "driver_id", "lap_number", "compound", "tyre_age", "stint_number"]].rename(columns={
        "compound": "openf1_compound", "tyre_age": "openf1_tyre_age", "stint_number": "openf1_stint_number",
    }), on=["season", "round", "driver_id", "lap_number"], how="left", validate="one_to_one")
    result["compound"] = coalesce_values("openf1_compound", "fastf1_compound", "tracinginsights_compound")
    result["tyre_age"] = coalesce_numeric("openf1_tyre_age", "fastf1_tyre_age", "tracinginsights_tyre_age")
    fastf1_stint = pd.to_numeric(result["fastf1_stint_number"], errors="coerce") if "fastf1_stint_number" in result else pd.Series(pd.NA, index=result.index, dtype="Float64")
    result["stint_number"] = pd.Series(pd.NA, index=result.index, dtype="Float64")
    if "openf1_stint_number" in result:
        result["stint_number"] = pd.to_numeric(result["openf1_stint_number"], errors="coerce").astype("Float64")
    result["stint_number"] = result["stint_number"].fillna(fastf1_stint).fillna(coalesce_numeric("tracinginsights_stint_number").astype("Float64"))
    result["tyre_source"] = result.apply(
        lambda row: "OpenF1" if pd.notna(row.get("openf1_compound")) or pd.notna(row.get("openf1_tyre_age")) else (
            "FastF1" if pd.notna(row.get("fastf1_compound")) or pd.notna(row.get("fastf1_tyre_age")) else (
                "TracingInsights/FastF1" if pd.notna(row.get("tracinginsights_compound")) or pd.notna(row.get("tracinginsights_tyre_age")) else "unavailable"
            )
        ), axis=1,
    )
    if "tracinginsights_track_status" in result:
        result["track_status_code"] = result["tracinginsights_track_status"].astype("string")
    if not jolpica_pits.empty:
        result = result.merge(jolpica_pits, on=KEY, how="left", validate="one_to_one")
    else:
        result["pit_stop_count_on_lap"] = 0
        result["jolpica_stop_duration_s"] = pd.NA
    if not openf1_pits.empty:
        result = result.merge(openf1_pits, on=NUMBER_KEY, how="left", validate="one_to_one")
    result["pit_stop_count_on_lap"] = pd.to_numeric(result["pit_stop_count_on_lap"], errors="coerce").fillna(0).astype(int)
    result["pit_stops_to_lap"] = result.groupby(["event_id", "driver_id"], sort=False)["pit_stop_count_on_lap"].cumsum()
    return result.sort_values(KEY, kind="stable").reset_index(drop=True)


def build_dataset(base_dir: Path, gap_dir: Path, detail_root: Path, fastf1_root: Path, pit_root: Path, tyre_dir: Path, output_root: Path, historical_root: Path | None = None) -> Path:
    base_laps_path = base_dir / "laps.parquet"
    gaps_path = gap_dir / "lap_line_gaps.parquet"
    tyre_path = tyre_dir / "tyre_laps.parquet"
    base = pd.read_parquet(base_laps_path)
    gaps = pd.read_parquet(gaps_path)
    tyres = pd.read_parquet(tyre_path)
    openf1_laps, openf1_pits = load_openf1_lap_supplements(detail_root, tyre_dir / "stints.parquet")
    fastf1_laps = load_fastf1_laps(fastf1_root)
    jolpica_pits = load_jolpica_pits(pit_root)
    tracinginsights_laps = load_tracinginsights_laps(historical_root) if historical_root and historical_root.exists() else pd.DataFrame()
    state = build_lap_state(base, gaps, openf1_laps, openf1_pits, fastf1_laps, jolpica_pits, tyres, tracinginsights_laps)
    input_hashes = {
        "base_laps": hashlib.sha256(base_laps_path.read_bytes()).hexdigest(),
        "lap_line_gaps": hashlib.sha256(gaps_path.read_bytes()).hexdigest(),
        "openf1_tyre_laps": hashlib.sha256(tyre_path.read_bytes()).hexdigest(),
        "openf1_stints": hashlib.sha256((tyre_dir / "stints.parquet").read_bytes()).hexdigest(),
        "jolpica_pitstop_manifest": hashlib.sha256((pit_root / "manifest.json").read_bytes()).hexdigest(),
    }
    detail_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(detail_root.glob("*/*.json"))]
    input_hashes["openf1_detail_sessions"] = hashlib.sha256("".join(detail_hashes).encode()).hexdigest()
    fastf1_paths = sorted(fastf1_root.glob("season=*/round=*/*"))
    fastf1_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in fastf1_paths if path.is_file()]
    input_hashes["fastf1_event_files"] = hashlib.sha256("".join(fastf1_hashes).encode()).hexdigest()
    tracing_paths = sorted(historical_root.glob("season=*/round=*/*.json")) if historical_root and historical_root.exists() else []
    input_hashes["tracinginsights_race_files"] = hashlib.sha256("".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in tracing_paths).encode()).hexdigest()
    if historical_root and (historical_root / "manifest.json").is_file():
        source_manifest = json.loads((historical_root / "manifest.json").read_text())
        commits = sorted({race["repository_commit"] for race in source_manifest.get("races", []) if race.get("repository_commit")})
        input_hashes["tracinginsights_repository_commits"] = hashlib.sha256(json.dumps(commits).encode()).hexdigest()
    version_hash = hashlib.sha256(json.dumps(input_hashes, sort_keys=True).encode()).hexdigest()[:16]
    dataset_version = f"{TRANSFORMATION_VERSION}-{version_hash}"
    output_root.mkdir(parents=True, exist_ok=True)
    target = output_root / dataset_version
    if target.exists():
        return target
    with tempfile.TemporaryDirectory(prefix=f".{dataset_version}-", dir=output_root) as temp:
        temporary = Path(temp)
        state_path = temporary / "lap_state.parquet"
        state.to_parquet(state_path, index=False)
        field_coverage = {}
        for field in ("lap_line_gap_to_leader_s", "lap_line_interval_to_ahead_s", "sector1_time_s", "sector2_time_s", "sector3_time_s", "compound", "tyre_age", "pit_stop_count_on_lap", "jolpica_stop_duration_s", "openf1_lane_duration_s"):
            field_coverage[field] = {str(year): int(part[field].notna().sum()) for year, part in state.groupby("season")}
        manifest = {
            "dataset_version": dataset_version,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "transformation_version": TRANSFORMATION_VERSION,
            "base_dataset_version": json.loads((base_dir / "manifest.json").read_text())["dataset_version"],
            "row_count": len(state), "event_count": int(state[["season", "round"]].drop_duplicates().shape[0]),
            "source_hashes": input_hashes, "field_rows_nonnull_by_season": field_coverage,
            "weather_and_race_control": "timestamped source observations remain in per-session JSON/CSV source tables; join as-of a timestamp, never by race label or future state",
            "known_source_limits": [
                "Gap fields describe lap-line state, not an instantaneous in-sector gap.",
                "No high-frequency live interval feed is included for 2019–2022; lap-line crossing differences remain the gap feature for those seasons.",
                "Source-reported null and unmatched lap keys are retained; sector, tyre and track-status values are not imputed.",
            ],
            "files": {"lap_state.parquet": hashlib.sha256(state_path.read_bytes()).hexdigest()},
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temporary.rename(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path("data/versions/race-parquet-v1-17deb502df59f2af"))
    parser.add_argument("--gap-dir", type=Path, default=Path("data/versions/lap-line-gap-v1-1d771fce8ffef193"))
    parser.add_argument("--detail-root", type=Path, default=Path("data/raw/openf1_race_detail"))
    parser.add_argument("--fastf1-root", type=Path, default=Path("data/raw/fastf1_races"))
    parser.add_argument("--pit-root", type=Path, default=Path("data/raw/jolpica_pitstops"))
    parser.add_argument("--tyre-dir", type=Path, default=Path("data/versions/openf1-tyre-v1-e8147be3c2df36bc"))
    parser.add_argument("--output-root", type=Path, default=Path("data/versions"))
    parser.add_argument("--historical-root", type=Path, default=Path("data/raw/tracinginsights_race_tables/tracinginsights-race-tables-v1-15d832bbe1cdd53d"))
    args = parser.parse_args()
    target = build_dataset(args.base_dir, args.gap_dir, args.detail_root, args.fastf1_root, args.pit_root, args.tyre_dir, args.output_root, args.historical_root)
    print(f"dataset={target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
