"""Build reproducible local Parquet tables and cutoff-safe race snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd

TRANSFORM_VERSION = "race-parquet-v1"
FEATURE_SCHEMA_VERSION = "lap-cutoff-v1"
FEATURE_COLUMNS = [
    "event_id", "season", "round", "event_name", "cutoff_lap", "driver_id",
    "observed_laps", "position_at_cutoff", "mean_lap_time_s", "best_lap_time_s",
    "last_lap_time_s", "lap_time_std_s", "target_winner", "dataset_version",
    "feature_schema_version",
]
MODEL_FEATURE_COLUMNS = [
    "observed_laps", "position_at_cutoff", "mean_lap_time_s", "best_lap_time_s",
    "last_lap_time_s", "lap_time_std_s",
]
SNAPSHOT_KEY_COLUMNS = ["event_id", "season", "round", "event_name", "cutoff_lap", "driver_id"]


def event_id(season: int, round_number: int) -> str:
    return f"{int(season)}-{int(round_number):02d}"


def _key(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["event_id"] = [event_id(y, r) for y, r in zip(frame["season"], frame["round"])]
    return frame


def build_cutoff_snapshots(
    results: pd.DataFrame,
    laps: pd.DataFrame,
    cutoffs: Iterable[int],
    dataset_version: str,
) -> pd.DataFrame:
    requested = sorted(set(cutoffs))
    if not requested or any(not isinstance(c, int) or isinstance(c, bool) or c < 1 for c in requested):
        raise ValueError("cutoffs must contain positive integer lap numbers")
    if results.empty or laps.empty:
        raise ValueError("results and laps are required to build snapshots")
    result_rows = _key(results)
    lap_rows = _key(laps)
    key = ["event_id", "driver_id"]
    if result_rows.duplicated(key).any():
        raise ValueError("results contain duplicate event/driver keys")
    if lap_rows.duplicated(key + ["lap_number"]).any():
        raise ValueError("laps contain duplicate event/driver/lap keys")
    if (pd.to_numeric(lap_rows["lap_number"], errors="coerce") < 1).any():
        raise ValueError("lap numbers must be positive")
    lap_rows["lap_number"] = pd.to_numeric(lap_rows["lap_number"], errors="raise").astype(int)
    lap_rows["lap_time"] = pd.to_numeric(lap_rows["lap_time"], errors="coerce")
    lap_rows["position"] = pd.to_numeric(lap_rows["position"], errors="coerce")
    winner = result_rows.set_index(key)["position"].map(
        lambda value: bool(pd.notna(value) and float(value) == 1.0)
    )
    metadata = result_rows.drop_duplicates("event_id").set_index("event_id")
    rows: list[dict] = []
    for event, event_laps in lap_rows.groupby("event_id", sort=True):
        event_meta = metadata.loc[event]
        for cutoff in requested:
            visible = event_laps.loc[event_laps["lap_number"] <= cutoff]
            if visible.empty:
                continue
            for driver, driver_laps in visible.groupby("driver_id", sort=True):
                driver_key = (event, driver)
                if driver_key not in winner.index:
                    raise ValueError(f"lap records have no matching result for {event} {driver}")
                timed = driver_laps["lap_time"].dropna()
                latest = driver_laps.sort_values("lap_number").iloc[-1]
                rows.append({
                    "event_id": event,
                    "season": int(event_meta["season"]),
                    "round": int(event_meta["round"]),
                    "event_name": event_meta["event_name"],
                    "cutoff_lap": cutoff,
                    "driver_id": driver,
                    "observed_laps": int(driver_laps["lap_number"].nunique()),
                    "position_at_cutoff": latest["position"],
                    "mean_lap_time_s": float(timed.mean()) if len(timed) else None,
                    "best_lap_time_s": float(timed.min()) if len(timed) else None,
                    "last_lap_time_s": latest["lap_time"] if pd.notna(latest["lap_time"]) else None,
                    "lap_time_std_s": float(timed.std(ddof=0)) if len(timed) else None,
                    # Final position is a label only. No result columns enter FEATURE_COLUMNS.
                    "target_winner": bool(winner.loc[driver_key]),
                    "dataset_version": dataset_version,
                    "feature_schema_version": FEATURE_SCHEMA_VERSION,
                })
    snapshots = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    if not snapshots.empty and snapshots.duplicated(["event_id", "cutoff_lap", "driver_id"]).any():
        raise ValueError("snapshots contain duplicate event/cutoff/driver keys")
    return snapshots


def load_event_partitions(raw_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    result_frames, lap_frames, source_records = [], [], []
    for metadata_path in sorted(raw_root.glob("season=*/round*/event.json")):
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") != "complete":
            continue
        event_dir = metadata_path.parent
        results_path, laps_path = event_dir / "results.csv", event_dir / "laps.csv"
        if not results_path.is_file() or not laps_path.is_file():
            raise ValueError(f"complete event partition is missing results or laps: {event_dir}")
        results = pd.read_csv(results_path)
        laps = pd.read_csv(laps_path)
        result_frames.append(results)
        lap_frames.append(laps)
        source_records.append({
            "event_id": event_id(metadata["season"], metadata["round"]),
            "event_date": metadata.get("event_date"),
            "source": metadata.get("source"),
            "source_schema_version": metadata.get("source_schema_version", metadata.get("schema_version")),
            "source_revision": metadata.get("dump_sha256"),
            "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "results_sha256": hashlib.sha256(results_path.read_bytes()).hexdigest(),
            "laps_sha256": hashlib.sha256(laps_path.read_bytes()).hexdigest(),
            "result_rows": len(results),
            "lap_rows": len(laps),
        })
    if not result_frames:
        raise ValueError(f"no complete event partitions found under {raw_root}")
    results = pd.concat(result_frames, ignore_index=True).sort_values(
        ["season", "round", "driver_id"], kind="stable"
    ).reset_index(drop=True)
    laps = pd.concat(lap_frames, ignore_index=True).sort_values(
        ["season", "round", "driver_id", "lap_number"], kind="stable"
    ).reset_index(drop=True)
    return results, laps, source_records


def build_dataset(raw_root: Path, versions_root: Path, cutoffs: Iterable[int]) -> Path:
    cutoffs = sorted(set(cutoffs))
    results, laps, source_records = load_event_partitions(raw_root)
    source_records.sort(key=lambda row: row["event_id"])
    identity = {
        "transformation_version": TRANSFORM_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "cutoffs": cutoffs,
        "sources": source_records,
    }
    version = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    name = f"{TRANSFORM_VERSION}-{version}"
    target = versions_root / name
    if target.exists():
        manifest = json.loads((target / "manifest.json").read_text())
        if manifest.get("dataset_version") != name:
            raise ValueError(f"existing version directory has mismatched manifest: {target}")
        return target

    snapshots = build_cutoff_snapshots(results, laps, cutoffs, name)
    versions_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=versions_root))
    try:
        results.to_parquet(temp_dir / "results.parquet", index=False)
        laps.to_parquet(temp_dir / "laps.parquet", index=False)
        snapshots.to_parquet(temp_dir / "snapshots.parquet", index=False)
        manifest = {
            "dataset_version": name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "transformation_version": TRANSFORM_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "covered_events": [row["event_id"] for row in source_records],
            "source_records": source_records,
            "event_count": len(source_records),
            "result_rows": len(results),
            "lap_rows": len(laps),
            "snapshot_rows": len(snapshots),
            "cutoffs": cutoffs,
            "feature_columns": MODEL_FEATURE_COLUMNS,
            "snapshot_key_columns": SNAPSHOT_KEY_COLUMNS,
            "label_columns": ["target_winner"],
            "files": {},
        }
        for filename in ("results.parquet", "laps.parquet", "snapshots.parquet"):
            manifest["files"][filename] = hashlib.sha256((temp_dir / filename).read_bytes()).hexdigest()
        (temp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temp_dir.rename(target)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return target


def create_duckdb(version_dir: Path, database_path: Path) -> None:
    version_dir = version_dir.resolve()
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(database_path))
    try:
        for table in ("results", "laps", "snapshots"):
            parquet = (version_dir / f"{table}.parquet").as_posix().replace("'", "''")
            connection.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet('{parquet}')")
        connection.execute("CREATE OR REPLACE TABLE dataset_metadata AS SELECT ? AS dataset_version", [version_dir.name])
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/race_sessions"))
    parser.add_argument("--versions-root", type=Path, default=Path("data/versions"))
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[5, 10, 15, 20, 25])
    parser.add_argument("--query", help="Optional DuckDB SQL query against results, laps, snapshots views")
    args = parser.parse_args()
    version_dir = build_dataset(args.raw_root, args.versions_root, args.cutoffs)
    database_path = version_dir / "analytics.duckdb"
    create_duckdb(version_dir, database_path)
    print(f"dataset_version={version_dir.name}")
    print(f"parquet_dir={version_dir}")
    print(f"duckdb={database_path}")
    if args.query:
        connection = duckdb.connect(str(database_path), read_only=True)
        try:
            print(connection.execute(args.query).df().to_string(index=False))
        finally:
            connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
