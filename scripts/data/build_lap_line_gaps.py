"""Derive lap-line leader and ahead-car timing gaps without future crossings."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

TRANSFORMATION_VERSION = "lap-line-gap-v1"
KEY_COLUMNS = ["season", "round", "driver_id", "lap_number"]
OUTPUT_COLUMNS = KEY_COLUMNS + [
    "position", "lap_line_elapsed_s", "lap_line_gap_to_leader_s",
    "leader_laps_ahead_at_line", "lap_line_interval_to_ahead_s",
    "gap_semantics", "source_schema_version",
]


def derive_lap_line_gaps(laps: pd.DataFrame) -> pd.DataFrame:
    required = {"season", "round", "driver_id", "lap_number", "position", "lap_time"}
    missing = required - set(laps.columns)
    if missing:
        raise ValueError(f"lap data missing required fields: {sorted(missing)}")
    rows = laps.copy()
    if rows.duplicated(KEY_COLUMNS).any():
        raise ValueError("lap input has duplicate event/driver/lap keys")
    rows["lap_number"] = pd.to_numeric(rows["lap_number"], errors="coerce")
    rows["position"] = pd.to_numeric(rows["position"], errors="coerce")
    rows["lap_time"] = pd.to_numeric(rows["lap_time"], errors="coerce")
    results: list[dict] = []
    for (season, round_number), event in rows.groupby(["season", "round"], sort=True):
        points: list[dict] = []
        by_driver: dict[str, list[float]] = {}
        for driver_id, driver_laps in event.groupby("driver_id", sort=False):
            driver_laps = driver_laps.sort_values("lap_number", kind="stable").copy()
            elapsed_s = 0.0
            expected_lap = 1
            clock_valid = True
            crossings: list[float] = []
            for lap, lap_time, position in zip(
                driver_laps["lap_number"], driver_laps["lap_time"], driver_laps["position"],
                strict=True,
            ):
                lap_number = int(lap)
                if lap_number != expected_lap or pd.isna(lap_time):
                    clock_valid = False
                if clock_valid:
                    elapsed_s += float(lap_time)
                    crossings.append(elapsed_s)
                point = {
                    "driver_id": str(driver_id), "lap_number": lap_number,
                    "position": position, "elapsed_s": elapsed_s if clock_valid else None,
                }
                points.append(point)
                expected_lap = lap_number + 1
            by_driver[str(driver_id)] = crossings
        leader_points = sorted(
            (point for point in points if pd.notna(point["position"]) and float(point["position"]) == 1 and point["elapsed_s"] is not None),
            key=lambda point: point["elapsed_s"],
        )
        leader_times = [point["elapsed_s"] for point in leader_points]
        positions_by_lap = {
            (point["lap_number"], float(point["position"])): point
            for point in points if pd.notna(point["position"])
        }
        for point in points:
            elapsed_s = point["elapsed_s"]
            gap = None
            leader_laps_ahead = None
            interval = None
            if elapsed_s is not None and leader_times:
                index = bisect.bisect_right(leader_times, elapsed_s) - 1
                if index >= 0:
                    leader = leader_points[index]
                    gap = elapsed_s - leader["elapsed_s"]
                    leader_laps_ahead = leader["lap_number"] - point["lap_number"]
            if elapsed_s is not None and pd.notna(point["position"]) and float(point["position"]) > 1:
                ahead_position = float(point["position"]) - 1
                same_lap_ahead = positions_by_lap.get((point["lap_number"], ahead_position))
                if same_lap_ahead is not None:
                    ahead_times = by_driver[same_lap_ahead["driver_id"]]
                    ahead_index = bisect.bisect_right(ahead_times, elapsed_s) - 1
                    if ahead_index >= 0:
                        interval = elapsed_s - ahead_times[ahead_index]
            results.append({
                "season": int(season), "round": int(round_number),
                "driver_id": point["driver_id"], "lap_number": point["lap_number"],
                "position": point["position"], "lap_line_elapsed_s": elapsed_s,
                "lap_line_gap_to_leader_s": gap,
                "leader_laps_ahead_at_line": leader_laps_ahead,
                "lap_line_interval_to_ahead_s": interval,
                "gap_semantics": "time since most recent leader crossing at this driver's lap-line crossing; lap deficit separate",
                "source_schema_version": "jolpica-lap-time-v1",
            })
    result = pd.DataFrame(results, columns=OUTPUT_COLUMNS)
    if result.duplicated(KEY_COLUMNS).any():
        raise ValueError("derived lap-line gaps have duplicate event/driver/lap keys")
    return result.sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)


def _file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def build_dataset(laps_path: Path, output_dir: Path) -> Path:
    source_hash = _file_hash(laps_path)
    version_hash = hashlib.sha256(f"{source_hash}:{TRANSFORMATION_VERSION}".encode()).hexdigest()[:16]
    dataset_version = f"{TRANSFORMATION_VERSION}-{version_hash}"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / dataset_version
    if target.exists():
        manifest = json.loads((target / "manifest.json").read_text())
        if (
            manifest.get("dataset_version") != dataset_version
            or manifest.get("transformation_version") != TRANSFORMATION_VERSION
            or manifest.get("source_sha256") != source_hash
            or manifest.get("files", {}).get("lap_line_gaps.parquet")
            != _file_hash(target / "lap_line_gaps.parquet")
        ):
            raise ValueError(f"Cached lap-line dataset failed integrity check: {target}")
        return target
    laps = pd.read_parquet(laps_path)
    gaps = derive_lap_line_gaps(laps)
    if _file_hash(laps_path) != source_hash:
        raise ValueError("Lap source changed during transformation")
    with tempfile.TemporaryDirectory(prefix=f".{dataset_version}-", dir=output_dir) as temporary:
        temporary_dir = Path(temporary)
        data_path = temporary_dir / "lap_line_gaps.parquet"
        gaps.to_parquet(data_path, index=False)
        manifest = {
            "dataset_version": dataset_version,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "transformation_version": TRANSFORMATION_VERSION,
            "source_dataset": str(laps_path),
            "source_sha256": source_hash,
            "row_count": len(gaps),
            "event_count": int(gaps[["season", "round"]].drop_duplicates().shape[0]),
            "gap_semantics": {
                "lap_line_gap_to_leader_s": "elapsed time after the most recent leader line crossing at each driver's line crossing",
                "leader_laps_ahead_at_line": "leader crossing lap number minus driver's lap number; independent of seconds field",
                "lap_line_interval_to_ahead_s": "elapsed time after the immediately-ahead classified car's most recent line crossing",
                "availability": "null if lap 1 is absent, any prior lap time is missing, or a timing/position match is unavailable",
                "limitations": "lap-line timing state only; does not claim an instantaneous in-sector gap",
            },
            "files": {"lap_line_gaps.parquet": _file_hash(data_path)},
        }
        (temporary_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temporary_dir.rename(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laps-path", type=Path, default=Path("data/versions/race-parquet-v1-17deb502df59f2af/laps.parquet"))
    parser.add_argument("--output-root", type=Path, default=Path("data/versions"))
    args = parser.parse_args()
    target = build_dataset(args.laps_path, args.output_root)
    print(f"dataset={target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
