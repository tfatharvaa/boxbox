"""Join local OpenF1 stint records to versioned lap timing and estimate stint slopes."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # Supports both module imports and direct script execution.
    from .normalization import normalize_compound
except ImportError:  # pragma: no cover - CLI import path
    from normalization import normalize_compound

TRANSFORM_VERSION = "openf1-tyre-v3"
STINT_COLUMNS = [
    "event_id", "season", "round", "event_name", "event_date", "openf1_session_date", "session_key",
    "meeting_key", "driver_id", "driver_number", "stint_number", "lap_start",
    "lap_end", "compound", "tyre_age_at_start", "source",
]
TYRE_LAP_COLUMNS = [
    "event_id", "season", "round", "event_name", "driver_id", "driver_number",
    "lap_number", "lap_time", "position", "compound", "stint_number", "tyre_age",
    "lap_start", "lap_end", "tyre_age_at_start", "source",
]
SLOPE_COLUMNS = [
    "event_id", "season", "round", "event_name", "driver_id", "driver_number",
    "stint_number", "compound", "tyre_age_at_start", "lap_start", "lap_end",
    "slope_seconds_per_tyre_lap", "sample_laps", "source",
]


def normalize_stints(
    source_dir: Path,
    lap_frame: pd.DataFrame,
    result_frame: pd.DataFrame,
    source_manifest: dict[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, int]]:
    event_meta: dict[int, list[tuple[date, str]]] = {}
    for source in source_manifest["source_records"]:
        eid = source["event_id"]
        if source.get("event_date"):
            event_meta.setdefault(int(eid[:4]), []).append((date.fromisoformat(source["event_date"]), eid))
    names = result_frame.drop_duplicates("event_id").set_index("event_id")["event_name"].to_dict()
    driver_lookup = lap_frame[["event_id", "driver_number", "driver_id"]].dropna().drop_duplicates()
    if driver_lookup.duplicated(["event_id", "driver_number"]).any():
        raise ValueError("lap data map a car number to multiple drivers within an event")
    lookup = {
        (str(row.event_id), int(float(row.driver_number))): row.driver_id
        for row in driver_lookup.itertuples(index=False)
    }

    rows, source_files = [], []
    raw_count = unmatched_count = invalid_count = 0
    for path in sorted(source_dir.glob("openf1-stints-*.json")):
        payload = json.loads(path.read_text())
        if payload.get("source") != "OpenF1 public API /v1/stints":
            raise ValueError(f"unrecognized stint source in {path}")
        source_files.append({"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        for session_bundle in payload.get("sessions", []):
            session = session_bundle.get("session") or {}
            year = int(session.get("year", payload.get("year")))
            event_date = str(session.get("date_start", ""))[:10]
            session_date = date.fromisoformat(event_date)
            candidates = [
                (abs((session_date - race_date).days), event)
                for race_date, event in event_meta.get(year, [])
                if abs((session_date - race_date).days) <= 1
            ]
            candidates.sort()
            if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
                raise ValueError(f"OpenF1 session {session.get('session_key')} on {event_date} has no B-002 event match")
            event = candidates[0][1]
            b002_event_date = next(race_date for race_date, eid in event_meta[year] if eid == event).isoformat()
            round_number = int(event.split("-")[1])
            event_name = names[event]
            for stint in session_bundle.get("stints", []):
                raw_count += 1
                driver_number = int(stint["driver_number"])
                driver = lookup.get((event, driver_number))
                if driver is None:
                    unmatched_count += 1
                    continue
                lap_start, lap_end = int(stint["lap_start"]), int(stint["lap_end"])
                age_at_start = pd.to_numeric(stint.get("tyre_age_at_start"), errors="coerce")
                if lap_start < 1 or lap_end < lap_start or pd.isna(age_at_start):
                    invalid_count += 1
                    continue
                rows.append({
                    "event_id": event, "season": year, "round": round_number,
                    "event_name": event_name, "event_date": b002_event_date,
                    "openf1_session_date": event_date,
                    "session_key": int(session["session_key"]),
                    "meeting_key": int(session["meeting_key"]), "driver_id": driver,
                    "driver_number": driver_number, "stint_number": int(stint["stint_number"]),
                    "lap_start": lap_start, "lap_end": lap_end, "compound": normalize_compound(stint.get("compound")),
                    "tyre_age_at_start": float(age_at_start), "source": "OpenF1 public API /v1/stints",
                })
    stints = pd.DataFrame(rows, columns=STINT_COLUMNS)
    if stints.empty:
        raise ValueError(f"no usable OpenF1 stint records found under {source_dir}")
    if stints.duplicated(["event_id", "driver_id", "stint_number"]).any():
        raise ValueError("OpenF1 has duplicate event/driver/stint records")
    coverage = {
        "raw_stint_rows": raw_count,
        "matched_stint_rows": len(stints),
        "unmatched_driver_stints": unmatched_count,
        "invalid_stints": invalid_count,
    }
    return stints.sort_values(["season", "round", "driver_id", "stint_number"]).reset_index(drop=True), source_files, coverage


def expand_tyre_laps(stints: pd.DataFrame, laps: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    columns = ["event_id", "driver_id", "driver_number", "lap_number", "lap_time", "position"]
    joined = laps[columns].merge(
        stints[[
            "event_id", "driver_id", "driver_number", "stint_number", "lap_start", "lap_end",
            "compound", "tyre_age_at_start", "source",
        ]],
        on=["event_id", "driver_id", "driver_number"], how="inner", validate="many_to_many",
    )
    joined = joined.loc[joined["lap_number"].between(joined["lap_start"], joined["lap_end"])].copy()
    duplicate_key = ["event_id", "driver_id", "lap_number"]
    overlap_mask = joined.duplicated(duplicate_key, keep=False)
    overlap_keys = joined.loc[overlap_mask, duplicate_key].drop_duplicates()
    if not overlap_keys.empty:
        joined = joined.merge(overlap_keys.assign(_overlap=True), on=duplicate_key, how="left")
        joined = joined.loc[joined["_overlap"].isna()].drop(columns="_overlap")
    joined["tyre_age"] = joined["tyre_age_at_start"] + joined["lap_number"] - joined["lap_start"] + 1
    joined["season"] = joined["event_id"].str[:4].astype(int)
    joined["round"] = joined["event_id"].str[5:].astype(int)
    event_names = laps.drop_duplicates("event_id").set_index("event_id")["event_name"].to_dict()
    joined["event_name"] = joined["event_id"].map(event_names)
    tyre_laps = joined[TYRE_LAP_COLUMNS].sort_values(
        ["season", "round", "driver_id", "lap_number"], kind="stable"
    ).reset_index(drop=True)
    overlap_coverage = {
        "overlap_event_driver_laps": len(overlap_keys),
        "overlap_source_lap_rows_dropped": int(overlap_mask.sum()),
    }
    expanded_stints = set(zip(
        tyre_laps["event_id"], tyre_laps["driver_id"], tyre_laps["stint_number"],
    ))
    unexpanded = [row for row in stints.to_dict("records")
                  if (row["event_id"], row["driver_id"], row["stint_number"]) not in expanded_stints]
    overlap_coverage["stints_without_expanded_laps"] = len(unexpanded)
    overlap_coverage["unexpanded_stint_keys"] = [
        {
            "event_id": row["event_id"],
            "driver_id": row["driver_id"],
            "stint_number": int(row["stint_number"]),
            "lap_start": int(row["lap_start"]),
            "lap_end": int(row["lap_end"]),
        }
        for row in unexpanded
    ]
    return tyre_laps, overlap_coverage


def estimate_stint_slopes(tyre_laps: pd.DataFrame, minimum_laps: int = 5) -> pd.DataFrame:
    rows = []
    key = ["event_id", "season", "round", "event_name", "driver_id", "driver_number", "stint_number"]
    for values, group in tyre_laps.groupby(key, sort=True):
        group = group.sort_values("tyre_age").copy()
        # Exclude the boundary laps, which are most likely to contain out-lap/in-lap effects.
        interior = group.loc[~group["lap_number"].isin([group["lap_number"].min(), group["lap_number"].max()])]
        interior = interior.loc[interior["lap_time"].notna() & interior["tyre_age"].notna()]
        if len(interior) < minimum_laps or interior["tyre_age"].nunique() < 2:
            continue
        x = interior["tyre_age"].to_numpy(dtype=float)
        y = interior["lap_time"].to_numpy(dtype=float)
        slope = float(np.polyfit(x, y, deg=1)[0])
        first = group.iloc[0]
        rows.append({
            "event_id": values[0], "season": int(values[1]), "round": int(values[2]),
            "event_name": values[3], "driver_id": values[4], "driver_number": values[5],
            "stint_number": int(values[6]), "compound": first["compound"],
            "tyre_age_at_start": float(first["tyre_age_at_start"]),
            "lap_start": int(group["lap_number"].min()), "lap_end": int(group["lap_number"].max()),
            "slope_seconds_per_tyre_lap": slope, "sample_laps": len(interior),
            "source": "OpenF1 stints joined to Jolpica lap times",
        })
    return pd.DataFrame(rows, columns=SLOPE_COLUMNS)


def build_tyre_dataset(analytical_dir: Path, source_dir: Path, versions_dir: Path) -> Path:
    base_manifest_path = analytical_dir / "manifest.json"
    source_manifest = json.loads(base_manifest_path.read_text())
    laps = pd.read_parquet(analytical_dir / "laps.parquet")
    results = pd.read_parquet(analytical_dir / "results.parquet")
    laps["event_id"] = [f"{int(y)}-{int(r):02d}" for y, r in zip(laps["season"], laps["round"])]
    results["event_id"] = [f"{int(y)}-{int(r):02d}" for y, r in zip(results["season"], results["round"])]
    stints, source_files, source_coverage = normalize_stints(source_dir, laps, results, source_manifest)
    tyre_laps, overlap_coverage = expand_tyre_laps(stints, laps)
    slopes = estimate_stint_slopes(tyre_laps)
    base_manifest_hash = hashlib.sha256(base_manifest_path.read_bytes()).hexdigest()
    identity = {"base_dataset": source_manifest["dataset_version"], "base_manifest_sha256": base_manifest_hash,
                "transformation_version": TRANSFORM_VERSION, "source_files": source_files}
    version_id = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    name = f"{TRANSFORM_VERSION}-{version_id}"
    target = versions_dir / name
    if target.exists():
        return target
    versions_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=versions_dir))
    try:
        stints.to_parquet(tmp / "stints.parquet", index=False)
        tyre_laps.to_parquet(tmp / "tyre_laps.parquet", index=False)
        slopes.to_parquet(tmp / "stint_slopes.parquet", index=False)
        manifest = {
            "dataset_version": name,
            "base_dataset_version": source_manifest["dataset_version"],
            "source": "OpenF1 public API /v1/stints joined to Jolpica delayed lap timing",
            "source_docs": "https://openf1.org/docs/#stints",
            "transformation_version": TRANSFORM_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_files": source_files,
            "source_coverage": source_coverage,
            "overlap_coverage": overlap_coverage,
            "event_count": int(stints["event_id"].nunique()),
            "stint_rows": len(stints), "tyre_lap_rows": len(tyre_laps), "slope_rows": len(slopes),
            "compound_coverage": int(stints["compound"].notna().sum()),
            "tyre_age_start_coverage": int(stints["tyre_age_at_start"].notna().sum()),
            "slope_definition": "OLS lap-time seconds versus tyre age within a stint after excluding first and last laps; descriptive, not causal.",
        }
        manifest["files"] = {
            file: hashlib.sha256((tmp / file).read_bytes()).hexdigest()
            for file in ("stints.parquet", "tyre_laps.parquet", "stint_slopes.parquet")
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        tmp.rename(target)
    except Exception:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analytical-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=Path("data/raw/openf1_stints"))
    parser.add_argument("--versions-dir", type=Path, default=Path("data/versions"))
    args = parser.parse_args()
    version_dir = build_tyre_dataset(args.analytical_dir, args.source_dir, args.versions_dir)
    manifest = json.loads((version_dir / "manifest.json").read_text())
    print(f"dataset_version={version_dir.name}")
    print(json.dumps({k: manifest[k] for k in ("event_count", "stint_rows", "tyre_lap_rows", "slope_rows", "compound_coverage", "tyre_age_start_coverage")}, sort_keys=True))
    print(f"parquet_dir={version_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
