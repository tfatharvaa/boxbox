"""Create a per-race coverage inventory for local OpenF1 detail snapshots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.ingest_openf1_race_detail import ENDPOINTS

FIELDS = {
    "intervals": ("date", "driver_number", "interval", "gap_to_leader"),
    "laps": ("lap_number", "date_start", "lap_duration", "duration_sector_1", "duration_sector_2", "duration_sector_3"),
    "pit": ("date", "driver_number", "lap_number", "lane_duration", "stop_duration"),
    "weather": ("date", "air_temperature", "track_temperature", "humidity", "rainfall", "wind_speed"),
    "race_control": ("date", "category", "flag", "message", "scope"),
    "position": ("date", "driver_number", "position"),
}


def summarize_document(document: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    session = document["session"]
    session_key = int(session["session_key"])
    endpoint_rows: list[dict[str, Any]] = []
    totals: dict[str, Any] = {
        "year": int(session["year"]), "session_key": session_key,
        "meeting_key": session.get("meeting_key"), "country": session.get("country"),
    }
    for endpoint in ENDPOINTS:
        source = document.get("endpoints", {}).get(endpoint)
        records = source.get("records", []) if source else []
        status = source.get("status", "not_ingested") if source else "not_ingested"
        drivers = {row.get("driver_number") for row in records if row.get("driver_number") is not None}
        row: dict[str, Any] = {
            "year": int(session["year"]), "session_key": session_key,
            "endpoint": endpoint, "status": status, "http_status": source.get("http_status") if source else None,
            "records": len(records), "drivers": len(drivers),
        }
        for field in FIELDS[endpoint]:
            row[f"nonnull_{field}"] = sum(record.get(field) is not None for record in records)
        endpoint_rows.append(row)
        totals[f"{endpoint}_status"] = status
        totals[f"{endpoint}_records"] = len(records)
        totals[f"{endpoint}_drivers"] = len(drivers)
    return endpoint_rows, totals


def build_report(raw_root: Path, output_dir: Path) -> tuple[Path, Path]:
    paths = sorted(raw_root.glob("*/*.json"))
    if not paths:
        raise ValueError(f"no race detail documents found under {raw_root}")
    endpoint_rows: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    for path in paths:
        document = json.loads(path.read_text())
        rows, total = summarize_document(document)
        total["source_path"] = str(path.relative_to(raw_root))
        total["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        endpoint_rows.extend(rows)
        sessions.append(total)
    summary = {
        "dataset_version": "openf1-race-detail-coverage-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "OpenF1 public API",
        "session_count": len(sessions),
        "session_coverage": {
            endpoint: {
                "ingested_sessions": sum(row[f"{endpoint}_status"] != "not_ingested" for row in sessions),
                "sessions_with_records": sum(row[f"{endpoint}_records"] > 0 for row in sessions),
                "sessions_no_results": sum(row[f"{endpoint}_status"] == "no_results" for row in sessions),
                "sessions_empty": sum(row[f"{endpoint}_status"] == "empty" for row in sessions),
                "total_records": sum(row[f"{endpoint}_records"] for row in sessions),
                "records_by_year": {
                    str(year): sum(row[f"{endpoint}_records"] for row in sessions if row["year"] == year)
                    for year in sorted({row["year"] for row in sessions})
                },
            } for endpoint in ENDPOINTS
        },
        "session_files": [
            {
                "year": row["year"], "session_key": row["session_key"],
                "meeting_key": row["meeting_key"], "country": row["country"],
                "source_path": row["source_path"], "sha256": row["source_sha256"],
            }
            for row in sessions
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "coverage_manifest.json"
    csv_path = output_dir / "endpoint_coverage.csv"
    csv_fields = sorted({key for row in endpoint_rows for key in row})
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(endpoint_rows)
    summary["files"] = {
        csv_path.name: hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return manifest_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/openf1_race_detail"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/versions/openf1-race-detail-coverage-v1"))
    args = parser.parse_args()
    manifest_path, csv_path = build_report(args.raw_root, args.output_dir)
    print(f"manifest={manifest_path} coverage={csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
