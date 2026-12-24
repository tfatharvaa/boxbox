"""Fetch completed race-lap tables from F1Archive into ignored local data."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_URL = "https://f1archive.org/api/v1"
USER_AGENT = "boxbox-race-lap-coverage-audit/1.0"


def fetch_json(url: str, timeout: float = 45.0) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def download_laps(output_root: Path, years: tuple[int, ...], timeout: float = 45.0, delay_seconds: float = 0.5) -> Path:
    sessions: list[dict[str, Any]] = []
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".f1archive-laps-", dir=output_root.parent if output_root.parent.exists() else None) as temp:
        staging = Path(temp)
        for year in years:
            events = fetch_json(f"{BASE_URL}/seasons/{year}/events", timeout)
            races = [
                (event, session)
                for event in events
                for session in event.get("sessions", [])
                if session.get("kind") == "race" and session.get("status") == "archived"
            ]
            for event, session in races:
                round_number = int(event["round"])
                url = f"{BASE_URL}/sessions/{year}/{event['slug']}/race/laps"
                if delay_seconds:
                    time.sleep(delay_seconds)
                payload = fetch_json(url, timeout)
                if isinstance(payload, dict) and payload.get("error"):
                    raise ValueError(f"F1Archive laps unavailable for {year}/{event['slug']}: {payload['error']}")
                if not isinstance(payload, list):
                    raise ValueError(f"Unexpected F1Archive lap response for {year}/{event['slug']}")
                relative = Path(f"season={year}") / f"round={round_number:02d}" / "laps.json"
                path = staging / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                path.write_bytes(encoded)
                row = {
                    "season": year,
                    "round": round_number,
                    "event_id": f"{year}-{round_number:02d}",
                    "event_name": event["name"],
                    "event_slug": event["slug"],
                    "session_key": session.get("key"),
                    "file": str(relative),
                    "url": url,
                    "row_count": len(payload),
                    "driver_count": len({str(item.get("driver")) for item in payload if item.get("driver") is not None}),
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                    "bytes": len(encoded),
                }
                sessions.append(row)
                print(f"{row['event_id']} {event['name']}: laps={row['row_count']} bytes={row['bytes']}", flush=True)
                if delay_seconds:
                    time.sleep(delay_seconds)
        if not sessions:
            raise ValueError("No archived race lap sessions found")
        material = json.dumps(sessions, sort_keys=True, separators=(",", ":")).encode()
        version = hashlib.sha256(material).hexdigest()[:16]
        target = output_root / f"f1archive-laps-v1-{version}"
        if target.exists():
            return target
        manifest = {
            "dataset_version": target.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "F1Archive API, sourced by its publisher from the F1 live timing archive",
            "source_url": "https://f1archive.org/about",
            "source_rights_note": "F1Archive states that public availability does not grant redistribution rights. Keep raw data local unless separately authorized.",
            "time_semantics": "Lap and sector durations are whole nanoseconds in fields ending _ns. Track status, deleted state and tyre fields are retained as supplied.",
            "session_count": len(sessions),
            "row_count": sum(row["row_count"] for row in sessions),
            "sessions": sessions,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        output_root.mkdir(parents=True, exist_ok=True)
        staging.rename(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/f1archive_laps"))
    parser.add_argument("--years", nargs="+", type=int, default=list(range(2019, 2027)))
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--delay-seconds", type=float, default=0.5)
    args = parser.parse_args()
    if args.delay_seconds < 0 or args.timeout <= 0:
        parser.error("timeout must be positive and delay cannot be negative")
    target = download_laps(args.output_root, tuple(args.years), args.timeout, args.delay_seconds)
    print(f"dataset={target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
