"""Fetch race timing intervals from F1Archive for 2019–2022 into local ignored data."""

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
USER_AGENT = "boxbox-historical-interval-audit/1.0"


def fetch_json(url: str, timeout: float = 45.0) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def download_intervals(output_root: Path, years: tuple[int, ...], timeout: float = 45.0, delay_seconds: float = 0.5) -> Path:
    sessions: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=".f1archive-intervals-", dir=output_root.parent if output_root.parent.exists() else None) as temp:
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
                url = f"{BASE_URL}/sessions/{year}/{event['slug']}/race/intervals"
                session_url = f"{BASE_URL}/sessions/{year}/{event['slug']}/race"
                detail = fetch_json(session_url, timeout)
                if not detail.get("stream_start_utc"):
                    raise ValueError(f"F1Archive session start missing for {year}/{event['slug']}")
                if delay_seconds:
                    time.sleep(delay_seconds)
                payload = fetch_json(url, timeout)
                if payload.get("error"):
                    raise ValueError(f"F1Archive intervals unavailable for {year}/{event['slug']}: {payload['error']}")
                relative = Path(f"season={year}") / f"round={int(event['round']):02d}" / "intervals.json"
                path = staging / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                path.write_bytes(encoded)
                row_count = sum(len(driver.get("ts_ns", [])) for driver in payload.get("drivers", {}).values())
                sessions.append({
                    "season": year,
                    "round": int(event["round"]),
                    "event_id": f"{year}-{int(event['round']):02d}",
                    "event_name": event["name"],
                    "event_slug": event["slug"],
                    "session_key": payload.get("session"),
                    "start_utc": detail.get("start_utc"),
                    "stream_start_utc": detail["stream_start_utc"],
                    "row_count": row_count,
                    "driver_count": len(payload.get("drivers", {})),
                    "file": str(relative),
                    "url": url,
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                    "bytes": len(encoded),
                })
                if delay_seconds:
                    time.sleep(delay_seconds)
        if not sessions:
            raise ValueError("No archived race interval sessions found")
        material = json.dumps(sessions, sort_keys=True, separators=(",", ":")).encode()
        version = hashlib.sha256(material).hexdigest()[:16]
        target = output_root / f"f1archive-intervals-v1-{version}"
        if target.exists():
            return target
        manifest = {
            "dataset_version": target.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "F1Archive API, sourced by its publisher from the F1 live timing archive",
            "source_url": "https://f1archive.org/about",
            "source_rights_note": "F1Archive states that public availability does not grant redistribution rights. Keep raw data local unless separately authorized.",
            "time_semantics": "ts_ns is session stream elapsed time in nanoseconds, not wall-clock UTC. Gap strings are preserved and normalized into seconds or lap deficits without converting lapped markers to seconds.",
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
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/f1archive_intervals"))
    parser.add_argument("--years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--delay-seconds", type=float, default=0.5)
    args = parser.parse_args()
    target = download_intervals(args.output_root, tuple(args.years), args.timeout, args.delay_seconds)
    print(f"dataset={target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
