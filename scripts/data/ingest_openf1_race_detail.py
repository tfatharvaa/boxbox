"""Ingest historical OpenF1 race state, gaps, sectors, pits, weather and control."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

OPENF1_BASE = "https://api.openf1.org/v1"
ENDPOINTS = ("intervals", "laps", "pit", "weather", "race_control", "position")
SOURCE = "OpenF1 public API"


def fetch_endpoint(
    endpoint: str,
    session_key: int,
    *,
    delay: float = 0.4,
    retries: int = 8,
    get: Any = requests.get,
    sleep: Any = time.sleep,
) -> dict[str, Any]:
    """Return a source response with explicit status; 404 is an empty field, not a failure."""
    if endpoint not in ENDPOINTS:
        raise ValueError(f"unsupported endpoint: {endpoint}")
    if delay < 1 / 3:
        raise ValueError("delay must be at least 0.334 seconds to respect the API's 3 req/s limit")
    url = f"{OPENF1_BASE}/{endpoint}?session_key={int(session_key)}"
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        if delay:
            sleep(delay)
        try:
            response = get(url, timeout=90, headers={"User-Agent": "boxbox-stage-b-data-audit/1.0"})
            if response.status_code == 404:
                return {"status": "no_results", "http_status": 404, "records": []}
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else min(2 ** attempt, 30)
                sleep(wait)
                continue
            response.raise_for_status()
            records = response.json()
            if not isinstance(records, list):
                raise ValueError(f"OpenF1 {endpoint} response was not a list for session {session_key}")
            return {"status": "ok" if records else "empty", "http_status": response.status_code, "records": records}
        except requests.RequestException as error:
            last_error = error
            if attempt < retries:
                sleep(min(2 ** attempt, 30))
        except ValueError:
            raise
    if last_error:
        raise last_error
    raise RuntimeError(f"OpenF1 {endpoint} remained unavailable for session {session_key} after {retries} attempts")


def load_sessions(source_root: Path, start_year: int, end_year: int) -> list[dict[str, Any]]:
    sessions: dict[int, dict[str, Any]] = {}
    for year in range(start_year, end_year + 1):
        path = source_root / f"openf1-stints-{year}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing race-session inventory: {path}")
        document = json.loads(path.read_text())
        for row in document.get("sessions", []):
            session = row.get("session", {})
            key = int(session["session_key"])
            sessions[key] = {"year": year, **session}
    return sorted(sessions.values(), key=lambda row: (row["year"], row["session_key"]))


def ingest(
    sessions: list[dict[str, Any]],
    output_root: Path,
    endpoints: tuple[str, ...] = ENDPOINTS,
    *,
    delay: float = 0.4,
    force: bool = False,
) -> list[Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for session in sessions:
        key = int(session["session_key"])
        target = output_root / str(session["year"]) / f"{key}.json"
        if target.exists() and not force:
            document = json.loads(target.read_text())
            missing = [name for name in endpoints if name not in document.get("endpoints", {})]
            if not missing:
                written.append(target)
                continue
        else:
            document = {
                "source": SOURCE,
                "source_base_url": OPENF1_BASE,
                "session": session,
                "endpoints": {},
            }
        for endpoint in endpoints:
            if endpoint not in document["endpoints"] or force:
                document["endpoints"][endpoint] = fetch_endpoint(endpoint, key, delay=delay)
        document["ingested_at_utc"] = datetime.now(timezone.utc).isoformat()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")
        temporary.replace(target)
        written.append(target)
        counts = ", ".join(f"{name}={len(document['endpoints'][name]['records'])}" for name in endpoints)
        print(f"{session['year']} {key}: {counts}")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2023)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--source-root", type=Path, default=Path("data/raw/openf1_stints"))
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/openf1_race_detail"))
    parser.add_argument("--endpoints", nargs="+", choices=ENDPOINTS, default=list(ENDPOINTS))
    parser.add_argument("--delay", type=float, default=0.4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.start_year > args.end_year or args.delay < 0.334:
        parser.error("year range must be ordered and delay must be at least 0.334 seconds")
    sessions = load_sessions(args.source_root, args.start_year, args.end_year)
    ingest(sessions, args.output_root, tuple(args.endpoints), delay=args.delay, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
