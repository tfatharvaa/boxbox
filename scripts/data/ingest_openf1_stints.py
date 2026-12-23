"""Fetch historical OpenF1 race tyre stints into local, resumable JSON files."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import requests

OPENF1_BASE = "https://api.openf1.org/v1"
SOURCE_NAME = "OpenF1 public API /v1/stints"


def fetch_json(url: str, retries: int = 5, delay: float = 0.35) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        if delay:
            time.sleep(delay)
        try:
            response = requests.get(
                url, timeout=30,
                headers={"User-Agent": "boxbox-stage-b-openf1-enricher/1.0"},
            )
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else min(2 ** attempt, 30)
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            last_error = error
            if attempt < retries:
                time.sleep(min(2 ** attempt, 15))
    if last_error:
        raise last_error
    raise RuntimeError(f"OpenF1 remained unavailable after {retries} attempts: {url}")


def ingest_year(year: int, output_dir: Path, delay: float = 0.35, force: bool = False) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"openf1-stints-{year}.json"
    if target.exists() and not force:
        return target
    sessions = fetch_json(f"{OPENF1_BASE}/sessions?year={year}&session_name=Race", delay=delay)
    if not isinstance(sessions, list):
        raise ValueError(f"OpenF1 session response for {year} was not a list")
    records = []
    for session in sessions:
        if session.get("is_cancelled"):
            continue
        session_key = int(session["session_key"])
        stints = fetch_json(f"{OPENF1_BASE}/stints?session_key={session_key}", delay=delay)
        if not isinstance(stints, list):
            raise ValueError(f"OpenF1 stint response for session {session_key} was not a list")
        records.append({"session": session, "stints": stints})
    document = {
        "source": SOURCE_NAME,
        "source_base_url": OPENF1_BASE,
        "year": year,
        "sessions": records,
    }
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")
    temporary.replace(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2023)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/openf1_stints"))
    parser.add_argument("--delay", type=float, default=0.35, help="Minimum delay between OpenF1 requests")
    parser.add_argument("--force", action="store_true", help="Replace existing yearly source files")
    args = parser.parse_args()
    if args.start_year > args.end_year or args.delay < 0:
        parser.error("year range must be ordered and delay cannot be negative")
    for year in range(args.start_year, args.end_year + 1):
        path = ingest_year(year, args.output_dir, delay=args.delay, force=args.force)
        document = json.loads(path.read_text())
        print(f"{year}: sessions={len(document['sessions'])} stints={sum(len(x['stints']) for x in document['sessions'])} path={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
