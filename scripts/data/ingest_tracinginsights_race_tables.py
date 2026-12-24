"""Fetch compact TracingInsights timing tables for the 2019–2020 race seasons."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SOURCE_OWNER = "TracingInsights"
FILES = ("session_laptimes.json", "weather.json", "rcm.json", "drivers.json", "session_info.json")
USER_AGENT = "boxbox-historical-race-data/1.0"


def fetch_bytes(url: str, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def get_json(url: str, timeout: float = 30.0) -> Any:
    return json.loads(fetch_bytes(url, timeout).decode("utf-8"))


def discover_races(year: int, pit_manifest: dict[str, Any], timeout: float = 30.0) -> list[dict[str, Any]]:
    repo = f"https://api.github.com/repos/{SOURCE_OWNER}/{year}"
    metadata = get_json(repo, timeout)
    branch = metadata.get("default_branch", "main")
    commit = get_json(f"{repo}/commits/{branch}", timeout)["sha"]
    coverage = {
        (int(row["season"]), int(row["round"])): row
        for row in pit_manifest["coverage"]
        if int(row["season"]) == year
    }
    events = get_json(f"{repo}/contents?ref={branch}", timeout)
    directories = {item["name"] for item in events if item["type"] == "dir"}
    races = []
    for (season, round_number), row in sorted(coverage.items()):
        name = row["event_name"]
        if name not in directories:
            raise ValueError(f"No TracingInsights event directory for {season} round {round_number}: {name}")
        races.append({
            "season": season,
            "round": round_number,
            "event_id": row["event_id"],
            "event_name": name,
            "directory": name,
            "repository_commit": commit,
        })
    return races


def download_races(pit_manifest_path: Path, output_root: Path, years: tuple[int, ...], timeout: float = 30.0) -> Path:
    pit_manifest = json.loads(pit_manifest_path.read_text())
    inventory = [race for year in years for race in discover_races(year, pit_manifest, timeout)]
    if not inventory:
        raise ValueError("No races found for requested years")
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=".tracinginsights-races-", dir=output_root) as temp:
        staging = Path(temp)
        for race in inventory:
            year = race["season"]
            directory = urllib.parse.quote(race["directory"], safe="")
            for filename in FILES:
                url = f"https://raw.githubusercontent.com/{SOURCE_OWNER}/{year}/{race['repository_commit']}/{directory}/Race/{filename}"
                payload = fetch_bytes(url, timeout)
                json.loads(payload.decode("utf-8"))
                relative = Path(f"season={year}") / f"round={race['round']:02d}" / filename
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                rows.append({
                    **race,
                    "file": str(relative),
                    "url": url,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                })
        version_material = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        version = hashlib.sha256(version_material).hexdigest()[:16]
        target_root = output_root / f"tracinginsights-race-tables-v1-{version}"
        if target_root.exists():
            return target_root
        manifest = {
            "dataset_version": target_root.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "TracingInsights 2019 and 2020 public F1 data repositories",
            "source_urls": [f"https://github.com/{SOURCE_OWNER}/2019", f"https://github.com/{SOURCE_OWNER}/2020"],
            "source_license": "MIT license in each season repository; source also notes timing-data rights remain with their respective owners.",
            "source_method": "FastF1 processing of the F1 live-timing archive, with race lap times and positions overwritten from Jolpica/Ergast where available.",
            "race_count": len(inventory),
            "file_count": len(rows),
            "races": inventory,
            "files": rows,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.rename(target_root)
    return target_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pit-manifest", type=Path, default=Path("data/raw/jolpica_pitstops/manifest.json"))
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/tracinginsights_race_tables"))
    parser.add_argument("--years", nargs="+", type=int, default=[2019, 2020])
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    target = download_races(args.pit_manifest, args.output_root, tuple(args.years), args.timeout)
    print(f"dataset={target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
