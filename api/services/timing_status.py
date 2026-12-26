"""Optional operator-supplied raw TimingData, pinned to a replay dataset."""

import hashlib
import json
import os
from pathlib import Path
import re


def retired_at(stream, cutoff, completed=None):
    """Freeze the last explicit state strictly before the first leader crossing."""
    retired: dict[str, str] = {}
    counts: dict[str, int] = {}
    previous = ""
    for line in stream:
        stamp = line[:12]
        if not re.fullmatch(r"\d\d:[0-5]\d:[0-5]\d\.\d{3}", stamp) or stamp < previous:
            raise ValueError("Invalid stream clock")
        previous = stamp
        lines = json.loads(line[12:]).get("Lines", {})
        if any(int(row.get("NumberOfLaps") or 0) >= cutoff for row in lines.values()):
            return stamp, {
                k: t
                for k, t in retired.items()
                if t < stamp
                and (completed is None or (k in counts and counts[k] == completed.get(k)))
            }
        for number, row in lines.items():
            if "NumberOfLaps" in row:
                counts[number] = int(row["NumberOfLaps"])
            if "Retired" in row:
                if row["Retired"] is True:
                    retired[number] = stamp
                else:
                    retired.pop(number, None)
            elif row.get("NumberOfLaps"):
                retired.pop(number, None)
    raise ValueError("No leader crossing")


def timing_evidence(snapshot, cutoff):
    root = os.environ.get("F1_TIMING_STREAM_ROOT")
    event = snapshot["event_id"]
    if not root or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", event):
        return {}
    folder = Path(root) / event
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
        if (
            manifest["event_id"] != event
            or manifest["dataset_version"] != snapshot["dataset_version"]
        ):
            return {}
        raw = (folder / "TimingData.jsonStream").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != manifest["sha256"]:
            return {}
        completed = {
            str(int(d["driver_number"])): int(d["completed_lap"])
            for d in snapshot["drivers"]
            if d.get("driver_number") is not None
        }
        crossing, updates = retired_at(raw.decode("utf-8-sig").splitlines(), cutoff, completed)
        return {
            int(n): {
                "source": "TimingData",
                "stream_sha256": digest,
                "retired_at": t,
                "leader_crossing": crossing,
                "source_time_kind": "session_elapsed",
                "cutoff_lap": cutoff,
            }
            for n, t in updates.items()
        }
    except OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError:
        return {}
