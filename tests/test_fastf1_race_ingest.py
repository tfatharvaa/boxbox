from __future__ import annotations

import pandas as pd

from scripts.data.ingest_fastf1_races import normalize_frame


def test_fastf1_elapsed_timing_is_written_as_seconds():
    frame = pd.DataFrame({
        "LapNumber": [2],
        "Time": pd.to_timedelta([103.25], unit="s"),
        "LapTime": pd.to_timedelta([98.5], unit="s"),
        "Driver": ["AAA"],
    })
    normalized = normalize_frame(frame)
    assert "Time" not in normalized
    assert "LapTime" not in normalized
    assert normalized.loc[0, "Time_s"] == 103.25
    assert normalized.loc[0, "LapTime_s"] == 98.5
    assert normalized.loc[0, "Driver"] == "AAA"
