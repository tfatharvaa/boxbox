from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.data.build_enriched_lap_state import load_tracinginsights_laps
from scripts.data.build_temporal_race_data import load_f1archive_interval_year, load_tracinginsights_year, observations_as_of


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_source_fixture(root: Path) -> Path:
    race = root / "season=2019" / "round=01"
    write_json(race / "session_laptimes.json", {
        "dNum": [44, 44], "lap": [1, 2], "s1": [30.1, 30.0], "s2": [40.2, 40.0],
        "s3": [31.3, 31.0], "compound": ["SOFT", "SOFT"], "life": [1, 2],
        "stint": [1, 1], "pos": [1, 1], "status": ["1", "1"],
    })
    write_json(race / "weather.json", {"wT": [0.0, 60.0], "wAT": [22.0, 22.1], "wTT": [31.0, 31.2], "wH": [40.0, 40.1], "wP": [1010.0, 1010.0], "wR": [False, False], "wWD": [180, 181], "wWS": [2.0, 2.1]})
    write_json(race / "rcm.json", {"time": ["2019-03-17T05:14:00Z"], "cat": ["Flag"], "msg": ["GREEN"], "status": [None], "flag": ["GREEN"], "scope": ["Track"], "sector": [None], "dNum": [None], "lap": [1]})
    write_json(race / "session_info.json", {
        "session_start_time": 100.0,
        "session_info": {"Key": 1234},
        "track_status": {"Time": [0.0, 15.0], "Status": ["1", "2"], "Message": ["AllClear", "Yellow"]},
        "session_status": {"Time": [0.0], "Status": ["Started"], "Message": [None]},
    })
    return root


def test_tracinginsights_lap_columns_map_to_lap_state_fields(tmp_path):
    root = make_source_fixture(tmp_path / "source")
    laps = load_tracinginsights_laps(root)
    assert len(laps) == 2
    assert laps.loc[0, "event_id"] == "2019-01"
    assert laps.loc[0, "driver_number"] == 44
    assert laps.loc[0, "tracinginsights_sector2_s"] == 40.2
    assert laps.loc[1, "tracinginsights_tyre_age"] == 2
    assert laps.loc[1, "tracinginsights_track_status"] == "1"


def test_tracinginsights_temporal_rows_keep_source_time_and_feed_type(tmp_path):
    root = make_source_fixture(tmp_path / "source")
    tables = load_tracinginsights_year(root, 2019)
    weather = pd.DataFrame(tables["weather_observations"])
    control = pd.DataFrame(tables["race_control_events"])
    track = pd.DataFrame(tables["track_status"])
    assert len(weather) == 2
    assert weather["source_type"].eq("observed_session").all()
    assert weather["source_time_kind"].eq("session_elapsed_seconds").all()
    assert len(observations_as_of(weather, 30, time_kind="session_elapsed_seconds")) == 1
    assert control.loc[0, "source_time_kind"] == "utc_timestamp"
    assert control.loc[0, "message"] == "GREEN"
    assert track["status"].tolist() == ["1", "2"]
    assert track["session_elapsed_s"].tolist() == [0.0, 15.0]


def test_f1archive_interval_rows_convert_stream_time_to_utc_and_keep_lap_deficits(tmp_path):
    path = tmp_path / "season=2019" / "round=01" / "intervals.json"
    write_json(path, {
        "session": "2019-australian-race",
        "drivers": {
            "44": {
                "ts_ns": [1_000_000_000, 2_000_000_000],
                "position": [1, 2],
                "gap_to_leader": ["", "1 L"],
                "gap_to_car_ahead": ["", "+1.250"],
            },
        },
    })
    write_json(tmp_path / "manifest.json", {
        "sessions": [{"season": 2019, "round": 1, "stream_start_utc": "2019-03-17T04:40:00Z"}],
    })
    rows = load_f1archive_interval_year(tmp_path, 2019)["timing_intervals"]
    frame = pd.DataFrame(rows)
    assert len(frame) == 2
    assert frame["source_time_kind"].eq("utc_timestamp").all()
    assert frame["source_timestamp"].tolist() == ["2019-03-17T04:40:01+00:00", "2019-03-17T04:40:02+00:00"]
    assert frame.loc[1, "gap_to_leader_laps"] == 1.0
    assert frame.loc[1, "interval_s"] == 1.25
