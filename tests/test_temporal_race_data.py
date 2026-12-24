from __future__ import annotations

import pandas as pd

from scripts.data.build_temporal_race_data import add_context, normalize_gap_value, observations_as_of


def test_context_preserves_utc_and_model_local_weather_time_kinds():
    session = {"event_id": "2023-01", "season": 2023, "round": 1, "session_key": 7953}
    rows = []
    add_context(rows, [{"date": "2023-03-05T15:00:00Z", "interval": 0.0}], session, "OpenF1", "observed_session")
    assert rows[0]["source_timestamp"] == "2023-03-05T15:00:00Z"
    assert rows[0]["source_time_kind"] == "utc_timestamp"
    local_rows = []
    add_context(local_rows, [{"source_timestamp": "2019-03-17T13:00", "temperature_2m": 22.0}], {**session, "season": 2019}, "Open-Meteo ERA5", "modeled_reanalysis")
    assert local_rows[0]["source_timestamp"] == "2019-03-17T13:00"
    assert local_rows[0]["source_time_kind"] == "local_hour"


def test_lapped_gap_values_keep_raw_marker_and_split_numeric_distance():
    assert normalize_gap_value("+1 LAP") == ("+1 LAP", None, 1.0)
    assert normalize_gap_value("1 L") == ("1 L", None, 1.0)
    assert normalize_gap_value("LAP 23") == ("LAP 23", None, None)
    assert normalize_gap_value(4.25) == ("4.25", 4.25, None)


def test_as_of_filter_excludes_future_and_unknown_time_rows():
    frame = pd.DataFrame([
        {"source_timestamp": "2023-03-05T15:00:00Z", "source_time_kind": "utc_timestamp", "value": 1},
        {"source_timestamp": "2023-03-05T15:05:00Z", "source_time_kind": "utc_timestamp", "value": 2},
        {"source_timestamp": None, "source_time_kind": "unknown", "value": 3},
    ])
    visible = observations_as_of(frame.iloc[:2], "2023-03-05T15:02:00Z", time_kind="utc_timestamp")
    assert visible["value"].tolist() == [1]
    elapsed = pd.DataFrame([
        {"session_elapsed_s": 10.0, "source_time_kind": "session_elapsed_seconds", "value": 1},
        {"session_elapsed_s": 20.0, "source_time_kind": "session_elapsed_seconds", "value": 2},
    ])
    assert observations_as_of(elapsed, 15, time_kind="session_elapsed_seconds")["value"].tolist() == [1]


def test_as_of_filter_accepts_f1_archive_data_stream_time_basis():
    frame = pd.DataFrame([
        {"session_elapsed_s": 10.0, "source_time_kind": "session_stream_elapsed_seconds", "value": 1},
        {"session_elapsed_s": 20.0, "source_time_kind": "session_stream_elapsed_seconds", "value": 2},
    ])
    assert observations_as_of(frame, 15, time_kind="session_stream_elapsed_seconds")["value"].tolist() == [1]


def test_local_reanalysis_requires_timezone_and_converts_to_utc_for_cutoff():
    frame = pd.DataFrame([
        {"source_timestamp": "2019-03-17T13:00", "source_time_kind": "local_hour", "value": 1},
        {"source_timestamp": "2019-03-17T14:00", "source_time_kind": "local_hour", "value": 2},
    ])
    visible = observations_as_of(frame, "2019-03-17T02:30:00Z", time_kind="local_hour", local_timezone="Australia/Melbourne")
    assert visible["value"].tolist() == [1]
