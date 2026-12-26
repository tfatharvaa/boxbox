from __future__ import annotations

import pandas as pd
import json

from scripts.data.build_enriched_lap_state import build_lap_state, load_f1archive_laps
from scripts.data.build_lap_line_gaps import derive_lap_line_gaps


def test_enriched_lap_state_coalesces_sources_and_keeps_pit_and_gap_fields():
    base = pd.DataFrame([
        {"season": 2023, "round": 1, "event_name": "Bahrain", "driver_id": "leader", "driver_number": 1, "lap_number": 1, "position": 1, "lap_time": 100.0, "compound": None},
        {"season": 2023, "round": 1, "event_name": "Bahrain", "driver_id": "car", "driver_number": 2, "lap_number": 1, "position": 2, "lap_time": 105.0, "compound": None},
    ])
    gaps = derive_lap_line_gaps(base)
    open_laps = pd.DataFrame([
        {"event_id": "2023-01", "driver_number": 1, "lap_number": 1, "openf1_sector1_s": 30.0, "openf1_sector2_s": 40.0, "openf1_sector3_s": 30.0},
        {"event_id": "2023-01", "driver_number": 2, "lap_number": 1, "openf1_sector1_s": 31.0, "openf1_sector2_s": 41.0, "openf1_sector3_s": 33.0},
    ])
    fast_laps = pd.DataFrame([
        {"event_id": "2023-01", "driver_number": 2, "lap_number": 1, "fastf1_sector1_s": 99.0, "fastf1_sector2_s": 99.0, "fastf1_sector3_s": 99.0, "fastf1_compound": "HARD", "fastf1_tyre_age": 4.0, "fastf1_track_status": 12.0},
    ])
    open_pits = pd.DataFrame([{"event_id": "2023-01", "driver_number": 2, "lap_number": 1, "openf1_lane_duration_s": 21.0, "openf1_stop_duration_s": 2.0}])
    jolpica_pits = pd.DataFrame([{"event_id": "2023-01", "driver_id": "car", "lap_number": 1, "pit_stop_count_on_lap": 1, "jolpica_stop_duration_s": 2.3}])
    tyres = pd.DataFrame([{"season": 2023, "round": 1, "driver_id": "car", "lap_number": 1, "compound": "MEDIUM", "tyre_age": 1.0, "stint_number": 1}])
    result = build_lap_state(base, gaps, open_laps, open_pits, fast_laps, jolpica_pits, tyres)
    car = result[result.driver_id == "car"].iloc[0]
    assert car["sector1_time_s"] == 31.0
    assert car["sector_source"] == "OpenF1"
    assert car["compound"] == "MEDIUM"
    assert car["tyre_source"] == "OpenF1"
    assert car["track_status_code"] == "12"
    assert car["pit_stop_count_on_lap"] == 1
    assert car["pit_stops_to_lap"] == 1
    assert car["jolpica_stop_duration_s"] == 2.3
    assert car["openf1_lane_duration_s"] == 21.0
    assert car["lap_line_interval_to_ahead_s"] == 5.0


def test_f1archive_lap_supplement_converts_nanoseconds_and_retains_status(tmp_path):
    path = tmp_path / "season=2025" / "round=06" / "laps.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([{
        "driver": "81", "lap": 2, "s1_ns": 31_125_000_000, "s2_ns": None,
        "s3_ns": 26_500_000_000, "compound": "MEDIUM", "tyre_age": 8,
        "track_status": "12",
    }]))

    result = load_f1archive_laps(tmp_path)

    assert result.loc[0, "f1archive_sector1_s"] == 31.125
    assert pd.isna(result.loc[0, "f1archive_sector2_s"])
    assert result.loc[0, "f1archive_sector3_s"] == 26.5
    assert result.loc[0, "f1archive_compound"] == "MEDIUM"
    assert result.loc[0, "f1archive_tyre_age"] == 8
    assert result.loc[0, "f1archive_track_status"] == "12"


def test_missing_text_sentinels_fall_through_to_valid_compound_and_status_sources():
    base = pd.DataFrame([{
        "season": 2023, "round": 1, "event_name": "Bahrain", "driver_id": "car",
        "driver_number": 2, "lap_number": 1, "position": 1, "lap_time": 100.0,
        "compound": None,
    }])
    gaps = derive_lap_line_gaps(base)
    empty_open_laps = pd.DataFrame(columns=["event_id", "driver_number", "lap_number"])
    empty_open_pits = pd.DataFrame(columns=["event_id", "driver_number", "lap_number"])
    fast_laps = pd.DataFrame([{
        "event_id": "2023-01", "driver_number": 2, "lap_number": 1,
        "fastf1_compound": " UNKNOWN ", "fastf1_tyre_age": 2,
        "fastf1_stint_number": 1, "fastf1_track_status": " None ",
    }])
    empty_jolpica = pd.DataFrame(columns=["event_id", "driver_id", "lap_number"])
    empty_tyres = pd.DataFrame(columns=["season", "round", "driver_id", "lap_number", "compound", "tyre_age", "stint_number"])
    empty_tracing = pd.DataFrame(columns=["event_id", "driver_number", "lap_number"])
    f1archive = pd.DataFrame([{
        "event_id": "2023-01", "driver_number": 2, "lap_number": 1,
        "f1archive_compound": " wet ", "f1archive_tyre_age": 3,
        "f1archive_track_status": " 1.0 ",
    }])

    result = build_lap_state(
        base, gaps, empty_open_laps, empty_open_pits, fast_laps,
        empty_jolpica, empty_tyres, empty_tracing, f1archive,
    )

    car = result.iloc[0]
    assert car["compound"] == "WET"
    assert car["compound_source"] == "F1Archive"
    assert car["track_status_code"] == "1"
