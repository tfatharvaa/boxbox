import pandas as pd
import pytest

from scripts.models.build_b004_features import build_features


def test_features_use_only_rows_through_cutoff_and_keep_final_label_separate():
    laps = pd.DataFrame({
        "season": [2024] * 3, "round": [1] * 3, "event_name": ["Race"] * 3,
        "driver_id": ["a"] * 3, "lap_number": [1, 2, 3],
        "lap_time": [90.0, 91.0, 60.0], "position": [2, 1, 1],
        "tyre_age": [1, 2, 3], "pit_stops_to_lap": [0, 0, 1],
    })
    results = pd.DataFrame({"season": [2024], "round": [1], "driver_id": ["a"], "position": [1]})
    row = build_features(laps, results, (2,)).iloc[0]
    assert row.last_lap_time_s == 91.0
    assert row.rolling3_lap_time_s == 90.5
    assert row.pit_stops_so_far == 0
    assert bool(row.target_winner)


def test_duplicate_lap_keys_are_rejected():
    laps = pd.DataFrame({"season": [2024, 2024], "round": [1, 1], "event_name": ["R", "R"], "driver_id": ["a", "a"], "lap_number": [1, 1], "lap_time": [90, 91], "position": [1, 1]})
    results = pd.DataFrame({"season": [2024], "round": [1], "driver_id": ["a"], "position": [1]})
    with pytest.raises(ValueError, match="duplicate"):
        build_features(laps, results, (1,))
