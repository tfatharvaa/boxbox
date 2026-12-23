from __future__ import annotations

import pandas as pd

from scripts.data.build_lap_line_gaps import derive_lap_line_gaps


def test_lap_line_gaps_are_as_of_crossing_and_include_lap_deficit_separately():
    rows = []
    for driver, positions, times in [
        ("leader", [1, 1, 1], [100.0, 100.0, 100.0]),
        ("ahead", [2, 2, 2], [105.0, 103.0, 102.0]),
        ("behind", [3, 3, 3], [110.0, 104.0, 104.0]),
    ]:
        for lap, (position, lap_time) in enumerate(zip(positions, times), start=1):
            rows.append({"season": 2022, "round": 1, "driver_id": driver, "lap_number": lap, "position": position, "lap_time": lap_time})
    result = derive_lap_line_gaps(pd.DataFrame(rows))
    row = result[(result.driver_id == "behind") & (result.lap_number == 2)].iloc[0]
    assert row["lap_line_gap_to_leader_s"] == 14.0
    assert row["leader_laps_ahead_at_line"] == 0
    assert row["lap_line_interval_to_ahead_s"] == 6.0
    leader = result[(result.driver_id == "leader") & (result.lap_number == 2)].iloc[0]
    assert leader["lap_line_gap_to_leader_s"] == 0.0
    assert pd.isna(leader["lap_line_interval_to_ahead_s"])


def test_missing_lap_time_makes_later_driver_crossings_unknown():
    rows = pd.DataFrame([
        {"season": 2022, "round": 1, "driver_id": "leader", "lap_number": 1, "position": 1, "lap_time": 100.0},
        {"season": 2022, "round": 1, "driver_id": "car", "lap_number": 1, "position": 2, "lap_time": 105.0},
        {"season": 2022, "round": 1, "driver_id": "car", "lap_number": 2, "position": 2, "lap_time": None},
        {"season": 2022, "round": 1, "driver_id": "car", "lap_number": 3, "position": 2, "lap_time": 102.0},
    ])
    result = derive_lap_line_gaps(rows)
    later = result[(result.driver_id == "car") & (result.lap_number == 3)].iloc[0]
    assert pd.isna(later["lap_line_elapsed_s"])
    assert pd.isna(later["lap_line_gap_to_leader_s"])
