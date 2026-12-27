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


def test_verified_repeat_skips_parquet_transformation_and_checks_output(tmp_path, monkeypatch):
    import pytest

    from scripts.data.build_lap_line_gaps import build_dataset

    source = tmp_path / "laps.parquet"
    laps = pd.DataFrame([
        {"season": 2024, "round": 1, "driver_id": "a", "lap_number": 1,
         "position": 1, "lap_time": 91.0},
    ])
    laps.to_parquet(source, index=False)
    target = build_dataset(source, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_parquet", lambda *_: pytest.fail("decoded a verified cache hit"))
        assert build_dataset(source, tmp_path) == target
        (target / "lap_line_gaps.parquet").write_bytes(b"truncated")
        with pytest.raises(ValueError, match="integrity"):
            build_dataset(source, tmp_path)

    laps.assign(lap_time=92.0).to_parquet(source, index=False)
    assert build_dataset(source, tmp_path) != target


def test_interval_excludes_a_future_ahead_crossing_and_padding():
    rows = pd.DataFrame([
        {"season": 2024, "round": 1, "driver_id": driver, "lap_number": lap,
         "position": position, "lap_time": seconds}
        for driver, position, times in [("a", 1, [90.0, 130.0, None]), ("b", 2, [95.0, 95.0, 95.0])]
        for lap, seconds in enumerate(times, 1)
    ])
    gaps = derive_lap_line_gaps(rows.iloc[::-1])
    assert gaps.loc[gaps.driver_id == "b", "lap_line_interval_to_ahead_s"].tolist() == [5, 100, 65]
