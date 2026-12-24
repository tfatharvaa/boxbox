import pandas as pd

from scripts.data.import_jolpica_dump import build_event_frames


def test_build_event_frames_joins_results_and_laps_to_stable_drivers():
    session_entries = pd.DataFrame(
        [
            {"id": 11, "session_id": 5, "round_entry_id": 101, "position": 1, "grid": 2,
             "status": 0, "points": 25, "time": "01:30:00", "laps_completed": 2, "is_classified": "t"},
            {"id": 12, "session_id": 5, "round_entry_id": 102, "position": 2, "grid": 1,
             "status": 0, "points": 18, "time": "01:30:01", "laps_completed": 1, "is_classified": "t"},
        ]
    )
    round_entries = pd.DataFrame(
        [
            {"id": 101, "car_number": 7, "team_driver_id": 201},
            {"id": 102, "car_number": 8, "team_driver_id": 202},
        ]
    )
    team_drivers = pd.DataFrame(
        [{"id": 201, "driver_id": 301}, {"id": 202, "driver_id": 302}]
    )
    drivers = pd.DataFrame(
        [
            {"id": 301, "reference": "alpha", "abbreviation": "AAA"},
            {"id": 302, "reference": "bravo", "abbreviation": "BBB"},
        ]
    )
    laps = pd.DataFrame(
        [
            {"id": 1, "session_entry_id": 11, "number": 1, "position": 1,
             "time": "00:01:30.0", "is_deleted": "f", "is_entry_fastest_lap": "t"},
            {"id": 2, "session_entry_id": 11, "number": 2, "position": 1,
             "time": "00:01:29.5", "is_deleted": "f", "is_entry_fastest_lap": "t"},
            {"id": 3, "session_entry_id": 12, "number": 1, "position": 2,
             "time": "00:01:31.0", "is_deleted": "f", "is_entry_fastest_lap": "t"},
        ]
    )
    session = {"id": 5, "completed_laps": 2, "scheduled_laps": 2, "has_time_data": "t"}

    results, lap_records = build_event_frames(
        season=2023,
        round_number=1,
        event_name="Bahrain Grand Prix",
        session=session,
        session_entries=session_entries,
        round_entries=round_entries,
        team_drivers=team_drivers,
        drivers=drivers,
        laps=laps,
    )

    assert results["driver_id"].tolist() == ["alpha", "bravo"]
    assert results["driver_number"].tolist() == [7, 8]
    assert results["laps_completed"].tolist() == [2, 1]
    assert lap_records["driver_id"].tolist() == ["alpha", "alpha", "bravo"]
    assert lap_records["lap_number"].tolist() == [1, 2, 1]
    assert lap_records["lap_time"].tolist() == [90.0, 89.5, 91.0]


def test_build_event_frames_rejects_duplicate_driver_lap_keys():
    session_entries = pd.DataFrame(
        [{"id": 11, "session_id": 5, "round_entry_id": 101}, {"id": 12, "session_id": 5, "round_entry_id": 102}]
    )
    round_entries = pd.DataFrame(
        [{"id": 101, "car_number": 7, "team_driver_id": 201}, {"id": 102, "car_number": 7, "team_driver_id": 201}]
    )
    team_drivers = pd.DataFrame([{"id": 201, "driver_id": 301}])
    drivers = pd.DataFrame([{"id": 301, "reference": "alpha", "abbreviation": "AAA"}])
    laps = pd.DataFrame(
        [
            {"id": 1, "session_entry_id": 11, "number": 1, "position": 1, "time": "00:01:30.0"},
            {"id": 2, "session_entry_id": 12, "number": 1, "position": 1, "time": "00:01:30.0"},
        ]
    )

    try:
        build_event_frames(
            season=2023, round_number=1, event_name="Bahrain Grand Prix",
            session={"id": 5}, session_entries=session_entries, round_entries=round_entries,
            team_drivers=team_drivers, drivers=drivers, laps=laps,
        )
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate driver/lap key should be rejected")
