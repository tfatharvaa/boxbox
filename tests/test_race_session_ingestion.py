import pandas as pd
import pytest

from scripts.data.ingest_race_sessions import flatten_jolpica_laps, session_frames


class Session:
    def __init__(self, results: pd.DataFrame, laps: pd.DataFrame):
        self.results = results
        self.laps = laps


def sample_session() -> Session:
    results = pd.DataFrame(
        {
            "Abbreviation": ["AAA", "BBB"],
            "DriverNumber": [7, 8],
            "Position": [1, 2],
            "ClassifiedPosition": ["1", "2"],
            "GridPosition": [2, 1],
            "Status": ["Finished", "Finished"],
            "Points": [25.0, 18.0],
            "Time": [pd.Timedelta(seconds=7200), pd.Timedelta(seconds=7201)],
        }
    )
    laps = pd.DataFrame(
        {
            "Driver": ["AAA", "BBB"],
            "DriverNumber": [7, 8],
            "LapNumber": [1.0, 1.0],
            "Position": [1.0, 2.0],
            "LapTime": [pd.Timedelta(seconds=90), pd.Timedelta(seconds=91)],
            "PitInTime": [pd.NaT, pd.NaT],
            "PitOutTime": [pd.NaT, pd.NaT],
            "Sector1Time": [pd.Timedelta(seconds=30), pd.Timedelta(seconds=30)],
            "Sector2Time": [pd.Timedelta(seconds=30), pd.Timedelta(seconds=31)],
            "Sector3Time": [pd.Timedelta(seconds=30), pd.Timedelta(seconds=30)],
            "Compound": ["SOFT", "MEDIUM"],
            "TyreLife": [1.0, 1.0],
            "Stint": [1.0, 1.0],
            "TrackStatus": ["1", "1"],
            "Deleted": [False, False],
            "IsPersonalBest": [True, True],
            "Time": [pd.Timedelta(seconds=90), pd.Timedelta(seconds=91)],
        }
    )
    return Session(results, laps)


def test_session_frames_preserve_result_and_lap_coverage():
    results, laps = session_frames(sample_session(), 2026, 24, "Abu Dhabi Grand Prix")

    assert len(results) == 2
    assert set(results["driver_id"]) == {"AAA", "BBB"}
    assert len(laps) == 2
    assert set(laps["driver_id"]) == {"AAA", "BBB"}
    assert laps["lap_number"].tolist() == [1, 1]
    assert laps["lap_time"].tolist() == [90.0, 91.0]
    assert set(laps["event_name"]) == {"Abu Dhabi Grand Prix"}


def test_session_frames_reject_duplicate_result_driver():
    session = sample_session()
    session.results.loc[1, "Abbreviation"] = "AAA"

    with pytest.raises(ValueError, match="duplicate driver abbreviations"):
        session_frames(session, 2026, 24, "Abu Dhabi Grand Prix")


def test_session_frames_reject_duplicate_lap_key():
    session = sample_session()
    session.laps.loc[1, "Driver"] = "AAA"

    with pytest.raises(ValueError, match="duplicate event/driver/lap keys"):
        session_frames(session, 2026, 24, "Abu Dhabi Grand Prix")


def test_session_frames_reject_empty_laps():
    session = sample_session()
    session.laps = session.laps.iloc[0:0]

    with pytest.raises(ValueError, match="no lap records"):
        session_frames(session, 2026, 24, "Abu Dhabi Grand Prix")


def test_flatten_jolpica_laps_preserves_driver_lap_and_position():
    race = {
        "Laps": [
            {
                "number": "1",
                "Timings": [
                    {"driverId": "alpha", "time": "1:39.019", "position": "1"},
                    {"driverId": "bravo", "time": "1:40.230", "position": "2"},
                ],
            }
        ]
    }

    laps = flatten_jolpica_laps(race, 2023, 1, "Bahrain Grand Prix", {"alpha": "7", "bravo": "8"})

    assert len(laps) == 2
    assert laps["driver_id"].tolist() == ["alpha", "bravo"]
    assert laps["lap_number"].tolist() == [1, 1]
    assert laps["lap_time"].tolist() == [99.019, 100.23]
    assert laps["position"].tolist() == [1, 2]
