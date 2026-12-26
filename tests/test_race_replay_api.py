import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main
from api.services import race_replay

client = TestClient(main.app)


def _write_dataset(root, version, files):
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({"dataset_version": version}))
    for name, frame in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)


def _lap_rows():
    return pd.DataFrame([
        {"season": 2024, "round": 1, "event_name": "Bahrain Grand Prix", "event_id": "2024-01",
         "driver_id": "ver", "driver_number": 1, "lap_number": 1, "position": 1,
         "f1archive_end_ns": 100, "lap_time": 91.4, "sector1_time_s": 29.1, "sector2_time_s": 34.0,
         "sector3_time_s": 28.3, "compound": "MEDIUM", "tyre_age": 1,
         "stint_number": 1, "pit_stops_to_lap": 0,
         "lap_line_gap_to_leader_s": 1.1, "lap_line_interval_to_ahead_s": 1.1},
        {"season": 2024, "round": 1, "event_name": "Bahrain Grand Prix", "event_id": "2024-01",
         "driver_id": "per", "driver_number": 11, "lap_number": 1, "position": 2,
         "f1archive_end_ns": 110, "lap_time": 90.3, "sector1_time_s": 28.8, "sector2_time_s": 33.5,
         "sector3_time_s": 28.0, "compound": "SOFT", "tyre_age": 1,
         "stint_number": 1, "pit_stops_to_lap": 0,
         "lap_line_gap_to_leader_s": 1.1, "lap_line_interval_to_ahead_s": 1.1},
        {"season": 2024, "round": 1, "event_name": "Bahrain Grand Prix", "event_id": "2024-01",
         "driver_id": "ver", "driver_number": 1, "lap_number": 2, "position": 1,
         "f1archive_end_ns": 200, "lap_time": 90.8, "sector1_time_s": 28.9, "sector2_time_s": 33.7,
         "sector3_time_s": 28.2, "compound": "MEDIUM", "tyre_age": 2,
         "stint_number": 1, "pit_stops_to_lap": 0,
         "lap_line_gap_to_leader_s": 0.0, "lap_line_interval_to_ahead_s": None},
    ])


def _install_fixture(monkeypatch, tmp_path):
    lap_dir = tmp_path / "lap-state-v6-fixture"
    _write_dataset(lap_dir, "race-lap-state-v9-fixture", {"lap_state.parquet": _lap_rows()})
    temporal_dir = tmp_path / "temporal-v7-fixture"
    race_control = pd.DataFrame([
        {"season": 2024, "round": 1, "event_id": "2024-01", "lap": 1,
         "category": "Flag", "message": "Yellow flag", "flag": "YELLOW",
         "source": "test", "source_type": "observed_session", "source_time_kind": "reported_lap"},
        {"season": 2024, "round": 1, "event_id": "2024-01", "lap": 3,
         "category": "Flag", "message": "Future flag", "flag": "GREEN",
         "source": "test", "source_type": "observed_session", "source_time_kind": "reported_lap"},
        {"season": 2024, "round": 1, "event_id": "2024-01", "lap": None,
         "category": "Other", "message": "Unknown cutoff", "flag": None,
         "source": "test", "source_type": "observed_session", "source_time_kind": "utc_timestamp"},
    ])
    track_status = pd.DataFrame([
        {"season": 2024, "round": 1, "event_id": "2024-01", "lap": 2,
         "status": "1", "message": "All clear", "source": "test",
         "source_type": "observed_session", "source_time_kind": "reported_lap"},
    ])
    _write_dataset(temporal_dir, "race-temporal-data-v7-fixture", {
        "race_control_events/season=2024/part.parquet": race_control,
        "track_status/season=2024/part.parquet": track_status,
    })
    monkeypatch.setenv("F1_RACE_LAP_STATE_DIR", str(lap_dir))
    monkeypatch.setenv("F1_RACE_TEMPORAL_DIR", str(temporal_dir))


def test_replay_race_list_reports_dataset_version_and_lap_coverage(monkeypatch, tmp_path):
    _install_fixture(monkeypatch, tmp_path)

    races = race_replay.get_replay_races()

    assert races == [{
        "year": 2024, "round": 1, "event": "Bahrain Grand Prix",
        "event_id": "2024-01", "max_lap": 2, "driver_count": 2,
        "default_lap": 2,
        "dataset_version": "race-lap-state-v9-fixture",
    }]


def test_replay_default_lap_stops_before_incomplete_timestamp_cutoff(monkeypatch, tmp_path):
    _install_fixture(monkeypatch, tmp_path)
    lap_dir = tmp_path / "lap-state-v6-fixture"
    frame = pd.read_parquet(lap_dir / "lap_state.parquet")
    late_driver = frame.loc[frame.driver_id.eq("per")].iloc[0].copy()
    late_driver.update({"lap_number": 2, "f1archive_end_ns": 250})
    frame = frame.loc[~(frame.driver_id.eq("per") & frame.lap_number.eq(1))]
    pd.concat([frame, pd.DataFrame([late_driver])], ignore_index=True).to_parquet(
        lap_dir / "lap_state.parquet", index=False
    )

    race = race_replay.get_replay_races()[0]

    assert race["default_lap"] == 1


def test_replay_snapshot_uses_each_driver_latest_row_at_or_before_cutoff(monkeypatch, tmp_path):
    _install_fixture(monkeypatch, tmp_path)

    response = client.get("/replay/state", params={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 2,
    })

    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_version"] == "race-lap-state-v9-fixture"
    assert payload["lap"] == 2
    assert payload["snapshot_alignment"] == "f1archive_common_cutoff"
    assert payload["cutoff_time_ns"] == 200
    assert [driver["driver_id"] for driver in payload["drivers"]] == ["ver", "per"]
    assert payload["drivers"][0]["completed_lap"] == 2
    assert payload["drivers"][1]["completed_lap"] == 1
    assert payload["drivers"][1]["tyre_age"] == 1
    assert payload["events"] == [
        {"lap": 1, "kind": "race_control", "message": "Yellow flag", "status": None,
         "flag": "YELLOW", "source": "test", "source_time_kind": "reported_lap",
         "source_timestamp": None, "driver_number": None, "source_type": "observed_session"},
        {"lap": 2, "kind": "track_status", "message": "All clear", "status": "1",
         "flag": None, "source": "test", "source_time_kind": "reported_lap",
         "source_timestamp": None, "driver_number": None, "source_type": "observed_session"},
    ]
    assert payload["event_data_available"] is True


def test_replay_excludes_lap_crossings_after_leader_cutoff(monkeypatch, tmp_path):
    _install_fixture(monkeypatch, tmp_path)
    lap_dir = tmp_path / "lap-state-v6-fixture"
    frame = pd.read_parquet(lap_dir / "lap_state.parquet")
    extra = frame.iloc[1].copy()
    extra.update({"lap_number": 2, "f1archive_end_ns": 250, "lap_time": 92.0})
    pd.concat([frame, pd.DataFrame([extra])], ignore_index=True).to_parquet(
        lap_dir / "lap_state.parquet", index=False
    )

    snapshot = race_replay.get_replay_state(2024, "Bahrain Grand Prix", 2)

    per = next(driver for driver in snapshot["drivers"] if driver["driver_id"] == "per")
    assert per["completed_lap"] == 1
    assert per["laps_behind_leader"] == 1
    assert per["elapsed_since_line_s"] == pytest.approx(90e-9)
    assert per["reported_deficit_at_line"] is None


def test_replay_fails_closed_when_driver_has_no_timestamped_state_at_cutoff(monkeypatch, tmp_path):
    _install_fixture(monkeypatch, tmp_path)
    lap_dir = tmp_path / "lap-state-v6-fixture"
    frame = pd.read_parquet(lap_dir / "lap_state.parquet")
    frame.loc[frame.driver_id.eq("per"), "f1archive_end_ns"] = 250
    frame.to_parquet(lap_dir / "lap_state.parquet", index=False)

    with pytest.raises(race_replay.ReplayDataUnavailable, match="state is incomplete"):
        race_replay.get_replay_state(2024, "Bahrain Grand Prix", 2)


@pytest.mark.parametrize(
    "row,expected_number,expected_message",
    [
        (
            {"season": 2024, "round": 1, "event_id": "2024-01", "lap_number": 1,
             "category": "CarEvent", "message": "CAR 11 (PER) WITHDRAWN",
             "driver_number": 11, "date": "2024-03-02T14:00:00Z",
             "source": "OpenF1", "source_type": "observed_session",
             "source_time_kind": "utc_timestamp"},
            11, "CAR 11 (PER) WITHDRAWN",
        ),
        (
            {"season": 2024, "round": 1, "event_id": "2024-01", "Lap": 1,
             "Category": "CarEvent", "Message": "CAR 11 (PER) WITHDRAWN",
             "RacingNumber": "11", "Date": "2024-03-02T14:00:00Z",
             "source": "FastF1", "source_type": "observed_session",
             "source_time_kind": "utc_timestamp"},
            11, "CAR 11 (PER) WITHDRAWN",
        ),
    ],
)
def test_replay_normalizes_openf1_and_fastf1_event_schemas(
    monkeypatch, tmp_path, row, expected_number, expected_message,
):
    _install_fixture(monkeypatch, tmp_path)
    temporal_dir = tmp_path / "temporal-v7-fixture"
    _write_dataset(temporal_dir, "race-temporal-data-v7-fixture", {
        "race_control_events/season=2024/part.parquet": pd.DataFrame([row]),
        "track_status/season=2024/part.parquet": pd.DataFrame([
            {"season": 2024, "round": 1, "event_id": "2024-01", "lap": 1,
             "status": "1", "message": "All clear", "source": "test",
             "source_type": "observed_session", "source_time_kind": "reported_lap"},
        ]),
    })

    snapshot = race_replay.get_replay_state(2024, "Bahrain Grand Prix", 2)

    assert snapshot["event_data_available"] is True
    race_control_event = next(event for event in snapshot["events"] if event["kind"] == "race_control")
    assert race_control_event["lap"] == 1
    assert race_control_event["driver_number"] == expected_number
    assert race_control_event["message"] == expected_message
    assert race_control_event["source_timestamp"] == "2024-03-02T14:00:00Z"


def test_replay_rejects_missing_race_and_future_lap(monkeypatch, tmp_path):
    _install_fixture(monkeypatch, tmp_path)

    missing = client.get("/replay/state", params={
        "year": 2023, "event": "Missing Grand Prix", "lap": 1,
    })
    future = client.get("/replay/state", params={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 3,
    })

    assert missing.status_code == 404
    assert future.status_code == 404


def test_replay_keeps_race_state_when_optional_temporal_data_is_missing(monkeypatch, tmp_path):
    _install_fixture(monkeypatch, tmp_path)
    monkeypatch.delenv("F1_RACE_TEMPORAL_DIR")
    monkeypatch.setenv("F1_RACE_TEMPORAL_ROOT", str(tmp_path / "no-temporal-data"))

    response = client.get("/replay/state", params={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 2,
    })

    assert response.status_code == 200
    assert response.json()["event_data_available"] is False
    assert response.json()["events"] == []


def test_replay_races_reports_unavailable_when_no_dataset_is_installed(monkeypatch, tmp_path):
    monkeypatch.delenv("F1_RACE_LAP_STATE_DIR", raising=False)
    monkeypatch.setenv("F1_RACE_LAP_STATE_ROOT", str(tmp_path / "no-lap-data"))

    response = client.get("/replay/races")

    assert response.status_code == 503
    assert "private" not in response.text.lower()


def test_replay_requires_explicit_version_when_multiple_are_installed(monkeypatch, tmp_path):
    root = tmp_path / "versions"
    for version in ("race-lap-state-v9-a", "race-lap-state-v9-b"):
        directory = root / version
        _write_dataset(directory, version, {"lap_state.parquet": _lap_rows()})
    monkeypatch.delenv("F1_RACE_LAP_STATE_DIR", raising=False)
    monkeypatch.setenv("F1_RACE_LAP_STATE_ROOT", str(root))

    try:
        race_replay.get_replay_races()
    except race_replay.ReplayDataUnavailable as error:
        assert "select a dataset version" in str(error)
    else:
        raise AssertionError("ambiguous local dataset versions must be rejected")


def test_index_cache_isolated_and_invalidated(tmp_path, monkeypatch):
    path = tmp_path / "lap_state.parquet"
    monkeypatch.setattr(race_replay, "_lap_dataset", lambda: (tmp_path, "fixture"))
    _lap_rows().to_parquet(path)
    race_replay.get_replay_races()[0]["event"] = "edited"
    assert race_replay.get_replay_races()[0]["event"] != "edited"
    replacement = tmp_path / "new.parquet"
    _lap_rows().assign(event_name="Updated").to_parquet(replacement)
    replacement.replace(path)
    assert race_replay.get_replay_races()[0]["event"] == "Updated"
