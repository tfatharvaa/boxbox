import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main
from api.services import s1_simulation


client = TestClient(main.app)


def _write_laps(path, lap_count=5):
    rows = []
    for driver_id, pace, position, gap in (
        ("ver", 90.0, 1, 0.0),
        ("per", 90.4, 2, 1.2),
    ):
        for lap in range(1, lap_count + 1):
            rows.append({
                "driver_id": driver_id,
                "event_id": "2024-01",
                "lap_number": lap,
                "lap_time": pace + 0.03 * lap + (0.1 if lap % 2 else -0.1),
                "tyre_age": lap,
                "stint_number": 1,
                "compound": "MEDIUM",
                "pit_stop_count_on_lap": 0,
                "track_status_code": "1",
            })
    path.mkdir(parents=True, exist_ok=True)
    (path / "manifest.json").write_text(json.dumps({
        "dataset_version": "race-lap-state-v6-fixture",
    }))
    pd.DataFrame(rows).to_parquet(path / "lap_state.parquet", index=False)


def _install(monkeypatch, tmp_path, lap_count=5):
    dataset = tmp_path / "lap-state"
    _write_laps(dataset, lap_count)
    monkeypatch.setattr(s1_simulation, "_lap_dataset", lambda: (dataset, "race-lap-state-v6-fixture"))
    snapshot = {
        "year": 2024,
        "round": 1,
        "event": "Bahrain Grand Prix",
        "event_id": "2024-01",
        "lap": 5,
        "max_lap": 8,
        "dataset_version": "race-lap-state-v6-fixture",
        "events": [],
        "event_data_available": False,
        "drivers": [
            {
                "driver_id": "ver", "driver_number": 1, "position": 1, "completed_lap": 5,
                "compound": "MEDIUM", "tyre_age": 5, "stint_number": 1,
                "gap_to_leader_s": 0.0, "laps_behind_leader": 0,
            },
            {
                "driver_id": "per", "driver_number": 11, "position": 2, "completed_lap": 5,
                "compound": "MEDIUM", "tyre_age": 5, "stint_number": 1,
                "gap_to_leader_s": 1.2, "laps_behind_leader": 0,
            },
        ],
    }
    monkeypatch.setattr(s1_simulation, "get_replay_state", lambda year, event, lap, round_number: snapshot)
    return snapshot


def test_s1_api_builds_profiles_from_pre_cutoff_laps_and_returns_versions(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)

    response = client.post("/simulate/s1", json={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 5,
        "seed": 7, "samples": 100,
    })

    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_version"] == "race-lap-state-v6-fixture"
    assert payload["model_version"] == "s1-linear-pace-tyre-v4-sigma-floor"
    assert payload["pace_profile_observations"] == {"ver": 5, "per": 5}
    assert payload["excluded_drivers"] == []
    assert all(
        source["pace_sigma_floor_applied"]
        for source in payload["profile_sources"].values()
    )
    assert any("floored at that value" in assumption for assumption in payload["assumptions"])
    assert sum(row["win_probability"] for row in payload["results"]) == 1.0


def test_s1_excludes_only_explicitly_withdrawn_driver_before_profile_validation(monkeypatch, tmp_path):
    snapshot = _install(monkeypatch, tmp_path)
    snapshot["drivers"][1]["completed_lap"] = 2
    snapshot["events"] = [{
        "kind": "race_control", "lap": 3, "driver_number": 11,
        "message": "CAR 11 (PER) WITHDRAWN - GRID CLOSED UP",
        "source": "test", "source_type": "observed_session",
        "source_time_kind": "utc_timestamp", "source_timestamp": "2024-03-02T14:00:00Z",
    }]

    response = client.post("/simulate/s1", json={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 5,
        "seed": 7, "samples": 100,
    })

    assert response.status_code == 200
    payload = response.json()
    assert [row["driver_id"] for row in payload["results"]] == ["ver"]
    assert payload["excluded_drivers"] == [{
        "driver_id": "per", "driver_number": 11,
        "status": "retired_before_cutoff",
        "evidence": {
            "lap": 3, "message": "CAR 11 (PER) WITHDRAWN - GRID CLOSED UP",
            "source": "test", "source_timestamp": "2024-03-02T14:00:00Z",
            "source_time_kind": "utc_timestamp",
        },
    }]


def test_s1_does_not_treat_stopped_message_as_retirement(monkeypatch, tmp_path):
    snapshot = _install(monkeypatch, tmp_path)
    snapshot["drivers"][1]["completed_lap"] = 2
    snapshot["events"] = [{
        "kind": "race_control", "lap": 3, "driver_number": 11,
        "message": "CAR 11 (PER) STOPPED AT TURN 10",
        "source": "test", "source_type": "observed_session",
        "source_time_kind": "utc_timestamp",
    }]

    response = client.post("/simulate/s1", json={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 5,
        "seed": 7, "samples": 100,
    })

    assert response.status_code == 422
    assert "retirement or timing gap cannot be resolved" in response.json()["detail"]


def test_s1_does_not_exclude_when_race_driver_number_is_ambiguous(monkeypatch, tmp_path):
    snapshot = _install(monkeypatch, tmp_path)
    snapshot["drivers"][0]["driver_number"] = 11
    snapshot["drivers"][1]["completed_lap"] = 2
    snapshot["events"] = [{
        "kind": "race_control", "lap": 3, "driver_number": 11,
        "message": "CAR 11 (PER) WITHDRAWN - GRID CLOSED UP",
        "source": "test", "source_type": "observed_session",
        "source_time_kind": "utc_timestamp",
    }]

    response = client.post("/simulate/s1", json={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 5,
        "seed": 7, "samples": 100,
    })

    assert response.status_code == 422
    assert "retirement or timing gap cannot be resolved" in response.json()["detail"]


def test_stale_nonfinisher_inference_is_an_opt_in_research_sensitivity(monkeypatch, tmp_path):
    snapshot = _install(monkeypatch, tmp_path)
    snapshot["drivers"][1]["completed_lap"] = 2

    result = s1_simulation.simulate_replay_s1(
        year=2024, event="Bahrain Grand Prix", round_number=1,
        lap=5, seed=7, samples=100, stale_state_policy="infer_nonfinisher",
    )

    assert result["model_version"] == "s1-linear-pace-tyre-v4-sigma-floor-stale-sensitivity"
    assert result["stale_state_policy"] == "infer_nonfinisher"
    assert [row["driver_id"] for row in result["results"]] == ["ver"]
    assert result["excluded_drivers"] == [{
        "driver_id": "per", "driver_number": 11,
        "status": "inferred_nonfinisher_for_sensitivity_only",
        "evidence": {
            "cutoff_lap": 5, "completed_lap": 2,
            "reported_laps_behind": 0,
            "rule": "reported_laps_behind_missing_or_cutoff_gap_exceeds_reported_lap_deficit",
        },
    }]
    assert any("Research sensitivity only" in assumption for assumption in result["assumptions"])


def test_unknown_stale_state_policy_is_rejected(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    with pytest.raises(s1_simulation.SimulationInputError, match="stale_state_policy"):
        s1_simulation.simulate_replay_s1(
            year=2024, event="Bahrain Grand Prix", round_number=1,
            lap=5, seed=7, samples=100, stale_state_policy="guess",
        )


def test_s1_api_rejects_insufficient_history_without_fabricating_a_profile(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, lap_count=1)

    response = client.post("/simulate/s1", json={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 1,
        "seed": 7, "samples": 100,
    })

    assert response.status_code == 422
    assert "insufficient cutoff-era tyre degradation evidence" in response.json()["detail"]


def test_s1_api_bounds_sample_count_before_allocating_simulation():
    response = client.post("/simulate/s1", json={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 5,
        "seed": 7, "samples": 50_000,
    })

    assert response.status_code == 422
