import json

import pandas as pd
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
    monkeypatch.setattr(s1_simulation, "get_replay_state", lambda year, event, lap, round_number: {
        "year": year,
        "round": 1,
        "event": event,
        "event_id": "2024-01",
        "lap": lap,
        "max_lap": 8,
        "dataset_version": "race-lap-state-v6-fixture",
        "drivers": [
            {
                "driver_id": "ver", "position": 1, "completed_lap": lap,
                "compound": "MEDIUM", "tyre_age": lap, "stint_number": 1,
                "gap_to_leader_s": 0.0, "laps_behind_leader": 0,
            },
            {
                "driver_id": "per", "position": 2, "completed_lap": lap,
                "compound": "MEDIUM", "tyre_age": lap, "stint_number": 1,
                "gap_to_leader_s": 1.2, "laps_behind_leader": 0,
            },
        ],
    })


def test_s1_api_builds_profiles_from_pre_cutoff_laps_and_returns_versions(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)

    response = client.post("/simulate/s1", json={
        "year": 2024, "event": "Bahrain Grand Prix", "lap": 5,
        "seed": 7, "samples": 100,
    })

    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_version"] == "race-lap-state-v6-fixture"
    assert payload["model_version"] == "s1-linear-pace-tyre-v2"
    assert payload["pace_profile_observations"] == {"ver": 5, "per": 5}
    assert sum(row["win_probability"] for row in payload["results"]) == 1.0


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
