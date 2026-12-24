from __future__ import annotations

from scripts.data.ingest_openmeteo_reanalysis import HOURLY_FIELDS, fetch_weather


class Response:
    def raise_for_status(self):
        return None

    def json(self):
        hourly = {"time": ["2019-03-17T13:00"], **{field: [1.0] for field in HOURLY_FIELDS}}
        return {"latitude": -37.75, "longitude": 145.0, "elevation": 2, "timezone": "Australia/Melbourne", "hourly": hourly}


def test_weather_is_marked_as_reanalysis_and_retains_grid_coordinates():
    race = {"season": 2019, "round": 1, "event_id": "2019-01", "event_name": "Australian Grand Prix", "event_date": "2019-03-17", "latitude": -37.85, "longitude": 144.97}
    calls = []
    result = fetch_weather(race, delay=0, get=lambda *a, **k: calls.append((a, k)) or Response(), sleep=lambda _: None)
    assert result["weather_source_type"] == "modeled_reanalysis"
    assert result["model"] == "ERA5"
    assert result["grid"]["latitude"] == -37.75
    assert len(result["hourly"]["time"]) == 1
    assert calls[0][1]["params"]["models"] == "era5"
