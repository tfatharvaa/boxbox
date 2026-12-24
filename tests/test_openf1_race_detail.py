from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.data.ingest_openf1_race_detail import fetch_endpoint, load_sessions


class Response:
    def __init__(self, status_code: int, payload: object):
        self.status_code = status_code
        self.payload = payload
        self.headers: dict[str, str] = {}

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_interval_endpoint_preserves_both_gap_definitions():
    row = {"date": "2023-03-05T15:03:41Z", "driver_number": 11, "interval": 0.6, "gap_to_leader": 18.4}
    result = fetch_endpoint("intervals", 7953, delay=0.334, get=lambda *a, **k: Response(200, [row]), sleep=lambda _: None)
    assert result == {"status": "ok", "http_status": 200, "records": [row]}


def test_no_results_is_recorded_as_explicit_empty_not_exception():
    result = fetch_endpoint("pit", 7953, delay=0.334, get=lambda *a, **k: Response(404, {}), sleep=lambda _: None)
    assert result == {"status": "no_results", "http_status": 404, "records": []}


def test_rejects_unknown_endpoint_and_unsafe_request_rate():
    with pytest.raises(ValueError, match="unsupported endpoint"):
        fetch_endpoint("tyres", 7953, delay=0.334)
    with pytest.raises(ValueError, match="3 req/s"):
        fetch_endpoint("intervals", 7953, delay=0.2)


def test_session_inventory_reads_existing_openf1_stint_index(tmp_path: Path):
    (tmp_path / "openf1-stints-2023.json").write_text(json.dumps({
        "sessions": [{"session": {"session_key": 7953, "country": "Bahrain"}}],
    }))
    rows = load_sessions(tmp_path, 2023, 2023)
    assert rows == [{"year": 2023, "session_key": 7953, "country": "Bahrain"}]
